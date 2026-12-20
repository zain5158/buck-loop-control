from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy import signal

ROOT = Path(r"C:\buck-loop-control")
RESULTS = ROOT / "results"
RESULTS.mkdir(parents=True, exist_ok=True)

# 1. Small-signal LC filter transfer function (nominal 4.8 ohm load)
L = 120e-6
C = 220e-6
R_ESR = 0.03
R_NOM = 4.8
VIN_NOM = 48.0

# G_vd(s) ~ Vin * (1 + s*R_ESR*C) / (L*C*s^2 + (L/R + R_ESR*C)*s + 1)
num = [VIN_NOM * R_ESR * C, VIN_NOM]
den = [L * C, (L / R_NOM) + R_ESR * C, 1.0]
sys_ol = signal.TransferFunction(num, den)

w = np.logspace(2, 6, 400)  # rad/s
mag, phase, _ = signal.bode(sys_ol, w=w)

# 2. Re-check step-window sag vs startup dip using same plant as 01_buck_sim.py
V_REF = 24.0
DT = 2e-6
N = int(0.008 / DT)
t = np.arange(N) * DT
vin = np.where(t >= 0.004, 40.0, 48.0)
r_load = np.where(t >= 0.002, 2.4, R_NOM)

def run_case(closed_loop: bool, kp=0.02, ki=120.0, kd=1.0e-6):
    v_out = np.zeros(N)
    i_l = np.zeros(N)
    integral = 0.0
    prev_err = 0.0
    i_l[0] = V_REF / R_NOM
    v_out[0] = V_REF
    for k in range(N - 1):
        v_c = v_out[k] - R_ESR * max(i_l[k], 0.0)
        if not closed_loop:
            d = float(np.clip(V_REF / vin[k], 0.05, 0.90))
        else:
            err = V_REF - v_out[k]
            deriv = (err - prev_err) / DT
            d_raw = kp * err + ki * (integral + err * DT) + kd * deriv
            d = float(np.clip(d_raw, 0.05, 0.90))
            if (0.05 < d < 0.90) or (d == 0.90 and err < 0) or (d == 0.05 and err > 0):
                integral += err * DT
            prev_err = err
        v_sw = d * vin[k]
        i_load = v_out[k] / r_load[k]
        i_l[k + 1] = max(0.0, i_l[k] + ((v_sw - v_c - i_l[k] * R_ESR) / L) * DT)
        v_c_next = max(0.0, v_c + ((i_l[k] - i_load) / C) * DT)
        v_out[k + 1] = v_c_next + R_ESR * i_l[k + 1]
    post = v_out[t >= 0.002]
    return {
        "startup_min_v": round(float(v_out[:int(0.002 / DT)].min()), 3),
        "post_step_min_v": round(float(post.min()), 3),
        "post_step_max_v": round(float(post.max()), 3),
        "post_step_sag_v": round(float(V_REF - post.min()), 3),
        "post_step_os_v": round(float(post.max() - V_REF), 3),
    }

df = pd.DataFrame([
    {"case": "open_loop", **run_case(False)},
    {"case": "tuned_pid", **run_case(True)},
])
df.to_csv(RESULTS / "stability_step_check.csv", index=False)

fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(8.5, 5.5), sharex=True)
f_hz = w / (2 * np.pi)
ax1.semilogx(f_hz, mag)
ax1.set_ylabel("Magnitude (dB)")
ax1.set_title("Open-Loop LC Power Stage Frequency Response (48V -> 24V)")
ax1.grid(True, which="both", alpha=0.3)

ax2.semilogx(f_hz, phase)
ax2.axhline(-180, color="r", linestyle="--", linewidth=1, label="-180 deg")
ax2.set_ylabel("Phase (deg)")
ax2.set_xlabel("Frequency (Hz)")
ax2.legend()
ax2.grid(True, which="both", alpha=0.3)

plt.tight_layout()
plt.savefig(RESULTS / "lc_bode.png", dpi=200)
plt.close()

print(df.to_string(index=False))
