from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

ROOT = Path(r"C:\buck-loop-control")
RESULTS = ROOT / "results"
RESULTS.mkdir(parents=True, exist_ok=True)

V_REF = 24.0
L = 120e-6
C = 220e-6
R_ESR = 0.03
R_NOM = 4.8
DT = 2e-6
N = int(0.008 / DT)
t = np.arange(N) * DT

vin = np.where(t >= 0.004, 40.0, 48.0)
r_load = np.where(t >= 0.002, 2.4, R_NOM)

def sim_buck(closed_loop: bool, kp=0.015, ki=80.0, kd_v=1.5e-6, tau_d=4e-5):
    v_out = np.full(N, V_REF)
    i_l = np.full(N, V_REF / R_NOM)
    duty = np.full(N, V_REF / 48.0)

    integral = 0.0
    v_filt = V_REF
    d_filt = 0.0
    alpha_d = DT / (tau_d + DT)

    for k in range(N - 1):
        v_c = v_out[k] - R_ESR * max(i_l[k], 0.0)
        if not closed_loop:
            d = float(np.clip(V_REF / vin[k], 0.05, 0.90))
        else:
            err = V_REF - v_out[k]
            # Filtered derivative on v_out (negative sign for regulating action)
            dv_dt = (v_out[k] - v_filt) / max(DT, 1e-9)
            v_filt += (v_out[k] - v_filt) * min(1.0, DT / (tau_d * 0.25 + DT))
            d_filt = (1.0 - alpha_d) * d_filt + alpha_d * (-kd_v * dv_dt)

            # Feedforward duty helps absorb Vin sag without slamming the integrator
            d_ff = V_REF / vin[k]
            d_raw = d_ff + kp * err + ki * integral + d_filt
            d = float(np.clip(d_raw, 0.05, 0.90))

            # Freeze integration if saturated in the direction that worsens saturation
            if not ((d >= 0.90 and err > 0) or (d <= 0.05 and err < 0)):
                integral += err * DT

        v_sw = d * vin[k]
        i_load = v_out[k] / r_load[k]
        i_l[k + 1] = max(0.0, i_l[k] + ((v_sw - v_c - i_l[k] * R_ESR) / L) * DT)
        v_c_next = max(0.0, v_c + ((i_l[k] - i_load) / C) * DT)
        v_out[k + 1] = v_c_next + R_ESR * i_l[k + 1]
        duty[k] = d

    duty[-1] = duty[-2]
    post = v_out[t >= 0.002]
    return {
        "startup_min_v": round(float(v_out[:int(0.002 / DT)].min()), 3),
        "post_step_min_v": round(float(post.min()), 3),
        "post_step_max_v": round(float(post.max()), 3),
        "post_step_sag_v": round(float(V_REF - post.min()), 3),
        "post_step_os_v": round(float(post.max() - V_REF), 3),
    }, t, v_out, duty

m_ol, t_ms, v_ol, _ = sim_buck(False)
m_cl, _, v_cl, d_cl = sim_buck(True)

df = pd.DataFrame([
    {"case": "open_loop", **m_ol},
    {"case": "ff_pid_clamped", **m_cl},
])
df.to_csv(RESULTS / "tuned_step_check.csv", index=False)

fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(9.5, 5.8), sharex=True)
ax1.plot(t_ms * 1e3, v_ol, "--", label="Open-Loop", alpha=0.8)
ax1.plot(t_ms * 1e3, v_cl, label="Feedforward + Clamped PID", linewidth=1.8)
ax1.axhline(V_REF, color="gray", linestyle=":", linewidth=1)
ax1.set_ylabel("V_out (V)")
ax1.set_title("Buck Converter: Feedforward + Clamped PID vs Open-Loop")
ax1.legend()
ax1.grid(True, alpha=0.3)

ax2.plot(t_ms * 1e3, d_cl, color="tab:orange", label="Duty cycle D")
ax2.set_ylabel("Duty")
ax2.set_xlabel("Time (ms)")
ax2.legend()
ax2.grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig(RESULTS / "tuned_step_response.png", dpi=200)
plt.close()

print(df.to_string(index=False))
