from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

ROOT = Path(r"C:\buck-loop-control")
RESULTS = ROOT / "results"
RESULTS.mkdir(parents=True, exist_ok=True)

# Converter parameters
V_REF = 24.0
L = 120e-6
C = 220e-6
R_ESR = 0.03
R_NOM = 4.8
DT = 2e-6        # 500 kHz average-model integration step (10x faster than 50 kHz PWM)
T_END = 0.008    # 8 ms window
N = int(T_END / DT)
t = np.arange(N) * DT

vin = np.where(t >= 0.004, 40.0, 48.0)
r_load = np.where(t >= 0.002, 2.4, R_NOM)  # Step load: 5 A -> 10 A at 2 ms

def simulate(closed_loop: bool, kp=0.045, ki=180.0, kd=2.5e-6):
    v_out = np.zeros(N)
    i_l = np.zeros(N)
    duty = np.zeros(N)

    i_l[0] = V_REF / R_NOM
    v_out[0] = V_REF
    integral = 0.0
    prev_err = 0.0

    for k in range(N - 1):
        v_c = v_out[k] - R_ESR * max(i_l[k], 0.0)
        if not closed_loop:
            d = np.clip(V_REF / vin[k], 0.05, 0.90)
        else:
            err = V_REF - v_out[k]
            deriv = (err - prev_err) / DT
            d_unsat = kp * err + ki * (integral + err * DT) + kd * deriv
            d = np.clip(d_unsat, 0.05, 0.90)
            # Conditional anti-windup: only integrate if not railing against limits
            if d == d_unsat or (d == 0.90 and err < 0) or (d == 0.05 and err > 0):
                integral += err * DT
            prev_err = err

        # State-space Euler step for inductor current and capacitor voltage
        v_sw = d * vin[k]
        i_load = v_out[k] / r_load[k]
        di_dt = (v_sw - v_c - i_l[k] * R_ESR) / L
        dv_c_dt = (i_l[k] - i_load) / C

        i_l[k + 1] = max(0.0, i_l[k] + di_dt * DT)
        v_c_next = max(0.0, v_c + dv_c_dt * DT)
        v_out[k + 1] = v_c_next + R_ESR * i_l[k + 1]
        duty[k] = d

    duty[-1] = duty[-2]

    # Post-step (2 ms) transient metrics
    post = v_out[t >= 0.002]
    overshoot_v = float(post.max() - V_REF)
    sag_v = float(V_REF - post.min())
    return v_out, i_l, duty, overshoot_v, sag_v

v_ol, _, d_ol, os_ol, sag_ol = simulate(False)
v_cl, i_cl, d_cl, os_cl, sag_cl = simulate(True)

metrics = pd.DataFrame([
    {"mode": "open_loop", "min_v": round(float(v_ol.min()), 3), "max_v": round(float(v_ol.max()), 3),
     "sag_from_24v": round(sag_ol, 3), "overshoot_above_24v": round(os_ol, 3)},
    {"mode": "closed_loop_pid", "min_v": round(float(v_cl.min()), 3), "max_v": round(float(v_cl.max()), 3),
     "sag_from_24v": round(sag_cl, 3), "overshoot_above_24v": round(os_cl, 3)},
])
metrics.to_csv(RESULTS / "step_metrics.csv", index=False)

fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10, 6), sharex=True)
t_ms = t * 1e3
ax1.plot(t_ms, v_ol, "--", label="Open-Loop (fixed D)", alpha=0.8)
ax1.plot(t_ms, v_cl, label="Closed-Loop PID + Anti-Windup", linewidth=1.8)
ax1.axhline(V_REF, color="gray", linestyle=":", linewidth=1)
ax1.set_ylabel("V_out (V)")
ax1.set_title("Buck Converter Response: 5A->10A Load Step (2 ms) & 48V->40V Sag (4 ms)")
ax1.legend()
ax1.grid(True, alpha=0.3)

ax2.plot(t_ms, d_cl, label="Duty cycle D (clamped)", color="tab:orange")
ax2.set_ylabel("Duty")
ax2.set_xlabel("Time (ms)")
ax2.legend()
ax2.grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig(RESULTS / "buck_step_response.png", dpi=200)
plt.close()

print(metrics.to_string(index=False))
