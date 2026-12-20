# buck-loop-control

Closed-loop control study for a **48 V -> 24 V DC-DC buck converter** using averaged state-space simulation, small-signal Bode analysis (`scipy.signal`), and input feedforward + clamped PID compensation.

## Converter & Simulation Specs
- Topology / rating: 48 V to 24 V buck (`V_ref = 24.0 V`, nominal `5.0 A` load at `4.8 ohm`)
- Switching / filter: `f_sw = 50 kHz`, `L = 120 uH`, `C = 220 uF`, `R_esr = 30 mOhm`
- Disturbances: Load step `5 A -> 10 A` (`2.4 ohm`) at `t = 2 ms`, input sag `48 V -> 40 V` at `t = 4 ms`
- Integration step: `dt = 2 us` (`0-8 ms` window)

## Run Order
1. `scripts/01_buck_sim.py`
2. `scripts/02_stability_and_pwm.py`
3. `scripts/03_tune_compensator.py`

## Latest Results (`03_tune_compensator.py`)
| Case | Startup Min (V) | Post-Step Min (V) | Post-Step Max (V) | Post-Step Sag (V) | Post-Step Overshoot (V) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `open_loop` | 24.000 | 21.090 | 25.703 | 2.910 | 1.703 |
| `ff_pid_clamped` | 24.000 | 22.765 | 24.304 | 1.235 | 0.304 |

- Sag reduction: `2.910 V -> 1.235 V` (-57.6%)
- Overshoot reduction: `1.703 V -> 0.304 V` (-82.1%)

## Key Artifacts
- `results/tuned_step_response.png` — Feedforward + clamped PID vs. open-loop voltage and duty cycle
- `results/lc_bode.png` — Open-loop LC power-stage frequency response
- `results/tuned_step_check.csv` — Summary metrics table

## Limitations & Scope
- Uses an averaged state-space model (no cycle-by-cycle MOSFET/diode switching ripple, dead-time, or EMI).
- `02_stability_and_pwm.py` illustrates unconditioned error-derivative PID + windup regression prior to feedforward and anti-windup clamping.
