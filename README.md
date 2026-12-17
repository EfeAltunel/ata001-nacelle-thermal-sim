# ATA-001 Inner Nacelle (N1) Electro-Thermal Simulation

Python script for sizing the cooling vent on the inner nacelle (N1) of the **ATA-001** small-scale VTOL UAV prototype. The design question is straightforward: how large does the neck vent slot have to be so the ESC and battery stay below their temperature limits (including uncertainty margins) without adding excessive cruise drag or cutting too much structure out of the nacelle wall?

Running the script prints a full verification and sizing report to the console and saves a 6-panel summary figure (`uav_thermal_dashboard.png`).

![ATA-001 N1 thermal dashboard](uav_thermal_dashboard.png)

## Quick Start

Requires Python 3 with standard scientific packages plus `sympy` and `uncertainties`:

```bash
pip install numpy matplotlib sympy uncertainties
python ata001_thermal_sim.py
```

By default, the script runs the baseline case (`20 °C`, sea level, no wind, no solar load), evaluates every vent area in `CONFIG["vent_sizes_cm2"]` with 10 one-at-a-time sensitivity runs each, and writes `uav_thermal_dashboard.png` to the working directory.

## How the Model Works

The code follows five sequential steps, moving from fast sanity checks to a 2D spatial solve:

1. **Step 0 — Atmosphere, Aero & Propulsion:** Computes ISA tropospheric air properties (density, Sutherland viscosity, conductivity, Prandtl number), cruise thrust and shaft power from a parabolic drag polar plus iterative ram-air vent momentum drag, and propeller RPM/slipstream velocities from 1D actuator-disk theory (`Hover`, `Cruise`, `Landing`).
2. **Step 1 — 3-Node Lumped ODE (RK4 + SymPy):** Models the motor, ESC, and battery as three coupled thermal masses with temperature-dependent copper, silicon, and Li-ion internal resistances, plus 4S bus-voltage sag over depth of discharge. `SymPy` derives the exact 3x3 Jacobian for stability checks and a closed-form initial estimate for the hover vent area.
3. **Step 2 — 2D Transient Grid (Explicit FTCS):** Discretizes a mid-plane longitudinal cross-section of the nacelle (`55 x 16` cells, `dx = 5 mm`, `dy = 3 mm`, depth `L_Z = 48 mm`) containing the exposed motor, CF-PLA mount, neck air cavity, ESC, K1 spar, battery cells, and foamed LW-PLA shell. Uses harmonic-mean interface conductivities and runs at 80% of the Gershgorin stability limit (including `dQ/dT` resistive self-heating).
4. **Step 3 — Uncertainty Propagation & Vent Sizing:** Perturbs 10 uncertain inputs one at a time by `+1σ` toward the hotter side to obtain finite-difference sensitivities `dT_peak/dp`, combines them linearly via the `uncertainties` package, and picks the smallest vent meeting the ESC/battery thermal target (`limit - 5 °C` at `nominal + 2σ`), the cruise drag limit, and the neck-wall cutout limit.
5. **Step 4 — Summary Dashboard:** Plots end-of-mission 2D temperature fields (sealed vs. selected vent), transient peak histories, the Step 1 vs. Step 2 cross-check, the vent cooling-vs-drag trade-off, and final component margins.

## Hardware & Reference Inputs

All component constants and geometry blocks are traced in the code comments to either manufacturer datasheets, the ATA-001 design report, standard textbook values (`[TEXTBOOK]`), or explicit estimates (`[EST]`).

| Component | Part / Spec | Key Model Inputs |
|---|---|---|
| Motor (`E1`) | EMAX ECO II 2807 KV1300 | `58 mΩ @ 25 °C`, idle `1.3 A @ 10 V`, hover anchored at `100.8 W / 500 g / 10550 RPM`, `C_m = 21.4 J/K` (`[EST]`) |
| ESC (`E3`) | Holybro Tekko32 F4 45A | `R_e0 = 12 mΩ` (`2*R_DS(on)` + shunt, `[EST]`), `Q_sw = 0.8 W` hover / `0.4 W` cruise (`[EST]`), `C_e = 4.81 J/K` |
| Battery (`E6`) | 2x Molicel INR-21700-P45B per nacelle (4S2P pack) | `129.6 Wh` pack total, `15 mΩ` DC per cell (`50% SOC`), `C_b = 140 J/K` (`[EST]`) |
| Propeller | Gemfan 7042-2 | `7 x 4.2 in`, `CT0 = 0.1324` from static bench curve |
| Structure | Foamed LW-PLA shell, CF-PLA front mount | `k = 0.06` / `0.40 W/(m·K)` (`[EST]`), `55 °C` softening limit (`[EST]`), `75 x 48 mm` neck wall (`36 cm²`) |

## Changing Circumstances & Environment

All scenario parameters live in the `CONFIG` dictionary at the top of the script. Edit values directly and re-run—`validate_config()` checks basic physical bounds (such as altitude `< 11 km`, positive phase durations, and `cruise_v_ms - headwind_ms > 1 m/s`) before running the solver.

### Common `CONFIG` Settings

| Group | Key | Default | What It Controls |
|---|---|---|---|
| Environment | `T_amb_C` | `20.0` | Ambient air temperature `[°C]` |
| Environment | `T0_C` | `None` | Initial uniform soak temperature `[°C]` (`None` uses `T_amb_C`) |
| Environment | `altitude_m` | `0.0` | Altitude MSL `[m]` (`0` to `< 11000`, ISA troposphere) |
| Environment | `headwind_ms` | `0.0` | Steady headwind `[m/s]`; extends cruise time to cover the same ground distance |
| Environment | `solar_W_m2` | `0.0` | Solar irradiance on the top nacelle surface `[W/m²]` (`800–1000` for full sun) |
| Environment | `solar_absorptivity` | `0.45` | Shell solar absorptivity (`0.3–0.5` light LW-PLA, `~0.8` dark) |
| Environment | `rad_emissivity` | `0.0` | Linearized external radiative emissivity (`0` = off, `~0.85` typical matte surface) |
| Mission | `AUW_kg` | `2.0` | All-up weight `[kg]` |
| Mission | `hover_s` / `cruise_s` / `landing_s` | `120 / 900 / 120` | Phase durations `[s]` (`cruise_s` is zero-wind duration) |
| Mission | `cruise_v_ms` | `16.0` | Cruise true airspeed `[m/s]` |
| Loss / Geometry | `f_iron_heat` | `1.0` | Fraction of no-load/iron power converted into stator heat (`0.0–1.0`) |
| Loss / Geometry | `front_block_frac` | `0.50` | Fraction of motor front face blocked by spinner/prop hub |
| Vent / Limits | `vent_sizes_cm2` | `[0.0 ... 3.0]` | Candidate vent slot areas `[cm²]` to sweep |
| Vent / Limits | `c_vent` | `0.50` | Intake velocity ratio `v_vent / v_neck` (`~0.25` flush slot, `~0.75` NACA scoop) |
| Vent / Limits | `cd_vent_recovery` | `0.50` | Exhaust momentum recovery (`0` = full ram-drag loss) |
| Vent / Limits | `max_drag_penalty_pct` | `5.0` | Max allowed extra cruise drag from the vent `[%]` |
| Vent / Limits | `max_wall_cut_pct` | `10.0` | Max allowed cutout on one `75 x 48 mm` neck wall `[%]` |
| Safety | `design_margin_C` / `n_sigma` | `5.0` / `2.0` | Target buffer below limit and sigma multiplier for upper bounds |

### Example Scenarios

**Hot summer day, altitude, headwind, and full sun:**

```python
CONFIG.update({
    "T_amb_C": 35.0,
    "altitude_m": 500.0,
    "headwind_ms": 4.0,
    "solar_W_m2": 850.0,
    "rad_emissivity": 0.85,
})
```

**Checking motor sensitivity to the idle/iron-loss assumption:**

```python
CONFIG.update({
    "f_iron_heat": 0.4,       # test lower share of idle power heating the stator
    "T_lim_pla_C": 75.0,      # e.g. if swapping CF-PLA mount to PA-CF / G10
})
```

**Adjusting input uncertainties:** To tighten or widen the `1σ` error bars (for example after measuring ESC resistance or neck cavity temperatures on a bench), edit the first tuple entry in `UNCERT_SPECS`:

```python
# name -> (1-sigma, worse_dir, min_val, max_val, description)
"r_e0": (0.003, +1, 0.002, 0.10, "ESC R_DS(on) + shunt [Ohm]"),
```

If you want to keep both the baseline and a modified plot, change the `fname` argument passed to `plot_dashboard(...)` in the `__main__` block.

## Baseline Results (`20 °C`, Sea Level, No Wind/Sun)

Mission draw is `51.7 Wh` (`DoD = 39.9%`, `V_bus = 16.20 -> 14.76 V`). At `16.0 m/s` cruise, `L/D = 8.92`, shaft power is `13.6 W` per motor, and RPM is `10216` (`J = 0.53`). Hover RPM predicts `10529` against the EMAX bench point of `10550`.

| Configuration | Cut-out | Cruise Drag Penalty | ESC Peak (nom / `+2σ`) | Battery Peak (nom / `+2σ`) | Motor Peak (nom / `+2σ`) | CF-PLA Mount (nom / `+2σ`) |
|---|---:|---:|---:|---:|---:|---:|
| Sealed (`0.00 cm²`) | 0.0% | 0.0% | `75.0 / 98.5 °C` | `27.7 °C` nom | `90.1 °C` nom | — |
| **Selected (`3.00 cm²`)** | **8.3%** | **4.3%** | **`37.4 / 47.5 °C` (PASS)** | **`27.7 / 31.6 °C` (PASS)** | **`89.1 / 106.7 °C` (FAIL)** | **`68.8 / 81.5 °C` (FAIL)** |

*Limits / targets:* Motor `80 °C` (`75 °C` target), CF-PLA mount & ESC `55 °C` (`50 °C` target), Battery `60 °C` (`55 °C` target).

Two practical takeaways from the sweep:
- Adding the `3.00 cm²` vent drops the ESC nominal peak by `37.6 °C` while increasing total mission heat input per nacelle only slightly (`15743 J` to `15806 J`, `+0.4%`) because the extra `4.3%` ram drag raises cruise thrust slightly.
- The top variance contributors to the ESC peak are `r_e0` (`36.4%`), `k_cav_eff` (`24.1%`), `T_amb_C` (`17.6%`), `c_vent` (`12.6%`), and `q_sw_scale` (`5.5%`). Neck venting does not meaningfully cool the motor or front mount.

## Built-In Verification Checks

Every run executes automatic numerical sanity checks before reporting results:

- **Step 1 energy balance:** `rel_err = 2.30e-16`
- **Analytical convergence order (fixed-loss motor):** Euler error ratio `1.98x` (expected `2`), RK4 ratio `16.42x` (expected `16`)
- **SymPy Jacobian vs. central finite differences:** max relative error `3.24e-10` (Hover) and `7.55e-11` (Cruise); all eigenvalues negative (stable)
- **Step 2 2D grid checks:** isothermal equilibrium residual `0.0e+00`, random-field conservation residual `9.4e-15`, 1D composite-wall conduction relative error `1.40e-14`, transient mission energy balance `1.96e-15` (sealed) and `5.41e-15` (vented)
- **Step 1 vs. Step 2 cross-check (sealed):** Step 1 omits conduction into the CF-PLA mount, so it remains warmer than the 2D block means across all three components (Motor `+24.1 °C`, ESC `+24.5 °C`, Battery `+2.2 °C`).

## Assumptions & Limitations

- **Scale / aircraft configuration:** The `2.0 kg` all-up weight modeled here represents the small-scale **ATA-001** test/prototype configuration, not the full-scale 15–25 kg ATA aircraft.
- **No internal CFD:** Internal nacelle airflow is not solved with CFD; cooling from the vent is modeled as a uniform mass-flow heat sink (`g_vent`, representing `m_dot * cp`) distributed evenly across all `AIR` cavity cells. Flow separation, dead zones, and intake geometry differences (flush slot vs. NACA scoop) are all lumped into `c_vent`.
- **Radiation and solar load disabled by default:** Both `rad_emissivity = 0.0` and `solar_W_m2 = 0.0` are turned off in the baseline to isolate internal electrical heating and forced convection (and avoid relying on radiative cooling in the baseline estimate). Turn them on explicitly for outdoor sunny-day runs.
- **2D cross-section (no spanwise conduction):** The finite-volume grid covers one longitudinal mid-plane slice with uniform depth `L_Z = 48 mm`. It neglects 3D heat spreading along the wingspan, conduction along the carbon spar into the wing, and convective cooling on the side walls of the battery bay.
- **Conservative motor no-load loss (`f_iron_heat = 1.0`):** Treats 100% of measured motor idle power (~`9.1 W` at cruise RPM) as stator heating. In real brushless motors, part of that idle draw goes into aerodynamic windage, bearing drag, and rotor/ESC losses, which is why the baseline motor and CF-PLA mount exceed limits even at `20 °C`.
- **Simplified aero and convection correlations:** Slipstream velocities use 1D actuator-disk theory with estimated wake-fraction factors (`F_HUB_WASH`, `F_NECK_WASH`, `F_WING_WASH`). External heat transfer uses a laminar flat-plate Nusselt correlation, and the motor uses bell diameter (`L_M = 33.9 mm`) rather than axial length (`20 mm`), which reduces `h` slightly on the conservative side.
- **Linear, uncorrelated uncertainty propagation:** Sensitivities come from one-at-a-time `+1σ` perturbations fed into `uncertainties`, so nonlinear couplings and correlated inputs (e.g., high ambient temperature paired with higher airframe weight) are only approximated.

## Suggested Next Steps

1. Run a static bench test on the ESC inside the printed neck to measure actual temperature rise and loss (`r_e0` + `k_cav_eff` together account for `60.5%` of ESC peak variance)—shrinking those two error bars will likely allow a smaller slot than `3.00 cm²`.
2. Measure unloaded motor temperature rise to pin down a realistic `f_iron_heat` instead of assuming `1.0`.
3. Consider swapping the CF-PLA front motor mount for G10, aluminum, or higher-Tg filament (e.g. PA-CF), since neck venting cannot remove heat from the front mount.