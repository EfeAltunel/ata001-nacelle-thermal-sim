"""
Electro-thermal simulation of the inner nacelle (N1) on ATA-001.

Sizing question: how large does the neck cooling vent need to be so that
the ESC and battery stay within temperature limits without adding excessive
cruise drag?

Workflow (same order as the code):
  Step 0  aero      shaft power per motor + prop-wash speeds per flight phase
  Step 1  lumped    3-node model (motor, ESC, battery), classical RK4 + SymPy checks
  Step 2  2D grid   nacelle cross-section solved with explicit FTCS
  Step 3  sizing    vent sweep + linear error propagation (`uncertainties`)
  Step 4  plot      summary dashboard saved as uav_thermal_dashboard.png

Provenance tags: datasheet/report page where published, [EST] = not in sheets,
[TEXTBOOK] = standard air/material value, [ASSUMPTION] = scenario choice.
"""

from types import SimpleNamespace

import numpy as np
import matplotlib.pyplot as plt
import sympy as sp
from matplotlib.patches import Rectangle
from uncertainties import ufloat


# --- 1. Configuration ---
CONFIG = {
    # Environment
    "T_amb_C": 20.0,              # ambient air [C] (e.g. 35.0 for a hot summer day)
    "T0_C": None,                 # initial uniform temp [C] (None -> T_amb_C)
    "altitude_m": 0.0,            # altitude MSL [m] (ISA troposphere, < 11 km)
    "headwind_ms": 0.0,           # steady headwind [m/s] (extends cruise time for fixed range)
    "solar_W_m2": 0.0,            # solar load on top surface [W/m^2] (0 = off, 800-1000 = full sun)
    "solar_absorptivity": 0.45,   # shell absorptivity [-] (light LW-PLA ~0.3-0.5, dark ~0.8)
    "rad_emissivity": 0.0,        # surface emissivity [-] (0 = radiation off, typical ~0.85)

    # Aircraft and mission profile
    "AUW_kg": 2.0,                # all-up weight [kg]
    "hover_s": 120.0,             # takeoff hover [s]
    "cruise_s": 900.0,            # zero-wind cruise duration [s]
    "cruise_v_ms": 16.0,          # cruise TAS [m/s] (~1.8 * V_stall, ATA-001 p.11)
    "landing_s": 120.0,           # landing hover [s]
    "front_block_frac": 0.50,     # fraction of motor front face blocked by prop hub (0..1)
    "f_iron_heat": 1.0,           # share of no-load/iron loss heating the stator (1.0 = worst case)

    # Vent sweep and geometry/drag constraints
    "vent_sizes_cm2": [0.0, 0.25, 0.50, 0.75, 1.0, 1.5, 2.0, 3.0],
    "c_vent": 0.50,               # slot velocity ratio v_vent / v_neck (0.25 flush ... 0.75 NACA)
    "cd_vent_recovery": 0.50,     # exhaust momentum recovery (0 = full loss, 0.5 = typical)
    "max_drag_penalty_pct": 5.0,  # max extra cruise drag from vent [%]
    "neck_wall_area_cm2": 7.5 * 4.8,  # one 75 x 48 mm neck side wall = 36 cm^2
    "max_wall_cut_pct": 10.0,     # max fraction of one neck wall cut out [%]

    # Margins and temperature limits [C]
    "design_margin_C": 5.0,       # required buffer below each limit [C]
    "n_sigma": 2.0,               # upper bound = nominal + n_sigma * sigma (2 -> ~97.7% one-sided)
    "T_lim_motor_C": 90.0,        # motor limit from report [C]
    "T_lim_n52_C": 80.0,          # N52 magnet demagnetization onset [C] [EST]
    "T_lim_pla_C": 55.0,          # PLA / LW-PLA / CF-PLA softening onset [C] [EST]
    "T_lim_esc_chip_C": 100.0,    # ESC MOSFETs / capacitors [C]
    "T_lim_batt_C": 60.0,         # Molicel P45B max discharge temp [C]
}

# 1-sigma input uncertainties: name -> (sigma, worse_dir, min, max, label) [EST]
# worse_dir = +1 means larger values run hotter, -1 means smaller values run hotter.
UNCERT_SPECS = {
    "T_amb_C": (2.0, +1, -30.0, 60.0, "ambient temp / forecast [C]"),
    "AUW_kg": (0.10, +1, 0.50, 5.00, "all-up weight [kg]"),
    "c_vent": (0.12, -1, 0.05, 1.00, "vent inlet velocity ratio [-]"),
    "k_lwpla": (0.012, -1, 0.02, 0.30, "LW-PLA conductivity [W/mK]"),
    "k_cav_eff": (0.030, -1, 0.03, 0.50, "neck cavity k_eff [W/mK]"),
    "h_scale": (0.15, -1, 0.50, 1.80, "convection h(v) multiplier [-]"),
    "front_block_frac": (0.10, +1, 0.00, 0.95, "prop hub blockage [-]"),
    "r_m0": (0.006, +1, 0.01, 0.50, "motor phase + lead R [Ohm]"),
    "r_e0": (0.003, +1, 0.002, 0.10, "ESC R_DS(on) + shunt [Ohm]"),
    "q_sw_scale": (0.20, +1, 0.40, 2.00, "ESC switching loss scale [-]"),
}


# --- 2. Hardware & Geometry Constants ---
G_ACC, R_GAS_AIR, SIGMA_SB = 9.81, 287.05, 5.670374e-8
H_NAT, RHO_REF = 8.0, 1.20  # natural convection floor [W/m^2K]; bench-test air density [kg/m^3]

# Wing polar (ATA-001 p.3, 5-6)
B_WING = 1.6055
S_WING = 2.0 * (0.1810 * 0.180 + 0.5619 * 0.5 * (0.180 + 0.1442) + 0.0599 * 0.120)  # ~0.262 m^2
AR_WING = B_WING**2 / S_WING  # ~9.85
CD0_AIRFRAME, OSWALD_E, ETA_BLADE = 0.045, 0.80, 0.67  # [EST]

# Gemfan 7042-2 propeller (ATA-001 p.8, 10; static bench data: 2812-1100KV @ 22.2 V)
D_PROP, P_PITCH = 7.0 * 0.0254, 4.2 * 0.0254  # 0.1778 m diameter, 0.1067 m pitch
A_DISK = np.pi * D_PROP**2 / 4.0  # 0.02483 m^2
GEMFAN_7042_STATIC = np.array([  # [RPM, static thrust in g]
    [9666, 399], [11514, 583], [13493, 815], [15554, 1079],
    [17007, 1320], [18358, 1568], [19531, 1770],
])
_n_s = GEMFAN_7042_STATIC[:, 0] / 60.0
_t_s = GEMFAN_7042_STATIC[:, 1] * 1e-3 * G_ACC
CT0_PROP = float(np.mean(_t_s / (RHO_REF * _n_s**2 * D_PROP**4)))  # ~0.1324, consistent with EMAX p.7
F_HUB_WASH, F_NECK_WASH, F_WING_WASH = 0.65, 0.60, 1.00  # [EST] fraction of v_i reaching each station

# Foamed LW-PLA shell (ATA-001 p.11)
T_WALL = 0.003  # [EST] effective wall thickness [m]

# Motor E1: EMAX ECO II 2807 KV1300 (449-0101096022.pdf p.3, 6-7; ATA-001 p.8, 10)
KV_MOTOR, R_M0_REF = 1300.0, 0.058  # EMAX p.6: KV1300, 58 mOhm @ 25 C
I_NL0, V_NL0 = 1.3, 10.0  # EMAX p.6: 1.3 A idle @ 10 V
M_M, ALPHA_CU, T_REF_C = 0.0476, 0.00393, 25.0
C_M = M_M * 450.0  # [EST] lumped heat capacity 21.4 J/K
L_M, H_M_BODY = 0.0339, 0.034 - 0.014  # D33.9 mm bell, 20 mm body excluding 14 mm shaft
RPM_HOVER_EMAX, T_HOV_REF = 10550.0, 0.500 * G_ACC
P_NL0 = V_NL0 * I_NL0 - I_NL0**2 * R_M0_REF  # 12.90 W at RPM_NL0
RPM_NL0 = KV_MOTOR * (V_NL0 - I_NL0 * R_M0_REF)

# Anchor hover shaft power to EMAX p.7 bench point (25.2 V, 4.0 A, 100.8 W, 500 g, 10550 RPM)
_vb_h = RPM_HOVER_EMAX / KV_MOTOR
_d_ref = (_vb_h + np.sqrt(_vb_h**2 + 4.0 * 25.2 * 4.0 * R_M0_REF)) / (2.0 * 25.2)  # PWM duty cycle
P_SHAFT_HOVER_REF = 100.80 - (4.0 / _d_ref)**2 * R_M0_REF - P_NL0 * (RPM_HOVER_EMAX / RPM_NL0)**1.5

# ESC E3: Holybro Tekko32 F4 45A (ESC spec p.1-2; ATA-001 p.8, 10, 12)
M_E = 0.0058
C_E = M_E * 830.0  # [EST] 4.81 J/K
A_ESC_PCB = 2.0 * (0.0343 * 0.0173) + 2.0 * (0.0343 + 0.0173) * 0.0045
R_E0_REF, ALPHA_SI = 0.012, 0.004  # [EST] 2*R_DS(on) + m50 shunt; Si temp coeff [TEXTBOOK]
Q_SW_HOVER, Q_SW_CRUISE = 0.8, 0.4  # [EST] switching + gate-drive loss [W]
L_NECK, H_NECK = 0.075, 0.048  # ATA-001 p.12 part 17: 75 x 48 x 48 mm
A_NECK_EXT = 4.0 * L_NECK * H_NECK  # 0.0144 m^2

# Battery E6: 2x Molicel INR-21700-P45B per nacelle (P45B v1.2 pdf; ATA-001 p.8, 10, 12)
N_CELLS, M_CELL = 2, 0.070  # 4S2P total = 8 cells, 70 g max each
V_BUS_NOM = 4.0 * 3.6  # 14.4 V nominal
E_PACK_J = 8.0 * 16.2 * 3600.0  # 129.6 Wh typical
C_B = N_CELLS * M_CELL * 1000.0  # [EST] 140 J/K
R_CELL0, BETA_ARR = 0.015, 2500.0  # 15 mOhm DC @ 50% SOC, Arrhenius beta [EST]
D_CELL, H_CELL = 0.02155, 0.07015
A_B = N_CELLS * (np.pi * D_CELL * H_CELL + 2.0 * np.pi * (D_CELL / 2.0)**2)  # 0.0110 m^2
L_CHORD = 0.180

# Numerics and 2D grid (55 x 16 cells, dx = 5 mm, dy = 3 mm)
DT_ODE, G_ME, G_EB = 0.5, 0.045, 0.015  # Step 1 dt [s]; lumped couplings [W/K]
DX, DY, NX, NY, L_Z = 0.005, 0.003, 55, 16, H_NECK
SAFETY_CFL = 0.80  # run at 80% of explicit Gershgorin dt limit

EXT, AIR, LWPLA, CFPLA, MOTOR, ESC, SPAR, BATT = range(8)
MAT_NAMES = ["EXT", "AIR", "LW-PLA", "CF-PLA", "MOTOR", "ESC", "K1-SPAR", "BATT-E6"]
MAT_K = np.array([0.0, 0.14, 0.06, 0.40, 25.0, 10.0, 0.70, 1.50])  # [EST] k [W/(m*K)]
MAT_RCP = np.array([0.0, 0.0, 3.75e5, 1.88e6, 0.0, 0.0, 8.0e5, 0.0])  # rho*cp [J/(m^3*K)]
# AIR rho*cp comes from air_properties(); MOTOR/ESC/BATT distribute C_M, C_E, C_B.

# Component regions (row slice, col slice) defined once for geometry, sources, and plotting.
SL_MOTOR = (slice(2, 14), slice(0, 4))    # 20 x 36 mm (EMAX p.6: D33.9 x 20 mm body)
SL_CFPLA = (slice(1, 15), slice(4, 8))    # 20 mm mount (ATA-001 p.12 part 20: 21 mm)
SL_AIR = (slice(1, 15), slice(8, 19))     # neck cavity (ATA-001 p.12 part 17: 75 x 48 mm)
SL_ESC = (slice(7, 9), slice(10, 17))     # 35 x 6 mm (Tekko32 p.1: 34.3 x 4.5 mm)
SL_SPAR = (slice(2, 7), slice(28, 31))    # 15 x 15 mm (ATA-001 p.13 K1: D14 mm)
SL_BATT = (slice(8, 15), slice(22, 50))   # 140 x 21 mm (2x P45B: 140.3 x 21.55 mm)
X_MOTOR_END, X_NECK_END = SL_MOTOR[1].stop, SL_AIR[1].stop

PEAK_BLOCKS = {"E1": SL_MOTOR, "CFPLA": SL_CFPLA, "ESC": SL_ESC, "E6": SL_BATT}
PHASES = ("Hover", "Cruise", "Landing")


def block_size(sl):
    return (sl[0].stop - sl[0].start) * (sl[1].stop - sl[1].start)


def make_params(cfg):
    return {
        **cfg,
        "k_lwpla": float(MAT_K[LWPLA]),
        "k_cav_eff": float(MAT_K[AIR]),
        "h_scale": 1.0,
        "r_m0": R_M0_REF,
        "r_e0": R_E0_REF,
        "q_sw_scale": 1.0,
    }


def validate_config(cfg):
    if cfg["cruise_v_ms"] - cfg["headwind_ms"] <= 1.0:
        raise ValueError("headwind_ms must leave > 1 m/s ground speed in cruise")
    if not (0.0 <= cfg["altitude_m"] < 11000.0):
        raise ValueError("altitude_m must be in [0, 11000) m (ISA troposphere)")
    if not (0.0 <= cfg["front_block_frac"] < 1.0):
        raise ValueError("front_block_frac must be in [0, 1)")
    if cfg["c_vent"] <= 0.0:
        raise ValueError("c_vent must be > 0")
    if not (0.0 <= cfg["rad_emissivity"] <= 1.0):
        raise ValueError("rad_emissivity must be in [0, 1]")
    if cfg["solar_W_m2"] < 0.0 or cfg["AUW_kg"] <= 0.0:
        raise ValueError("solar_W_m2 must be >= 0 and AUW_kg must be > 0")
    if not cfg["vent_sizes_cm2"] or any(a < 0.0 for a in cfg["vent_sizes_cm2"]):
        raise ValueError("vent_sizes_cm2 needs at least one non-negative entry")
    if min(cfg["hover_s"], cfg["cruise_s"], cfg["landing_s"]) <= 0.0:
        raise ValueError("all mission phases must have positive duration")


def start_temp(params):
    return params["T_amb_C"] if params["T0_C"] is None else params["T0_C"]


def get_limits(params):
    # Governing limit per part is the lowest constraint that applies to it.
    return {
        "E1": ("Motor E1", min(params["T_lim_n52_C"], params["T_lim_motor_C"])),
        "CFPLA": ("CF-PLA mount", params["T_lim_pla_C"]),
        "ESC": ("ESC E3", min(params["T_lim_pla_C"], params["T_lim_esc_chip_C"])),
        "E6": ("Battery E6", params["T_lim_batt_C"]),
    }


def verdict(t_upper, limit, margin):
    if t_upper <= limit - margin:
        return "PASS"
    if t_upper <= limit:
        return "TIGHT"
    return "FAIL"


# --- 3. Air Properties, Aerodynamics & Propulsion ---
def air_properties(t_amb_c, altitude_m):
    """ISA tropospheric pressure, ideal-gas density, and Sutherland viscosity."""
    t_k = t_amb_c + 273.15
    p = 101325.0 * (1.0 - 0.0065 * altitude_m / 288.15)**5.25588
    rho = p / (R_GAS_AIR * t_k)
    mu = 1.716e-5 * (t_k / 273.15)**1.5 * (273.15 + 110.4) / (t_k + 110.4)
    k = 0.0241 * (t_k / 273.15)**0.85
    cp = 1005.0 + 0.08 * (t_amb_c - 20.0)
    return {"p": p, "rho": rho, "mu": mu, "nu": mu / rho, "k": k, "cp": cp, "pr": mu * cp / k}


def h_flat_plate(v, length, air, h_scale=1.0):
    if v <= 0.0:
        return H_NAT * h_scale
    nu_bar = 0.664 * np.sqrt(v * length / air["nu"]) * air["pr"]**(1.0 / 3.0)
    return max(H_NAT, nu_bar * air["k"] / length) * h_scale


def h_rad_linear(t_amb_c, dT_ref, eps):
    """Linearized radiative transfer coefficient around T_amb + dT_ref."""
    if eps <= 0.0:
        return 0.0
    return 4.0 * eps * SIGMA_SB * (t_amb_c + 273.15 + dT_ref)**3


def h_total(v, length, dT_rad, params, air):
    return (
        h_flat_plate(v, length, air, params["h_scale"])
        + h_rad_linear(params["T_amb_C"], dT_rad, params["rad_emissivity"])
    )


def prop_slipstream(v_inf, thrust, air):
    """1D actuator disk: induced velocity v_i and far-wake slipstream speed."""
    v_i = -0.5 * v_inf + np.sqrt((0.5 * v_inf)**2 + thrust / (2.0 * air["rho"] * A_DISK))
    return v_i, v_inf + 2.0 * v_i


def solve_prop_rpm(v_inf, thrust, air):
    # From T = CT0 * rho * n^2 * D^4 * (1 - v_inf / (n * pitch))
    vp = v_inf / P_PITCH
    n = 0.5 * (vp + np.sqrt(vp**2 + 4.0 * thrust / (CT0_PROP * air["rho"] * D_PROP**4)))
    return 60.0 * n


def motor_conv_area(params):
    return np.pi * L_M * H_M_BODY + (1.0 - params["front_block_frac"]) * np.pi * (L_M / 2.0)**2


def cruise_drag_point(v_inf, a_vent_m2, params, air):
    """Cruise thrust/power per motor: parabolic polar plus ram-air vent drag."""
    weight = params["AUW_kg"] * G_ACC
    c_l = 2.0 * weight / (air["rho"] * v_inf**2 * S_WING)
    c_d = CD0_AIRFRAME + c_l**2 / (np.pi * OSWALD_E * AR_WING)
    d_af = weight / (4.0 * c_l / c_d)

    # Fixed-point loop: vent drag -> thrust -> v_i -> vent mass flow -> vent drag.
    d_vent = 0.0
    converged = False
    for _ in range(50):
        v_i, _ = prop_slipstream(v_inf, d_af + d_vent, air)
        m_dot = air["rho"] * a_vent_m2 * params["c_vent"] * (v_inf + F_NECK_WASH * v_i)
        d_new = m_dot * v_inf * (1.0 - params["cd_vent_recovery"])
        if abs(d_new - d_vent) < 1e-12:
            d_vent = d_new
            converged = True
            break
        d_vent = d_new
    if not converged:
        raise RuntimeError("Vent drag iteration did not converge")

    thrust = d_af + d_vent
    v_i, v_slip = prop_slipstream(v_inf, thrust, air)
    eta_p = ETA_BLADE * v_inf / (v_inf + v_i)
    return {
        "thrust": thrust,
        "p_shaft": thrust * v_inf / eta_p,
        "l_over_d": weight / (4.0 * thrust),
        "c_l": c_l,
        "v_i": v_i,
        "v_slip": v_slip,
        "drag_pen_pct": 100.0 * d_vent / d_af,
    }


def phase_point(dur, v_inf, a_vent_m2, params, air):
    is_hover = (v_inf == 0.0)
    if is_hover:
        thrust = params["AUW_kg"] * G_ACC / 4.0
        v_i, v_slip = prop_slipstream(0.0, thrust, air)
        # Momentum scaling P ~ T^1.5 / sqrt(rho) from EMAX bench hover point.
        p_shaft = P_SHAFT_HOVER_REF * (thrust / T_HOV_REF)**1.5 * np.sqrt(RHO_REF / air["rho"])
        l_over_d, c_l, drag_pen = np.nan, np.nan, 0.0
        v_wind = max(0.0, params["headwind_ms"])
    else:
        d = cruise_drag_point(v_inf, a_vent_m2, params, air)
        thrust, p_shaft = d["thrust"], d["p_shaft"]
        l_over_d, c_l, drag_pen = d["l_over_d"], d["c_l"], d["drag_pen_pct"]
        v_i, v_slip = d["v_i"], d["v_slip"]
        v_wind = v_inf

    v_neck = max(v_wind, v_inf + F_NECK_WASH * v_i)
    return {
        "duration": dur,
        "is_hover": is_hover,
        "v_inf": v_inf,
        "thrust": thrust,
        "rpm": solve_prop_rpm(v_inf, thrust, air),
        "p_shaft": p_shaft,
        "l_over_d": l_over_d,
        "c_l": c_l,
        "v_i": v_i,
        "v_slip": v_slip,
        "drag_pen_pct": drag_pen,
        "v_motor": max(v_wind, v_inf + F_HUB_WASH * v_i),
        "v_neck": v_neck,
        "v_wing": max(v_wind, v_inf + F_WING_WASH * v_i),
        "v_vent": params["c_vent"] * v_neck if a_vent_m2 > 0.0 else 0.0,
    }


def build_phase_aero(params, a_vent_m2=0.0):
    air = air_properties(params["T_amb_C"], params["altitude_m"])
    v_c = params["cruise_v_ms"]
    v_gnd = v_c - params["headwind_ms"]
    phase_inputs = {
        "Hover": (params["hover_s"], 0.0),
        "Cruise": (params["cruise_s"] * v_c / v_gnd, v_c),  # fixed ground distance
        "Landing": (params["landing_s"], 0.0),
    }
    aero = {"air": air, "a_vent_m2": a_vent_m2}
    for name in PHASES:
        aero[name] = phase_point(*phase_inputs[name], a_vent_m2, params, air)
    return aero


def report_env_aero(params, aero):
    air, h, c = aero["air"], aero["Hover"], aero["Cruise"]
    j_c = c["v_inf"] / ((c["rpm"] / 60.0) * D_PROP)  # advance ratio J
    print("--- Environment, Aero, Propulsion (sealed baseline) ---")
    print(
        f"  Env  : T_amb={params['T_amb_C']:.1f} C, alt={params['altitude_m']:.0f} m "
        f"(rho={air['rho']:.3f} kg/m^3, nu={air['nu'] * 1e5:.2f}e-5 m^2/s), "
        f"headwind={params['headwind_ms']:.1f} m/s, solar={params['solar_W_m2']:.0f} W/m^2, "
        f"eps={params['rad_emissivity']:.2f}"
    )
    print(
        f"  Prop : CT0={CT0_PROP:.4f}, hover RPM={h['rpm']:.0f} (EMAX ref={RPM_HOVER_EMAX:.0f}), "
        f"cruise {c['v_inf']:.1f} m/s ({c['duration']:.0f} s): L/D={c['l_over_d']:.2f}, "
        f"P_sh={c['p_shaft']:.1f} W, RPM={c['rpm']:.0f} (J={j_c:.2f})"
    )
    print(
        f"  Wash : hover v_m={h['v_motor']:.1f}, v_neck={h['v_neck']:.1f}, v_wing={h['v_wing']:.1f} m/s | "
        f"cruise v_m={c['v_motor']:.1f}, v_neck={c['v_neck']:.1f}, v_wing={c['v_wing']:.1f} m/s\n"
    )


# --- 4. Electrical & Thermal Loss Model ---
def v_bus_from_dod(dod):
    # Linear fit to P45B discharge curve (10 A, 23 C) scaled to 4S.
    return 4.0 * (4.05 - 0.90 * np.clip(dod, 0.0, 0.90))


def phase_current(rpm, p_shaft):
    # From V_bemf * I_ph = P_shaft + P_iron
    p_fe = P_NL0 * (rpm / RPM_NL0)**1.5
    v_bemf = rpm / KV_MOTOR
    return p_fe, v_bemf, (p_shaft + p_fe) / v_bemf


def operating_losses(rpm, p_shaft, is_hover, T_m, T_e, T_b, v_bus, params):
    """Per-nacelle heat generation [W] (temperature-dependent) and DC bus current [A]."""
    p_fe, v_bemf, i_ph = phase_current(rpm, p_shaft)

    r_m = params["r_m0"] * (1.0 + ALPHA_CU * (T_m - T_REF_C))
    q_m = i_ph**2 * r_m + params["f_iron_heat"] * p_fe  # positive feedback with T_m

    q_sw = (Q_SW_HOVER if is_hover else Q_SW_CRUISE) * params["q_sw_scale"]
    r_e = params["r_e0"] * (1.0 + ALPHA_SI * (T_e - T_REF_C))
    q_e = i_ph**2 * r_e + q_sw  # positive feedback with T_e

    i_bus = ((v_bemf + i_ph * r_m) / v_bus) * i_ph + q_e / v_bus
    r_c = R_CELL0 * np.exp(BETA_ARR * (1.0 / (T_b + 273.15) - 1.0 / (T_REF_C + 273.15)))
    q_b = N_CELLS * (2.0 * i_bus)**2 * r_c  # negative feedback: warmer cells lower R_int
    return q_m, q_e, q_b, i_bus


# --- 5. Step 1: 3-Node Lumped ODE & SymPy Verification ---
def build_symbolic_tools():
    """Exact 3x3 Jacobian for the lumped ODE and closed-form hover vent estimate."""
    Tm, Te, Tb = sp.symbols("T_m T_e T_b", real=True)
    p_fe, vb, iph, qsw = sp.symbols("P_fe V_b I_ph Q_sw", positive=True)
    gm, ge, gb, tamb, vbus = sp.symbols("g_m g_e g_b T_amb V_bus", positive=True)
    rm0, re0, ffe = sp.symbols("R_m0 R_e0 f_fe", nonnegative=True)

    rm = rm0 * (1 + ALPHA_CU * (Tm - T_REF_C))
    re = re0 * (1 + ALPHA_SI * (Te - T_REF_C))
    qm = iph**2 * rm + ffe * p_fe
    qe = iph**2 * re + qsw
    ibus = ((vb + iph * rm) / vbus) * iph + qe / vbus
    rc = R_CELL0 * sp.exp(BETA_ARR * (1 / (Tb + 273.15) - 1 / (T_REF_C + 273.15)))
    qb = N_CELLS * (2 * ibus)**2 * rc

    rhs = sp.Matrix([
        (qm - gm * (Tm - tamb) - G_ME * (Tm - Te)) / C_M,
        (qe - ge * (Te - tamb) + G_ME * (Tm - Te) - G_EB * (Te - Tb)) / C_E,
        (qb - gb * (Tb - tamb) + G_EB * (Te - Tb)) / C_B,
    ])
    j_fn = sp.lambdify(
        (Tm, Te, Tb, p_fe, vb, iph, qsw, gm, ge, gb, tamb, vbus, rm0, re0, ffe),
        rhs.jacobian([Tm, Te, Tb]),
        "numpy",
    )

    # Hover steady-state energy balance on the ESC cavity: Q_eff = dT * (g_shell + rho*cp*A_v*v_v)
    A_v, rho, cp, v_v, g_sh, Q, dT = sp.symbols("A_v rho cp v_v g_shell Q_e dT_max", positive=True)
    a_req = sp.solve(sp.Eq(Q / (g_sh + rho * cp * A_v * v_v), dT), A_v)[0]
    a_req_fn = sp.lambdify((Q, g_sh, rho, cp, v_v, dT), a_req, "numpy")
    return j_fn, a_req_fn


def ode_phase_terms(ap, params, air):
    r_wall = T_WALL / params["k_lwpla"]
    h_m = h_total(ap["v_motor"], L_M, 30.0, params, air)
    h_e = h_total(ap["v_neck"], L_NECK, 10.0, params, air)
    h_b = h_total(ap["v_wing"], L_CHORD, 5.0, params, air)

    r_e_in = 1.0 / (H_NAT * A_ESC_PCB)
    r_e_out = (r_wall + 1.0 / h_e) / A_NECK_EXT
    r_b = r_wall + 1.0 / h_b

    q_sol = params["solar_absorptivity"] * params["solar_W_m2"]
    g = np.array([motor_conv_area(params) * h_m, 1.0 / (r_e_in + r_e_out), A_B / r_b])
    q_s = np.array([
        q_sol * L_M * H_M_BODY,
        (q_sol / h_e) * (L_NECK * H_NECK / A_NECK_EXT) / (r_e_in + r_e_out),
        (q_sol / h_b) * (N_CELLS * D_CELL * H_CELL) / r_b,
    ])
    return {"g": g, "q_sol": q_s}


def ode_rhs(y, ap, terms, params, v_bus=None):
    # State vector: [T_m, T_e, T_b, E_in, E_lost, E_elec (all 4 motors)]
    T = y[:3]
    if v_bus is None:
        v_bus = v_bus_from_dod(y[5] / E_PACK_J)
    q_m, q_e, q_b, i_bus = operating_losses(
        ap["rpm"], ap["p_shaft"], ap["is_hover"], T[0], T[1], T[2], v_bus, params
    )
    q_in = np.array([q_m, q_e, q_b]) + terms["q_sol"]
    q_amb = terms["g"] * (T - params["T_amb_C"])
    q_me, q_eb = G_ME * (T[0] - T[1]), G_EB * (T[1] - T[2])
    return np.array([
        (q_in[0] - q_amb[0] - q_me) / C_M,
        (q_in[1] - q_amb[1] + q_me - q_eb) / C_E,
        (q_in[2] - q_amb[2] + q_eb) / C_B,
        q_in.sum(),
        q_amb.sum(),
        4.0 * v_bus * i_bus,
    ])


def rk4_step(f, y, dt):
    k1 = f(y)
    k2 = f(y + 0.5 * dt * k1)
    k3 = f(y + 0.5 * dt * k2)
    k4 = f(y + dt * k3)
    return y + (dt / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)


def run_step1(aero, params):
    """Integrate phase by phase so no time step crosses a power discontinuity."""
    air = aero["air"]
    n_steps = [max(1, int(round(aero[name]["duration"] / DT_ODE))) for name in PHASES]
    t = np.zeros(sum(n_steps) + 1)
    y = np.zeros((sum(n_steps) + 1, 6))
    y[0, :3] = start_temp(params)

    i = 0
    for name, n in zip(PHASES, n_steps):
        ap = aero[name]
        terms = ode_phase_terms(ap, params, air)
        dt = ap["duration"] / n

        def rhs(state):
            return ode_rhs(state, ap, terms, params)

        for _ in range(n):
            y[i + 1] = rk4_step(rhs, y[i], dt)
            t[i + 1] = t[i] + dt
            i += 1
    return t, y


def check_energy_step1(y, params):
    e_st = (y[-1, :3] - start_temp(params)) @ np.array([C_M, C_E, C_B])
    e_in, e_lost = y[-1, 3], y[-1, 4]
    rel_err = abs(e_in - (e_st + e_lost)) / max(e_in, 1e-30)
    print(f"  Energy balance  : E_in={e_in:.1f} J, rel_err={rel_err:.2e}")


def check_integrators_step1(aero, params):
    """Verify O(dt) Euler vs O(dt^4) RK4 convergence against exact fixed-loss motor solution."""
    air, ap = aero["air"], aero["Hover"]
    t_amb, t0 = params["T_amb_C"], start_temp(params)
    q_fix = operating_losses(ap["rpm"], ap["p_shaft"], True, T_REF_C, T_REF_C, T_REF_C, V_BUS_NOM, params)[0]
    g_fix = motor_conv_area(params) * h_total(ap["v_motor"], L_M, 30.0, params, air)
    tau = C_M / g_fix
    t_ss = t_amb + q_fix / g_fix
    t_exact = t_ss + (t0 - t_ss) * np.exp(-600.0 / tau)

    def rhs_lin(temp):
        return (q_fix - g_fix * (temp - t_amb)) / C_M

    print(f"  Analytical check: tau={tau:.1f} s, T_ss={t_ss:.1f} C (at t=600 s)")
    for scheme in ("Euler", "RK4"):
        errs = []
        for dt_c in (10.0, 5.0):
            t_num = t0
            for _ in range(int(round(600.0 / dt_c))):
                t_num = t_num + dt_c * rhs_lin(t_num) if scheme == "Euler" else rk4_step(rhs_lin, t_num, dt_c)
            errs.append(abs(t_num - t_exact))
        ratio = errs[0] / max(errs[1], 1e-300)
        expected = 2 if scheme == "Euler" else 16
        print(f"    {scheme:5s}: err(10s)={errs[0]:.2e} K, err(5s)={errs[1]:.2e} K, ratio={ratio:.2f}x (expect {expected})")


def check_jacobian_step1(aero, params, j_fn):
    """Compare SymPy Jacobian to central finite differences and check real-axis RK4 stability."""
    air, t_amb = aero["air"], params["T_amb_C"]
    for label in ("Hover", "Cruise"):
        ap = aero[label]
        terms = ode_phase_terms(ap, params, air)
        g_m, g_e, g_b = terms["g"]
        p_fe0, vb0, iph0 = phase_current(ap["rpm"], ap["p_shaft"])
        qsw0 = (Q_SW_HOVER if ap["is_hover"] else Q_SW_CRUISE) * params["q_sw_scale"]
        j_sym = np.asarray(
            j_fn(
                t_amb, t_amb, t_amb, p_fe0, vb0, iph0, qsw0,
                g_m, g_e, g_b, t_amb, V_BUS_NOM,
                params["r_m0"], params["r_e0"], params["f_iron_heat"],
            ),
            dtype=float,
        )
        j_fd = np.zeros((3, 3))
        h = 1e-5
        for j in range(3):
            s_p = np.full(6, t_amb)
            s_m = np.full(6, t_amb)
            s_p[3:] = 0.0
            s_m[3:] = 0.0
            s_p[j] += h
            s_m[j] -= h
            j_fd[:, j] = (
                ode_rhs(s_p, ap, terms, params, V_BUS_NOM)[:3]
                - ode_rhs(s_m, ap, terms, params, V_BUS_NOM)[:3]
            ) / (2.0 * h)
        j_err = np.max(np.abs(j_sym - j_fd)) / max(np.max(np.abs(j_sym)), 1e-30)
        eigs = np.linalg.eigvals(j_sym)
        lam = np.max(np.abs(eigs))
        print(
            f"  SymPy J [{label:6s}]: stable={np.all(eigs.real < 0)}, |lam_max|={lam:.4f} 1/s, "
            f"dt_max_RK4={2.785 / lam:.1f} s, vs FD err={j_err:.2e}"
        )


def report_vent_seed_step1(aero, params, a_req_fn, t_m_peak):
    air, ap = aero["air"], aero["Hover"]
    t_amb = params["T_amb_C"]
    t_esc = get_limits(params)["ESC"][1] - params["design_margin_C"]
    if t_esc <= t_amb:
        print("  SymPy vent seed : infeasible (T_amb >= ESC target)\n")
        return
    q_e = operating_losses(ap["rpm"], ap["p_shaft"], True, t_m_peak, t_esc, t_amb + 5.0, V_BUS_NOM, params)[1]
    q_e_eff = q_e + G_ME * max(0.0, t_m_peak - t_esc)
    g_e = ode_phase_terms(ap, params, air)["g"][1]
    v_v = params["c_vent"] * ap["v_neck"]
    a_seed = max(0.0, float(a_req_fn(q_e_eff, g_e, air["rho"], air["cp"], v_v, t_esc - t_amb))) * 1e4
    print(
        f"  SymPy vent seed : A_vent >= {a_seed:.2f} cm^2 "
        f"(nominal lumped hover + G_ME, ESC target {t_esc:.1f} C)\n"
    )


def report_step1(t, y, aero, params, j_fn, a_req_fn):
    dod_end = y[-1, 5] / E_PACK_J
    print(
        f"--- Step 1: 3-node lumped ODE (mission={y[-1, 5] / 3600.0:.1f} Wh, "
        f"DoD={dod_end * 100.0:.1f}%, V_bus={v_bus_from_dod(0.0):.2f}->{v_bus_from_dod(dod_end):.2f} V) ---"
    )
    if dod_end > 0.80:
        print("  WARNING: DoD > 80% (exceeds typical 20% Li-ion reserve)")
    for col, key in enumerate(("E1", "ESC", "E6")):
        label, lim = get_limits(params)[key]
        pk = y[:, col].max()
        print(f"  {label:10s}: peak={pk:5.1f} C (limit {lim:.0f} C, margin={lim - pk:+5.1f} C), final={y[-1, col]:5.1f} C")
    check_energy_step1(y, params)
    check_integrators_step1(aero, params)
    check_jacobian_step1(aero, params, j_fn)
    report_vent_seed_step1(aero, params, a_req_fn, float(y[:, 0].max()))


# --- 6. Step 2: 2D Transient Grid (Explicit FTCS) ---
def build_geometry(params, air):
    """Return 2D material map, conductivity k [W/mK], and cell capacity [J/(K*m)]."""
    mat = np.full((NY, NX), LWPLA, dtype=int)
    mat[:SL_MOTOR[0].start, :X_MOTOR_END] = EXT  # freestream above and below bare motor
    mat[SL_MOTOR[0].stop:, :X_MOTOR_END] = EXT
    for sl, mid in (
        (SL_MOTOR, MOTOR), (SL_CFPLA, CFPLA), (SL_AIR, AIR),
        (SL_ESC, ESC), (SL_SPAR, SPAR), (SL_BATT, BATT),
    ):
        mat[sl] = mid
    for mid, sl in ((MOTOR, SL_MOTOR), (ESC, SL_ESC), (BATT, SL_BATT)):
        assert (mat == mid).sum() == block_size(sl), f"Block {MAT_NAMES[mid]} overlapped on grid"

    k_tab, rcp_tab = MAT_K.copy(), MAT_RCP.copy()
    k_tab[LWPLA], k_tab[AIR] = params["k_lwpla"], params["k_cav_eff"]
    rcp_tab[AIR] = air["rho"] * air["cp"]
    k = k_tab[mat]
    c_cell = rcp_tab[mat] * DX * DY
    for mid, c_tot in ((MOTOR, C_M), (ESC, C_E), (BATT, C_B)):
        mask = (mat == mid)
        c_cell[mask] = c_tot / (mask.sum() * L_Z)
    return mat, k, c_cell


def harmonic_k(k1, k2, active):
    # Harmonic mean represents two half-cells in thermal series across a face.
    return np.where(active, 2.0 * k1 * k2 / np.maximum(k1 + k2, 1e-30), 0.0)


def build_conductances(mat, k, ap, a_vent_m2, params, air):
    """Internal, boundary, and vent conductances per unit depth [W/(K*m)]."""
    solid, ext = (mat != EXT), (mat == EXT)
    k_s = np.where(solid, k, 1.0)

    h_m = h_total(ap["v_motor"], L_M, 30.0, params, air)
    h_x = np.full(NX, h_total(ap["v_wing"], L_CHORD, 5.0, params, air))
    h_x[:X_MOTOR_END] = h_m
    h_x[X_MOTOR_END:X_NECK_END] = h_total(ap["v_neck"], L_NECK, 10.0, params, air)

    # Vertical faces (x-direction)
    s_l, s_r = solid[:, :-1], solid[:, 1:]
    gx = harmonic_k(k[:, :-1], k[:, 1:], s_l & s_r) * (DY / DX)
    gx += np.where(ext[:, :-1] & s_r, DY / (0.5 * DX / k_s[:, 1:] + 1.0 / h_x[None, 1:]), 0.0)
    gx += np.where(s_l & ext[:, 1:], DY / (0.5 * DX / k_s[:, :-1] + 1.0 / h_x[None, :-1]), 0.0)

    # Horizontal faces (y-direction)
    s_t, s_b = solid[:-1, :], solid[1:, :]
    gy = harmonic_k(k[:-1, :], k[1:, :], s_t & s_b) * (DX / DY)
    gy += np.where(ext[:-1, :] & s_b, DX / (0.5 * DY / k_s[1:, :] + 1.0 / h_x[None, :]), 0.0)
    gy += np.where(s_t & ext[1:, :], DX / (0.5 * DY / k_s[:-1, :] + 1.0 / h_x[None, :]), 0.0)

    # Outer edges: left face (partially hub-blocked motor front), top, bottom
    g_left = np.where(solid[:, 0], DY / (0.5 * DX / k_s[:, 0] + 1.0 / h_m), 0.0)
    g_left = np.where(mat[:, 0] == MOTOR, g_left * (1.0 - params["front_block_frac"]), g_left)
    g_top = np.where(solid[0, :], DX / (0.5 * DY / k_s[0, :] + 1.0 / h_x), 0.0)
    g_bot = np.where(solid[-1, :], DX / (0.5 * DY / k_s[-1, :] + 1.0 / h_x), 0.0)

    # Uniformly distribute m_dot * cp vent exchange over all neck air cells.
    g_vent = np.zeros_like(k)
    if a_vent_m2 > 0.0 and ap["v_vent"] > 0.0:
        air_mask = (mat == AIR)
        g_vent[air_mask] = air["rho"] * a_vent_m2 * ap["v_vent"] * air["cp"] / (air_mask.sum() * L_Z)

    sum_g = g_vent.copy()
    sum_g[:, :-1] += gx
    sum_g[:, 1:] += gx
    sum_g[:-1, :] += gy
    sum_g[1:, :] += gy
    sum_g[:, 0] += g_left
    sum_g[0, :] += g_top
    sum_g[-1, :] += g_bot
    return {"x": gx, "y": gy, "left": g_left, "top": g_top, "bot": g_bot, "vent": g_vent, "sum": sum_g}


def net_heat_flow(T, g, t_amb):
    fx = g["x"] * (T[:, :-1] - T[:, 1:])
    fy = g["y"] * (T[:-1, :] - T[1:, :])
    fl = g["left"] * (T[:, 0] - t_amb)
    ft = g["top"] * (T[0, :] - t_amb)
    fb = g["bot"] * (T[-1, :] - t_amb)

    q = np.zeros_like(T)
    q[:, :-1] -= fx
    q[:, 1:] += fx
    q[:-1, :] -= fy
    q[1:, :] += fy
    q[:, 0] -= fl
    q[0, :] -= ft
    q[-1, :] -= fb
    return q, fl, ft, fb


def ftcs_dt_limit(mat, c_cell, g, ap, params):
    """
    Explicit FTCS stability limit (Gershgorin): dt_i = c_i / (sum_G_i + dQ/dT_i).
    The dQ/dT term accounts for positive thermal feedback in motor/ESC resistive
    losses (higher temperature raises R(T), generating more Joule heat).
    """
    _, _, i_ph = phase_current(ap["rpm"], ap["p_shaft"])
    dq = np.zeros_like(c_cell)
    dq[SL_MOTOR] = i_ph**2 * params["r_m0"] * ALPHA_CU / (block_size(SL_MOTOR) * L_Z)
    dq[SL_ESC] = i_ph**2 * params["r_e0"] * ALPHA_SI / (block_size(SL_ESC) * L_Z)
    dt_grid = np.where(mat != EXT, c_cell / np.maximum(g["sum"] + dq, 1e-30), np.inf)
    ir, ic = np.unravel_index(np.argmin(dt_grid), dt_grid.shape)
    return float(dt_grid[ir, ic]), ir, ic


def validate_step2(params):
    """Check isothermal equilibrium, flux conservation, and 1D composite wall conduction."""
    air = air_properties(params["T_amb_C"], params["altitude_m"])
    mat, k, _ = build_geometry(params, air)
    t_amb = params["T_amb_C"]
    ap = {"v_motor": 16.0, "v_neck": 16.0, "v_wing": 16.0, "v_vent": 0.0}
    g = build_conductances(mat, k, ap, 0.0, params, air)
    solid = (mat != EXT)

    q0, _, _, _ = net_heat_flow(np.full((NY, NX), t_amb), g, t_amb)
    res_eq = float(np.max(np.abs(q0)))

    rng = np.random.default_rng(1)
    t_rnd = np.where(solid, t_amb + 40.0 * rng.random((NY, NX)), t_amb)
    q, fl, ft, fb = net_heat_flow(t_rnd, g, t_amb)
    p_loss = q[mat == EXT].sum() + fl.sum() + ft.sum() + fb.sum()
    res_cons = abs(q[solid].sum() + p_loss) / max(abs(p_loss), 1e-30)

    # Analytical 1D composite wall: 4 cells CF-PLA | 4 cells LW-PLA
    n, k1, k2, h = 8, MAT_K[CFPLA], params["k_lwpla"], 40.0
    ks = np.array([k1] * 4 + [k2] * 4)
    g_f = harmonic_k(ks[:-1], ks[1:], np.ones(n - 1, dtype=bool)) / DX
    g_l, g_r = 1.0 / (0.5 * DX / k1 + 1.0 / h), 1.0 / (0.5 * DX / k2 + 1.0 / h)
    a_mat = np.diag(np.r_[g_f, 0.0] + np.r_[0.0, g_f]) - np.diag(g_f, 1) - np.diag(g_f, -1)
    a_mat[0, 0] += g_l
    a_mat[-1, -1] += g_r
    rhs = np.zeros(n)
    rhs[0], rhs[-1] = g_l * 60.0, g_r * 20.0
    t_wall = np.linalg.solve(a_mat, rhs)
    q_num = g_l * (60.0 - t_wall[0])
    q_ana = (60.0 - 20.0) / (4 * DX / k1 + 4 * DX / k2 + 2.0 / h)
    return res_eq, res_cons, abs(q_num - q_ana) / q_ana


def run_step2(params, a_vent_cm2=0.0, store_history=True):
    a_vent_m2 = a_vent_cm2 * 1e-4
    aero = build_phase_aero(params, a_vent_m2)
    air = aero["air"]
    mat, k, c_cell = build_geometry(params, air)
    solid, ext = (mat != EXT), (mat == EXT)
    t_amb, t0 = params["T_amb_C"], start_temp(params)

    inv_c = np.where(solid, 1.0 / np.maximum(c_cell, 1e-30), 0.0)
    inv_m, inv_e, inv_b = [1.0 / (block_size(sl) * L_Z) for sl in (SL_MOTOR, SL_ESC, SL_BATT)]
    blocks = list(PEAK_BLOCKS.values())
    top_exp = solid & np.vstack([np.ones((1, NX), dtype=bool), ext[:-1, :]])
    q_sol_line = params["solar_absorptivity"] * params["solar_W_m2"] * DX
    n_top = int(top_exp.sum())

    T = np.full((NY, NX), t0, dtype=float)
    T[ext] = t_amb
    peaks = np.full(len(blocks), float(t0))
    e_gen = e_solar = e_diss = e_vent = e_elec = t_now = 0.0
    t_log, h_max, h_mean, snaps, cfl_log = [0.0], [[t0] * len(blocks)], [[t0] * len(blocks)], {}, []

    for name in PHASES:
        ap = aero[name]
        dur = ap["duration"]
        g = build_conductances(mat, k, ap, a_vent_m2, params, air)
        has_vent = (a_vent_m2 > 0.0 and ap["v_vent"] > 0.0)

        dt_max, ir, ic = ftcs_dt_limit(mat, c_cell, g, ap, params)
        n_steps = max(1, int(np.ceil(dur / (SAFETY_CFL * dt_max))))
        dt = dur / n_steps
        dt_inv_c = dt * inv_c
        cfl_log.append((name, dt_max, MAT_NAMES[mat[ir, ic]], ir, ic, dt, n_steps))
        sample_every = max(1, n_steps // (24 if dur < 300 else 60))

        for s in range(1, n_steps + 1):
            v_bus = v_bus_from_dod(e_elec / E_PACK_J)
            q_m, q_e, q_b, i_bus = operating_losses(
                ap["rpm"], ap["p_shaft"], ap["is_hover"],
                T[SL_MOTOR].mean(), T[SL_ESC].mean(), T[SL_BATT].mean(), v_bus, params,
            )

            q_net, fl, ft, fb = net_heat_flow(T, g, t_amb)
            p_diss = q_net[ext].sum() + fl.sum() + ft.sum() + fb.sum()
            if has_vent:
                q_v = g["vent"] * (T - t_amb)
                q_net -= q_v
                e_vent += q_v.sum() * L_Z * dt
            if q_sol_line > 0.0:
                q_net[top_exp] += q_sol_line
                e_solar += q_sol_line * n_top * L_Z * dt
            q_net[SL_MOTOR] += q_m * inv_m
            q_net[SL_ESC] += q_e * inv_e
            q_net[SL_BATT] += q_b * inv_b

            T += q_net * dt_inv_c
            e_gen += (q_m + q_e + q_b) * dt
            e_diss += p_diss * L_Z * dt
            e_elec += 4.0 * v_bus * i_bus * dt
            t_now += dt

            t_blk = np.array([T[sl].max() for sl in blocks])
            np.maximum(peaks, t_blk, out=peaks)
            if store_history and (s % sample_every == 0 or s == n_steps):
                t_log.append(t_now)
                h_max.append(t_blk)
                h_mean.append([T[sl].mean() for sl in blocks])

        if not np.all(np.isfinite(T)):
            raise RuntimeError(f"FTCS diverged during {name} (non-finite temperatures)")
        if store_history:
            snaps[name] = T.copy()

    e_st = float(((T[solid] - t0) * c_cell[solid]).sum() * L_Z)
    e_in = e_gen + e_solar
    rel_err = abs(e_in - (e_st + e_diss + e_vent)) / max(e_in, 1e-30)
    if rel_err > 1e-8:
        raise RuntimeError(f"2D energy balance error exceeded tolerance: {rel_err:.2e}")

    return {
        "mat": mat,
        "t": np.array(t_log),
        "hist": np.array(h_max),
        "hist_mean": np.array(h_mean),
        "snaps": snaps,
        "peaks": dict(zip(PEAK_BLOCKS, map(float, peaks))),
        "eb": (e_gen, e_solar, e_st, e_diss, e_vent, rel_err),
        "cfl": cfl_log,
        "drag_pen_pct": aero["Cruise"]["drag_pen_pct"],
        "dod_end": e_elec / E_PACK_J,
        "mission_wh": e_elec / 3600.0,
        "a_vent_cm2": a_vent_cm2,
        "aero": aero,
    }


# --- 7. Step 3: Uncertainty Propagation & Vent Sizing ---
def run_uncertainty(params, a_vent_cm2, nom_peaks):
    """
    One-at-a-time +1 sigma perturbation toward the hot side to estimate dT/dp,
    combined via linear independent RSS error propagation (`uncertainties`).
    """
    comps = list(PEAK_BLOCKS)
    sens = {}
    for pname, (sigma, direction, lo, hi, _) in UNCERT_SPECS.items():
        dp = float(np.clip(params[pname] + direction * sigma, lo, hi)) - params[pname]
        if dp == 0.0:
            sens[pname] = {c: 0.0 for c in comps}
            continue
        p_pert = {**params, pname: params[pname] + dp}
        pk_p = run_step2(p_pert, a_vent_cm2, store_history=False)["peaks"]
        sens[pname] = {c: (pk_p[c] - nom_peaks[c]) / dp for c in comps}

    u_in = {pname: ufloat(params[pname], spec[0], tag=pname) for pname, spec in UNCERT_SPECS.items()}
    u_peaks, var_shares = {}, {}
    for c in comps:
        terms = [
            sens[pname][c] * (uvar - uvar.n)
            for pname, uvar in u_in.items()
            if sens[pname][c] != 0.0
        ]
        if terms:
            t_u = sum(terms, nom_peaks[c])
        else:
            # Avoid creating a zero-std UFloat (emits UserWarning in `uncertainties`).
            t_u = SimpleNamespace(n=nom_peaks[c], s=0.0, std_dev=0.0, error_components=lambda: {})
        u_peaks[c] = t_u

        shares = []
        if t_u.std_dev > 0.0:
            shares = [
                (v.tag or "?", 100.0 * err**2 / t_u.std_dev**2)
                for v, err in t_u.error_components().items()
            ]
            shares.sort(key=lambda item: item[1], reverse=True)
        var_shares[c] = shares
    return u_peaks, var_shares


def evaluate_vent(params, a_cm2):
    n_sig = params["n_sigma"]
    print(f"  A_vent = {a_cm2:4.2f} cm^2: nominal + {len(UNCERT_SPECS)} sensitivity runs...", flush=True)
    run = run_step2(params, a_cm2, store_history=True)
    u_peaks, var_shares = run_uncertainty(params, a_cm2, run["peaks"])
    upper = {c: u.n + n_sig * u.s for c, u in u_peaks.items()}
    lim = get_limits(params)
    cut_pct = 100.0 * a_cm2 / params["neck_wall_area_cm2"]
    ok_th = all(upper[c] <= lim[c][1] - params["design_margin_C"] for c in ("ESC", "E6"))
    ok_pen = (run["drag_pen_pct"] <= params["max_drag_penalty_pct"]) and (cut_pct <= params["max_wall_cut_pct"])
    return {
        "a_cm2": a_cm2,
        "run": run,
        "u_peaks": u_peaks,
        "var_shares": var_shares,
        "upper": upper,
        "cut_pct": cut_pct,
        "drag_pct": run["drag_pen_pct"],
        "ok_th": ok_th,
        "ok_pen": ok_pen,
        "feasible": ok_th and ok_pen,
    }


def size_vent(params):
    """Select smallest vent satisfying ESC/E6 thermal margin, drag, and wall cutout limits."""
    sizes = sorted(set(params["vent_sizes_cm2"]))
    print("--- Step 2/3: 2D grid validation + vent sweep ---")
    res_eq, res_cons, wall_err = validate_step2(params)
    print(f"  Validation: eq_res={res_eq:.1e}, cons_res={res_cons:.1e}, 1D_wall_rel_err={wall_err:.2e}")

    rows = [evaluate_vent(params, a) for a in sizes]
    lim = get_limits(params)
    margin = params["design_margin_C"]
    feasible_idx = [i for i, r in enumerate(rows) if r["feasible"]]

    if feasible_idx:
        sel = rows[feasible_idx[0]]
        front_bad = [k for k in ("E1", "CFPLA") if verdict(sel["upper"][k], lim[k][1], margin) != "PASS"]
        if not front_bad:
            mode = "all rules met"
        else:
            mode = f"ESC/E6 met; {'/'.join(front_bad)} over target"
    else:
        pool = [i for i, r in enumerate(rows) if r["ok_pen"]] or list(range(len(rows)))
        sel = rows[min(pool, key=lambda i: rows[i]["upper"]["ESC"])]
        mode = "FALLBACK: no vent meets ESC/E6 rules"

    r_pass = rows[0]["run"] if rows[0]["a_cm2"] == 0.0 else run_step2(params, 0.0, store_history=True)
    sw = {"rows": rows, "sel": sel, "a_opt": sel["a_cm2"], "mode": mode, "r_pass": r_pass}
    report_sweep(params, sw)
    return sw


def report_sweep(params, sw):
    n_sig, margin = params["n_sigma"], params["design_margin_C"]
    lim, sel = get_limits(params), sw["sel"]
    esc_target = lim["ESC"][1] - margin

    print(
        f"\n  Vent sweep (ESC +{n_sig:.0f}σ <= {esc_target:.1f} C, "
        f"drag <= {params['max_drag_penalty_pct']:.1f}%, cut-out <= {params['max_wall_cut_pct']:.1f}%):"
    )
    print(f"    A_vent | Cut%  | Drag% | ESC_nom | ESC_+{n_sig:.0f}σ | E6_nom | E1_nom | Status")
    print("    -------+-------+-------+---------+---------+--------+--------+--------")
    for r in sw["rows"]:
        pk = r["run"]["peaks"]
        st = "BEST" if r is sel else ("OK" if r["feasible"] else ("CUT/DRG" if not r["ok_pen"] else "HOT"))
        print(
            f"    {r['a_cm2']:5.2f}  | {r['cut_pct']:4.1f}% | {r['drag_pct']:4.1f}% | "
            f"{pk['ESC']:6.1f}  | {r['upper']['ESC']:6.1f}  | {pk['E6']:5.1f}  | {pk['E1']:5.1f}  | {st}"
        )

    for tag, run in (("Passive (0.00 cm^2)", sw["r_pass"]), (f"Selected ({sel['a_cm2']:.2f} cm^2)", sel["run"])):
        eb, cfl0 = run["eb"], run["cfl"][0]
        print(
            f"  {tag:20s}: E_in={eb[0] + eb[1]:.0f} J, rel_err={eb[5]:.2e}, "
            f"dt_max={cfl0[1] * 1e3:.2f} ms ({cfl0[2]} at ({cfl0[3]},{cfl0[4]}))"
        )

    print(f"\n--- Reliability summary @ A_opt = {sel['a_cm2']:.2f} cm^2 ({sw['mode']}) ---")
    for key, (label, limit) in lim.items():
        tu, up = sel["u_peaks"][key], sel["upper"][key]
        print(
            f"  {label:13s}: {tu.n:5.1f} +/- {tu.s:4.1f} C | +{n_sig:.1f}σ={up:5.1f} C | "
            f"target={limit - margin:4.1f} C (limit {limit:.0f}) [{verdict(up, limit, margin)}]"
        )

    print("  Top variance contributions to ESC peak:")
    for pname, pct in sel["var_shares"]["ESC"][:5]:
        print(f"    {pname:18s}: {pct:5.1f}%  ({UNCERT_SPECS[pname][4]})")

    if any(verdict(sel["upper"][k], lim[k][1], margin) != "PASS" for k in ("E1", "CFPLA")):
        print(
            "  Note: neck venting does not cool the motor or CF-PLA front mount. "
            "Consider G10 / Al / PA-CF and check f_iron_heat."
        )


def report_cross_check(y_ode, r_pass):
    # Step 1 omits conduction into the CF-PLA mount, so sealed peak should be >= Step 2 block mean.
    print("\n--- Cross-check: Step 1 (lumped) vs Step 2 (2D block mean, sealed) ---")
    h_mean = r_pass["hist_mean"]
    for col, key, lbl in ((0, "E1", "Motor E1"), (1, "ESC", "ESC E3"), (2, "E6", "Battery E6")):
        t1, t2 = y_ode[:, col].max(), h_mean[:, list(PEAK_BLOCKS).index(key)].max()
        flag = "OK (Step 1 >= Step 2)" if t1 >= t2 - 2.0 else "CHECK: Step 2 hotter than Step 1"
        print(f"  {lbl:10s}: Step 1 = {t1:5.1f} C | Step 2 = {t2:5.1f} C | diff = {t1 - t2:+5.1f} C  [{flag}]")


# --- 8. Summary Dashboard ---
# Okabe-Ito colorblind-safe palette
COL = {"E1": "#D55E00", "CFPLA": "#CC79A7", "ESC": "#0072B2", "E6": "#009E73"}
VCOL = {"PASS": "#2E7D32", "TIGHT": "#F9A825", "FAIL": "#C62828"}
BOXES = ((SL_MOTOR, "E1"), (SL_CFPLA, "CF-PLA"), (SL_ESC, "ESC"), (SL_SPAR, "K1"), (SL_BATT, "E6"))


def box_rect(sl):
    return sl[1].start, sl[0].start, sl[1].stop - sl[1].start, sl[0].stop - sl[0].start


def phase_bands(ax, aero):
    t = 0.0
    for name in PHASES:
        d = aero[name]["duration"] / 60.0
        if name != "Cruise":
            ax.axvspan(t, t + d, color="0.5", alpha=0.10, lw=0)
        ax.text(
            t + 0.5 * d, 1.0, name, transform=ax.get_xaxis_transform(),
            ha="center", va="bottom", fontsize=7.5, color="0.4",
        )
        t += d
    ax.set_xlim(0.0, t)


def panel_heatmap(ax, snap, mat, params, vmax, title):
    arr = np.where(mat == EXT, np.nan, snap)
    cmap = plt.get_cmap("inferno").copy()
    cmap.set_bad("0.85")
    im = ax.imshow(
        arr, origin="upper", cmap=cmap, aspect="auto",
        vmin=params["T_amb_C"], vmax=vmax, extent=[0, NX * DX * 1e3, NY * DY * 1e3, 0],
    )
    esc_lim = get_limits(params)["ESC"][1]
    if np.nanmin(arr) < esc_lim < np.nanmax(arr):
        ax.contour(
            (np.arange(NX) + 0.5) * DX * 1e3,
            (np.arange(NY) + 0.5) * DY * 1e3,
            np.ma.masked_invalid(arr),
            levels=[esc_lim], colors="white", linewidths=1.2, linestyles="--",
        )
    for sl, lbl in BOXES:
        c, r, w, h = box_rect(sl)
        ax.add_patch(Rectangle((c * DX * 1e3, r * DY * 1e3), w * DX * 1e3, h * DY * 1e3, fill=False, ec="cyan", lw=0.9))
        ax.text(
            (c + 0.5 * w) * DX * 1e3, (r + 0.5 * h) * DY * 1e3, lbl, color="white",
            fontsize=7, ha="center", va="center", weight="bold",
            bbox=dict(boxstyle="round,pad=0.15", fc="black", alpha=0.45, ec="none"),
        )
    ax.text(0.0, 1.02, "prop wash ->", transform=ax.transAxes, fontsize=7.5, color="tab:blue")
    ax.set_title(title, pad=16)
    ax.set_xlabel("front (motor) to rear [mm]")
    ax.grid(False)
    return im


def panel_peaks(ax, params, sw):
    r_p, r_o, a_opt = sw["r_pass"], sw["sel"]["run"], sw["a_opt"]
    lbl = {"E1": "Motor E1", "CFPLA": "CF-PLA mount", "ESC": "ESC E3", "E6": "Battery E6"}
    for i, key in enumerate(PEAK_BLOCKS):
        ax.plot(r_p["t"] / 60.0, r_p["hist"][:, i], color=COL[key], lw=2.0, label=lbl[key])
        ax.plot(r_o["t"] / 60.0, r_o["hist"][:, i], color=COL[key], lw=1.5, ls="--")

    groups = {}
    for _, (name, limit) in get_limits(params).items():
        groups.setdefault(limit, []).append(name)
    for limit, names in groups.items():
        ax.axhline(limit, color="0.3", ls=":", lw=1.0, label=f"limit {limit:.0f} °C ({', '.join(names)})")

    phase_bands(ax, r_o["aero"])
    ax.set_ylim(params["T_amb_C"] - 3.0, max(r_p["hist"].max(), max(groups)) + 22.0)
    ax.set(xlabel="flight time [min]", ylabel="peak temperature [°C]")
    ax.set_title(f"C: Step 2 grid peaks (solid = sealed, dashed = {a_opt:.2f} cm² vent)", pad=16)
    ax.legend(ncol=4, fontsize=7.5, loc="upper left", bbox_to_anchor=(0.0, 0.93))


def panel_step1(ax, params, t_ode, y_ode, sw):
    r_p = sw["r_pass"]
    names = {"E1": "Motor E1", "ESC": "ESC E3", "E6": "Battery E6"}
    for col, key in enumerate(("E1", "ESC", "E6")):
        ax.plot(t_ode / 60.0, y_ode[:, col], color=COL[key], lw=2.0, label=names[key])
        ax.plot(r_p["t"] / 60.0, r_p["hist_mean"][:, list(PEAK_BLOCKS).index(key)], color=COL[key], lw=1.5, ls=":")
    phase_bands(ax, r_p["aero"])
    ax.set_ylim(params["T_amb_C"] - 3.0, y_ode[:, :3].max() + 12.0)
    ax.set(xlabel="flight time [min]", ylabel="temperature [°C]")
    ax.set_title("D: Step 1 lumped (solid) vs Step 2 mean (dotted), sealed", pad=16)
    ax.legend(ncol=3, fontsize=7.5, loc="upper left", bbox_to_anchor=(0.0, 0.93))
    ax.text(
        0.55, 0.80,
        "Step 1 omits conduction into the CF-PLA mount,\nso it acts as a conservative upper bound (cross-check).",
        transform=ax.transAxes, ha="center", va="center", fontsize=7.5, color="0.35", style="italic",
    )


def panel_sweep(ax, params, sw):
    rows, sel = sw["rows"], sw["sel"]
    n_sig = params["n_sigma"]
    xs = [r["a_cm2"] for r in rows]
    nom = [r["run"]["peaks"]["ESC"] for r in rows]
    up = [r["upper"]["ESC"] for r in rows]
    target = get_limits(params)["ESC"][1] - params["design_margin_C"]

    ax.fill_between(xs, nom, up, color=COL["ESC"], alpha=0.15, lw=0)
    ax.plot(xs, nom, "o-", color=COL["ESC"], lw=2.0, ms=4, label="ESC nominal")
    ax.plot(xs, up, "-", color=COL["ESC"], lw=1.2, alpha=0.7, label=f"ESC nominal + {n_sig:.0f}σ")
    ax.scatter(
        xs, up, s=46, zorder=5,
        c=[VCOL["PASS"] if r["feasible"] else VCOL["FAIL"] for r in rows],
        edgecolors="white", lw=0.8, label="green = feasible, red = limit exceeded",
    )
    ax.axhline(target, color=VCOL["PASS"], ls="--", lw=1.2, label=f"target = limit - {params['design_margin_C']:.0f} °C")
    ax.axvline(sel["a_cm2"], color="0.3", lw=1.0, alpha=0.5)

    x_off, align = (-10, "right") if (max(xs) > 0.0 and sel["a_cm2"] >= 0.8 * max(xs)) else (0, "center")
    ax.annotate(
        "selected", (sel["a_cm2"], sel["upper"]["ESC"]),
        xytext=(x_off, 14), textcoords="offset points", ha=align, fontsize=8,
        color="0.25", arrowprops=dict(arrowstyle="-", color="0.4"),
    )
    ax.set_xlim(-0.08, max(xs) + 0.15)
    ax.set(xlabel="vent slot area [cm²]", ylabel="peak ESC temperature [°C]")
    ax.set_title("E: Step 3 vent sweep (cooling vs cruise drag)", pad=16)

    ax2 = ax.twinx()
    ax2.plot(xs, [r["drag_pct"] for r in rows], "^:", color="#8D6E63", lw=1.3, ms=4, label="cruise drag penalty [%]")
    ax2.axhline(
        params["max_drag_penalty_pct"], color="#8D6E63", ls="--", lw=0.9, alpha=0.6,
        label=f"max drag ({params['max_drag_penalty_pct']:.0f}%)",
    )
    ax2.set_ylabel("cruise drag penalty [%]", color="#8D6E63")
    ax2.tick_params(axis="y", colors="#8D6E63")
    drag_max = max(max(r["drag_pct"] for r in rows), params["max_drag_penalty_pct"])
    ax2.set_ylim(0.0, drag_max * 1.8)
    ax2.grid(False)
    ax2.spines["right"].set_visible(True)

    h1, l1 = ax.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax2.legend(h1 + h2, l1 + l2, fontsize=6.8, loc="upper right")


def panel_reliability(ax, params, sw):
    sel, margin, n_sig = sw["sel"], params["design_margin_C"], params["n_sigma"]
    lim = get_limits(params)
    keys = list(lim)
    xmax = max(max(sel["upper"].values()), max(limit for _, limit in lim.values())) + 38.0

    for y, key in enumerate(keys):
        _, limit = lim[key]
        nom, up = sel["u_peaks"][key].n, sel["upper"][key]
        v = verdict(up, limit, margin)
        ax.hlines(y, nom, up, color=COL[key], lw=4, alpha=0.5)
        ax.plot(nom, y, "o", color=COL[key], ms=8, label="nominal" if y == 0 else None)
        ax.plot(up, y, "D", color=VCOL[v], ms=8, mec="white", label=f"nominal + {n_sig:.0f}σ" if y == 0 else None)
        ax.plot([limit, limit], [y - 0.32, y + 0.32], color="black", lw=2.2, label="limit" if y == 0 else None)
        ax.plot([limit - margin] * 2, [y - 0.32, y + 0.32], color=VCOL["PASS"], lw=1.6, ls="--",
                label=f"target (limit - {margin:.0f} °C)" if y == 0 else None)
        ax.text(xmax, y, f"{up:.1f} °C  {v}", ha="right", va="center", fontsize=9, weight="bold", color=VCOL[v])

    ax.set_yticks(range(len(keys)))
    ax.set_yticklabels([f"{lim[k][0]}\n(limit {lim[k][1]:.0f} °C)" for k in keys], fontsize=8.5)
    ax.set_ylim(len(keys) - 0.5, -0.7)
    ax.set_xlim(params["T_amb_C"] - 2.0, xmax)
    ax.set_xlabel("peak temperature [°C]")
    ax.set_title(f"F: Component margins @ {sw['a_opt']:.2f} cm² vent", pad=28)
    ax.grid(True, axis="x")
    ax.grid(False, axis="y")
    ax.legend(ncol=4, fontsize=7.5, loc="lower left", bbox_to_anchor=(0.0, 1.0))


def plot_dashboard(params, t_ode, y_ode, sw, fname="uav_thermal_dashboard.png"):
    rc = {
        "font.size": 9, "axes.titlesize": 10.5, "axes.titleweight": "bold",
        "axes.titlelocation": "left", "axes.spines.top": False, "axes.spines.right": False,
        "axes.grid": True, "grid.alpha": 0.25, "legend.frameon": False,
    }
    with plt.rc_context(rc):
        fig, ax = plt.subplots(
            3, 2, figsize=(15, 12.5), layout="constrained",
            gridspec_kw={"height_ratios": [0.85, 1.0, 1.0]},
        )
        r_p, r_o = sw["r_pass"], sw["sel"]["run"]
        mat = r_o["mat"]
        t_end = sum(r_o["aero"][n]["duration"] for n in PHASES) / 60.0
        vmax = max(r_p["snaps"]["Landing"][mat != EXT].max(), r_o["snaps"]["Landing"][mat != EXT].max())
        vent_lbl = "sealed" if sw["a_opt"] == 0.0 else f"{sw['a_opt']:.2f} cm² vent"

        panel_heatmap(ax[0, 0], r_p["snaps"]["Landing"], mat, params, vmax, f"A: Sealed neck at touchdown (t = {t_end:.1f} min)")
        ax[0, 0].set_ylabel("height [mm]")
        im = panel_heatmap(ax[0, 1], r_o["snaps"]["Landing"], mat, params, vmax, f"B: Selected ({vent_lbl}) at touchdown")
        cb = fig.colorbar(im, ax=ax[0, :], pad=0.01, shrink=0.9)
        cb.set_label(f"°C  (dashed = {get_limits(params)['ESC'][1]:.0f} °C ESC/mount limit)")

        panel_peaks(ax[1, 0], params, sw)
        panel_step1(ax[1, 1], params, t_ode, y_ode, sw)
        panel_sweep(ax[2, 0], params, sw)
        panel_reliability(ax[2, 1], params, sw)

        verdicts = " | ".join(
            f"{name} {verdict(sw['sel']['upper'][key], limit, params['design_margin_C'])}"
            for key, (name, limit) in get_limits(params).items()
        )
        fig.suptitle(
            f"ATA-001 N1 thermal check: T_amb = {params['T_amb_C']:.0f} °C, alt = {params['altitude_m']:.0f} m, "
            f"headwind = {params['headwind_ms']:.1f} m/s, solar = {params['solar_W_m2']:.0f} W/m²\n"
            f"selected vent: {sw['a_opt']:.2f} cm² ({sw['mode']})  ->  {verdicts}",
            fontsize=12.5, weight="bold",
        )
        fig.savefig(fname, dpi=150)

# --- 9. Main ---
if __name__ == "__main__":
    validate_config(CONFIG)
    params = make_params(CONFIG)

    j_fn, a_req_fn = build_symbolic_tools()
    aero_base = build_phase_aero(params, a_vent_m2=0.0)
    report_env_aero(params, aero_base)

    # Step 1: lumped ODE + analytical/SymPy verification
    t_ode, y_ode = run_step1(aero_base, params)
    report_step1(t_ode, y_ode, aero_base, params, j_fn, a_req_fn)

    # Steps 2 & 3: 2D grid, error propagation, vent sizing
    sw = size_vent(params)
    report_cross_check(y_ode, sw["r_pass"])

    # Step 4: summary dashboard
    plot_dashboard(params, t_ode, y_ode, sw)
    print("\nSaved figure: uav_thermal_dashboard.png")
    plt.show()