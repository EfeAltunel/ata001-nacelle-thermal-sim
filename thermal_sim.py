import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from scipy import constants as const, integrate
from scipy.optimize import fsolve, leastsq
import sympy as sp

# --- 1. Settings you can tweak ---
CONFIG = {
    # Weather / environment
    "T_amb_C": 20.0, "T0_C": None, "altitude_m": 0.0, "headwind_ms": 0.0,
    "solar_W_m2": 0.0, "solar_absorptivity": 0.45, "rad_emissivity": 0.0,
    # Drone & flight plan
    "AUW_kg": 2.0, "hover_s": 120.0, "cruise_s": 900.0, "cruise_v_ms": 16.0,
    "landing_s": 120.0, "front_block_frac": 0.50, "f_iron_heat": 1.0,
    # Vent sizes to test & limits
    "vent_sizes_cm2": [0.0, 0.25, 0.50, 0.75, 1.0, 1.5, 2.0, 3.0],
    "c_vent": 0.50, "cd_vent_recovery": 0.50,
    "max_drag_penalty_pct": 5.0, "neck_wall_area_cm2": 36.0, "max_wall_cut_pct": 10.0,
    # Safety buffer & max allowed temps [C]
    "design_margin_C": 5.0, "n_sigma": 2.0,
    "T_lim_motor_C": 90.0, "T_lim_n52_C": 80.0,
    "T_lim_pla_C": 55.0, "T_lim_esc_chip_C": 100.0, "T_lim_batt_C": 60.0,
}

# Guess ranges for uncertain inputs: name -> (1-sigma, worse_dir, min, max, note)
UNCERT_SPECS = {
    "T_amb_C":          (2.0,   +1, -30.0, 60.0, "Outside air temp [C]"),
    "AUW_kg":           (0.10,  +1,  0.50, 5.00, "Weight tolerance [kg]"),
    "c_vent":           (0.12,  -1,  0.05, 1.00, "How well the vent catches air"),
    "k_lwpla":          (0.012, -1,  0.02, 0.30, "LW-PLA heat conduction [W/mK]"),
    "k_cav_eff":        (0.030, -1,  0.03, 0.50, "Neck air gap conduction [W/mK]"),
    "h_scale":          (0.15,  -1,  0.50, 1.80, "Air cooling multiplier"),
    "front_block_frac": (0.10,  +1,  0.00, 0.95, "How blocked the front motor face is"),
    "r_m0":             (0.006, +1,  0.01, 0.50, "Motor resistance [Ohm]"),
    "r_e0":             (0.003, +1,  0.002, 0.10, "ESC resistance [Ohm]"),
    "q_sw_scale":       (0.20,  +1,  0.40, 2.00, "ESC switching loss multiplier"),
}

# --- 2. Drone parts, air constants & grid setup ---
G_ACC, SIGMA_SB = const.g, const.Stefan_Boltzmann
R_GAS_AIR, H_NAT, RHO_REF, T_REF_C = 287.05, 8.0, 1.20, 25.0

# Wing & prop (Gemfan 7042-2)
B_WING = 1.6055
S_WING = 2.0 * (0.1810 * 0.180 + 0.5619 * 0.5 * (0.180 + 0.1442) + 0.0599 * 0.120)
AR_WING = B_WING**2 / S_WING
CD0_AIRFRAME, OSWALD_E, ETA_BLADE = 0.045, 0.80, 0.67
D_PROP, P_PITCH = 7.0 * 0.0254, 4.2 * 0.0254
A_DISK = np.pi * D_PROP**2 / 4.0
F_HUB_WASH, F_NECK_WASH, F_WING_WASH = 0.65, 0.60, 1.00

GEMFAN_7042_STATIC = np.array([
    [9666, 399], [11514, 583], [13493, 815], [15554, 1079],
    [17007, 1320], [18358, 1568], [19531, 1770],
])


def fit_ct0(data):
    x = RHO_REF * (data[:, 0] / 60.0) ** 2 * D_PROP**4
    y = data[:, 1] * 1e-3 * G_ACC
    p, cov, info, _, _ = leastsq(lambda k: y - k[0] * x, [0.13], full_output=True)
    s2 = np.sum(info["fvec"] ** 2) / max(len(y) - 1, 1)
    return float(p[0]), float(np.sqrt(cov[0, 0] * s2)) if cov is not None else 0.0


CT0_PROP, CT0_ERR = fit_ct0(GEMFAN_7042_STATIC)

# Motor (EMAX ECO II 2807 KV1300), ESC (Tekko32 F4 45A), Battery (2x P45B)
T_WALL, L_CHORD = 0.003, 0.180
KV_MOTOR, R_M0_REF, I_NL0, V_NL0 = 1300.0, 0.058, 1.3, 10.0
C_M, ALPHA_CU, L_M, H_M_BODY = 0.0476 * 450.0, 0.00393, 0.0339, 0.020
RPM_HOV_REF, T_HOV_REF = 10550.0, 0.500 * G_ACC
P_NL0 = V_NL0 * I_NL0 - I_NL0**2 * R_M0_REF
RPM_NL0 = KV_MOTOR * (V_NL0 - I_NL0 * R_M0_REF)
_vb = RPM_HOV_REF / KV_MOTOR
_d = (_vb + np.sqrt(_vb**2 + 4.0 * 25.2 * 4.0 * R_M0_REF)) / (2.0 * 25.2)
P_SH_HOV_REF = 100.80 - (4.0 / _d) ** 2 * R_M0_REF - P_NL0 * (RPM_HOV_REF / RPM_NL0) ** 1.5

C_E, R_E0_REF, ALPHA_SI = 0.0058 * 830.0, 0.012, 0.004
A_ESC_PCB = 2.0 * (0.0343 * 0.0173 + (0.0343 + 0.0173) * 0.0045)
Q_SW_HOV, Q_SW_CRUISE = 0.8, 0.4
L_NECK, H_NECK = 0.075, 0.048
A_NECK_EXT = 4.0 * L_NECK * H_NECK

N_CELLS, C_B, V_BUS_NOM = 2, 2 * 0.070 * 1000.0, 14.4
E_PACK_J, R_CELL0, BETA_ARR = 8.0 * 16.2 * 3600.0, 0.015, 2500.0
D_CELL, H_CELL = 0.02155, 0.07015
A_B = N_CELLS * (np.pi * D_CELL * H_CELL + 2.0 * np.pi * (D_CELL / 2.0) ** 2)

# Solver step size & 2D grid layout
DT_ODE, G_ME, G_EB = 0.5, 0.045, 0.015
DX, DY, NX, NY, L_Z, SAFETY_CFL = 0.005, 0.003, 55, 16, H_NECK, 0.80
EXT, AIR, LWPLA, CFPLA, MOTOR, ESC, SPAR, BATT = range(8)
MAT_NAMES = ["EXT", "AIR", "LW-PLA", "CF-PLA", "MOTOR", "ESC", "K1-SPAR", "BATT-E6"]
BASE_K = np.array([0.0, 0.14, 0.06, 0.40, 25.0, 10.0, 0.70, 1.50])
BASE_RCP = np.array([0.0, 0.0, 3.75e5, 1.88e6, 0.0, 0.0, 8.0e5, 0.0])


# --- 3. Helper functions (air, flight loads, heat losses, probability) ---
def base_params(cfg):
    return {**cfg, "k_lwpla": BASE_K[LWPLA], "k_cav_eff": BASE_K[AIR],
            "h_scale": 1.0, "r_m0": R_M0_REF, "r_e0": R_E0_REF, "q_sw_scale": 1.0}


def validate_config(cfg):
    assert cfg["cruise_v_ms"] - cfg["headwind_ms"] > 1.0, "Ground speed needs to be > 1 m/s"
    assert 0.0 <= cfg["altitude_m"] < 11000.0, "Altitude needs to be between 0 and 11,000 m"
    assert 0.0 <= cfg["front_block_frac"] < 1.0, "front_block_frac needs to be in [0, 1)"
    assert cfg["c_vent"] > 0.0 and min(cfg["hover_s"], cfg["cruise_s"], cfg["landing_s"]) > 0.0
    assert cfg["vent_sizes_cm2"] and all(a >= 0.0 for a in cfg["vent_sizes_cm2"])


def air_props(T_c, alt_m):
    T_k = T_c + 273.15
    p = 101325.0 * (1.0 - 0.0065 * alt_m / 288.15) ** 5.25588
    rho = p / (R_GAS_AIR * T_k)
    mu = 1.716e-5 * (T_k / 273.15) ** 1.5 * ((273.15 + 110.4) / (T_k + 110.4))
    k = 0.0241 * (T_k / 273.15) ** 0.85
    cp = 1005.0 + 0.08 * (T_c - 20.0)
    return {"p": p, "rho": rho, "mu": mu, "nu": mu / rho, "k": k, "cp": cp, "pr": mu * cp / k}


def h_conv(v, L, air, h_scale=1.0, dT_rad=0.0, eps=0.0, T_amb=20.0):
    h_c = H_NAT if v <= 0.0 else max(H_NAT, 0.664 * np.sqrt(v * L / air["nu"]) * air["pr"] ** (1 / 3) * air["k"] / L)
    h_r = 4.0 * eps * SIGMA_SB * (T_amb + 273.15 + dT_rad) ** 3 if eps > 0.0 else 0.0
    return h_c * h_scale + h_r


def slipstream(v_inf, thrust, air):
    v_i = -0.5 * v_inf + np.sqrt((0.5 * v_inf) ** 2 + thrust / (2.0 * air["rho"] * A_DISK))
    vp = v_inf / P_PITCH
    rpm = 30.0 * (vp + np.sqrt(vp**2 + 4.0 * thrust / (CT0_PROP * air["rho"] * D_PROP**4)))
    return v_i, rpm


def v_bus_from_dod(dod):
    return 4.0 * (4.05 - 0.90 * np.clip(dod, 0.0, 0.90))


def motor_area(p):
    return np.pi * L_M * H_M_BODY + (1.0 - p["front_block_frac"]) * np.pi * (L_M / 2.0) ** 2


def build_aero(p, a_vent_m2=0.0):
    air = air_props(p["T_amb_C"], p["altitude_m"])
    v_c = p["cruise_v_ms"]
    cruise_dur = p["cruise_s"] * (v_c / (v_c - p["headwind_ms"]))
    phases = [("Hover", p["hover_s"], 0.0), ("Cruise", cruise_dur, v_c), ("Landing", p["landing_s"], 0.0)]
    out = {"air": air, "phases": phases}

    for name, dur, v_inf in phases:
        is_hov = (v_inf == 0.0)
        if is_hov:
            T_m = p["AUW_kg"] * G_ACC / 4.0
            v_i, rpm = slipstream(0.0, T_m, air)
            p_sh = P_SH_HOV_REF * (T_m / T_HOV_REF) ** 1.5 * np.sqrt(RHO_REF / air["rho"])
            l_d, drag_pen, v_w = np.nan, 0.0, max(0.0, p["headwind_ms"])
        else:
            W = p["AUW_kg"] * G_ACC
            c_l = 2.0 * W / (air["rho"] * v_inf**2 * S_WING)
            d_af = W / (4.0 * (c_l / (CD0_AIRFRAME + c_l**2 / (np.pi * OSWALD_E * AR_WING))))
            d_v = 0.0
            for _ in range(2):
                v_i, rpm = slipstream(v_inf, d_af + d_v, air)
                d_v = air["rho"] * a_vent_m2 * p["c_vent"] * (v_inf + F_NECK_WASH * v_i) * v_inf * (1.0 - p["cd_vent_recovery"])
            T_m = d_af + d_v
            v_i, rpm = slipstream(v_inf, T_m, air)
            p_sh = T_m * v_inf / (ETA_BLADE * v_inf / (v_inf + v_i))
            l_d, drag_pen, v_w = W / (4.0 * T_m), 100.0 * d_v / d_af, v_inf

        v_neck = max(v_w, v_inf + F_NECK_WASH * v_i)
        out[name] = {
            "duration": dur, "is_hover": is_hov, "v_inf": v_inf, "rpm": rpm,
            "p_shaft": p_sh, "l_over_d": l_d, "drag_pen_pct": drag_pen,
            "v_motor": max(v_w, v_inf + F_HUB_WASH * v_i), "v_neck": v_neck,
            "v_wing": max(v_w, v_inf + F_WING_WASH * v_i),
            "v_vent": p["c_vent"] * v_neck if a_vent_m2 > 0.0 else 0.0,
        }
    return out


def losses(rpm, p_sh, is_hov, T_m, T_e, T_b, v_bus, p):
    p_fe = P_NL0 * (rpm / RPM_NL0) ** 1.5
    v_b = rpm / KV_MOTOR
    i_ph = (p_sh + p_fe) / v_b
    r_m = p["r_m0"] * (1.0 + ALPHA_CU * (T_m - T_REF_C))
    r_e = p["r_e0"] * (1.0 + ALPHA_SI * (T_e - T_REF_C))
    q_m = i_ph**2 * r_m + p["f_iron_heat"] * p_fe
    q_e = i_ph**2 * r_e + (Q_SW_HOV if is_hov else Q_SW_CRUISE) * p["q_sw_scale"]
    i_bus = ((v_b + i_ph * r_m) / v_bus) * i_ph + q_e / v_bus
    r_c = R_CELL0 * np.exp(BETA_ARR * (1.0 / (T_b + 273.15) - 1.0 / (T_REF_C + 273.15)))
    return q_m, q_e, N_CELLS * (2.0 * i_bus) ** 2 * r_c, i_bus


def gauss_exceed_prob(mean, sigma, limit):
    if sigma <= 0.0:
        return 1.0 if mean > limit else 0.0
    z = (limit - mean) / sigma
    if abs(z) >= 8.0:
        return 0.0 if z > 0 else 1.0
    return float(integrate.quad(lambda u: np.exp(-0.5 * u**2) / np.sqrt(2.0 * np.pi), z, np.inf)[0])


# --- 4. Step 1: Quick 3-node model (motor, ESC, battery) ---
def symbolic_tools():
    Tm, Te, Tb = sp.symbols("T_m T_e T_b", real=True)
    p_fe, vb, iph, qsw, gm, ge, gb, tamb, vbus = sp.symbols("p_fe vb iph qsw gm ge gb tamb vbus", positive=True)
    rm0, re0, ffe = sp.symbols("rm0 re0 ffe", nonnegative=True)
    rm = rm0 * (1 + ALPHA_CU * (Tm - T_REF_C))
    re = re0 * (1 + ALPHA_SI * (Te - T_REF_C))
    qm, qe = iph**2 * rm + ffe * p_fe, iph**2 * re + qsw
    ibus = ((vb + iph * rm) / vbus) * iph + qe / vbus
    qb = N_CELLS * (2 * ibus) ** 2 * R_CELL0 * sp.exp(BETA_ARR * (1 / (Tb + 273.15) - 1 / (T_REF_C + 273.15)))
    rhs = sp.Matrix([
        (qm - gm * (Tm - tamb) - G_ME * (Tm - Te)) / C_M,
        (qe - ge * (Te - tamb) + G_ME * (Tm - Te) - G_EB * (Te - Tb)) / C_E,
        (qb - gb * (Tb - tamb) + G_EB * (Te - Tb)) / C_B,
    ])
    J_fn = sp.lambdify((Tm, Te, Tb, p_fe, vb, iph, qsw, gm, ge, gb, tamb, vbus, rm0, re0, ffe),
                       rhs.jacobian([Tm, Te, Tb]), "numpy")
    A_s, rho, cp, vv, gs, q, dt = sp.symbols("A rho cp vv gs q dt", positive=True)
    A_req_fn = sp.lambdify((q, gs, rho, cp, vv, dt), sp.solve(sp.Eq(q / (gs + rho * cp * A_s * vv), dt), A_s)[0], "numpy")
    return J_fn, A_req_fn


def ode_conductances(ap, p, air):
    rw = T_WALL / p["k_lwpla"]
    hm = h_conv(ap["v_motor"], L_M, air, p["h_scale"], 30.0, p["rad_emissivity"], p["T_amb_C"])
    he = h_conv(ap["v_neck"], L_NECK, air, p["h_scale"], 10.0, p["rad_emissivity"], p["T_amb_C"])
    hb = h_conv(ap["v_wing"], L_CHORD, air, p["h_scale"], 5.0, p["rad_emissivity"], p["T_amb_C"])
    return motor_area(p) * hm, 1.0 / (1.0 / (H_NAT * A_ESC_PCB) + (rw + 1.0 / he) / A_NECK_EXT), A_B / (rw + 1.0 / hb), he, hb


def ode_rhs(s, ap, p, air, v_bus_ov=None):
    Tm, Te, Tb = s[:3]
    tamb = p["T_amb_C"]
    v_bus = v_bus_from_dod(s[5] / E_PACK_J) if v_bus_ov is None else v_bus_ov
    qm, qe, qb, ibus = losses(ap["rpm"], ap["p_shaft"], ap["is_hover"], Tm, Te, Tb, v_bus, p)
    gm, ge, gb, he, hb = ode_conductances(ap, p, air)

    q_sol, rw = p["solar_absorptivity"] * p["solar_W_m2"], T_WALL / p["k_lwpla"]
    qs_m = q_sol * L_M * H_M_BODY
    qs_e = (q_sol / he) * (L_NECK * H_NECK / A_NECK_EXT) / (1.0 / (H_NAT * A_ESC_PCB) + (rw + 1.0 / he) / A_NECK_EXT)
    qs_b = (q_sol / hb) * (N_CELLS * D_CELL * H_CELL) / (rw + 1.0 / hb)

    q_me, q_eb = G_ME * (Tm - Te), G_EB * (Te - Tb)
    qd = np.array([gm * (Tm - tamb), ge * (Te - tamb), gb * (Tb - tamb)])
    return np.array([
        (qm + qs_m - qd[0] - q_me) / C_M,
        (qe + qs_e - qd[1] + q_me - q_eb) / C_E,
        (qb + qs_b - qd[2] + q_eb) / C_B,
        qm + qe + qb + qs_m + qs_e + qs_b, qd.sum(), 4.0 * v_bus * ibus,
    ])


def run_step1(aero, p):
    air = aero["air"]
    t0 = p["T_amb_C"] if p["T0_C"] is None else p["T0_C"]
    plan = [(n, max(1, int(round(aero[n]["duration"] / DT_ODE)))) for n, _, _ in aero["phases"]]
    t, y = np.zeros(sum(n for _, n in plan) + 1), np.zeros((sum(n for _, n in plan) + 1, 6))
    y[0, :3], idx = t0, 0
    for name, n_st in plan:
        ap = aero[name]
        dt = ap["duration"] / n_st
        for _ in range(n_st):
            k1 = ode_rhs(y[idx], ap, p, air)
            k2 = ode_rhs(y[idx] + 0.5 * dt * k1, ap, p, air)
            k3 = ode_rhs(y[idx] + 0.5 * dt * k2, ap, p, air)
            k4 = ode_rhs(y[idx] + dt * k3, ap, p, air)
            y[idx + 1] = y[idx] + (dt / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)
            t[idx + 1] = t[idx] + dt
            idx += 1
    return t, y


# --- 5. Step 2: 2D cross-section heat grid ---
def build_geometry(p, air):
    mat = np.full((NY, NX), LWPLA, dtype=int)
    mat[:2, :4] = mat[14:, :4] = EXT
    mat[2:14, :4], mat[1:15, 4:8], mat[1:15, 8:19] = MOTOR, CFPLA, AIR
    mat[7:9, 10:17], mat[2:7, 28:31], mat[8:15, 22:50] = ESC, SPAR, BATT

    k_tab = BASE_K.copy()
    k_tab[LWPLA], k_tab[AIR] = p["k_lwpla"], p["k_cav_eff"]
    rcp_tab = BASE_RCP.copy()
    rcp_tab[AIR] = air["rho"] * air["cp"]

    c_cell = rcp_tab[mat] * DX * DY
    for mid, C_tot in ((MOTOR, C_M), (ESC, C_E), (BATT, C_B)):
        m = (mat == mid)
        c_cell[m] = C_tot / (m.sum() * L_Z)
    return mat, k_tab[mat], c_cell


def harm_k(k1, k2, active):
    return np.where(active, 2.0 * k1 * k2 / np.maximum(k1 + k2, 1e-30), 0.0)


def build_conductances(mat, k, ap, a_vent_m2, p, air):
    solid, ext = (mat != EXT), (mat == EXT)
    ks = np.where(solid, k, 1.0)
    eps, tamb, hs = p["rad_emissivity"], p["T_amb_C"], p["h_scale"]

    hm = h_conv(ap["v_motor"], L_M, air, hs, 30.0, eps, tamb)
    hx = np.full(NX, h_conv(ap["v_wing"], L_CHORD, air, hs, 5.0, eps, tamb))
    hx[:4], hx[4:19] = hm, h_conv(ap["v_neck"], L_NECK, air, hs, 10.0, eps, tamb)

    Gx = harm_k(k[:, :-1], k[:, 1:], solid[:, :-1] & solid[:, 1:]) * (DY / DX)
    Gx += np.where(ext[:, :-1] & solid[:, 1:], DY / (0.5 * DX / ks[:, 1:] + 1.0 / hx[None, 1:]), 0.0)
    Gx += np.where(solid[:, :-1] & ext[:, 1:], DY / (0.5 * DX / ks[:, :-1] + 1.0 / hx[None, :-1]), 0.0)

    Gy = harm_k(k[:-1, :], k[1:, :], solid[:-1, :] & solid[1:, :]) * (DX / DY)
    Gy += np.where(ext[:-1, :] & solid[1:, :], DX / (0.5 * DY / ks[1:, :] + 1.0 / hx[None, :]), 0.0)
    Gy += np.where(solid[:-1, :] & ext[1:, :], DX / (0.5 * DY / ks[:-1, :] + 1.0 / hx[None, :]), 0.0)

    Gl = np.where(solid[:, 0], DY / (0.5 * DX / ks[:, 0] + 1.0 / hm), 0.0)
    Gl = np.where(mat[:, 0] == MOTOR, Gl * (1.0 - p["front_block_frac"]), Gl)
    Gt = np.where(solid[0, :], DX / (0.5 * DY / ks[0, :] + 1.0 / hx), 0.0)
    Gb = np.where(solid[-1, :], DX / (0.5 * DY / ks[-1, :] + 1.0 / hx), 0.0)

    Gv = np.zeros_like(k)
    if a_vent_m2 > 0.0 and ap["v_vent"] > 0.0:
        m_air = (mat == AIR)
        Gv[m_air] = (air["rho"] * a_vent_m2 * ap["v_vent"] * air["cp"]) / (m_air.sum() * L_Z)

    sum_G = Gv.copy()
    sum_G[:, :-1] += Gx; sum_G[:, 1:] += Gx
    sum_G[:-1, :] += Gy; sum_G[1:, :] += Gy
    sum_G[:, 0] += Gl; sum_G[0, :] += Gt; sum_G[-1, :] += Gb
    return Gx, Gy, Gl, Gt, Gb, Gv, sum_G


def run_step2(p, a_vent_cm2=0.0, store_history=True):
    a_m2 = a_vent_cm2 * 1e-4
    aero = build_aero(p, a_m2)
    air = aero["air"]
    mat, k, c_cell = build_geometry(p, air)
    solid, ext = (mat != EXT), (mat == EXT)
    tamb = p["T_amb_C"]
    t0 = tamb if p["T0_C"] is None else p["T0_C"]

    m_sl, c_sl, e_sl, b_sl = (slice(2, 14), slice(0, 4)), (slice(1, 15), slice(4, 8)), (slice(7, 9), slice(10, 17)), (slice(8, 15), slice(22, 50))
    nm, ne, nb = 48, 14, 196
    inv_c = np.where(solid, 1.0 / np.maximum(c_cell, 1e-30), 0.0)
    extL, extR = ext[:, :-1] & solid[:, 1:], solid[:, :-1] & ext[:, 1:]
    extT, extB = ext[:-1, :] & solid[1:, :], solid[:-1, :] & ext[1:, :]
    top_exp = solid & np.vstack([np.ones((1, NX), dtype=bool), ext[:-1, :]])
    q_sol_l = p["solar_absorptivity"] * p["solar_W_m2"] * DX

    T = np.full((NY, NX), t0)
    T[ext] = tamb
    pk = np.full(4, t0)
    e_gen = e_sol = e_diss = e_vent = e_elec = t_now = 0.0
    t_log, hist, snaps, cfl_log = [0.0], [[t0] * 4], {}, []

    for name, _, _ in aero["phases"]:
        ap, dur = aero[name], aero[name]["duration"]
        Gx, Gy, Gl, Gt, Gb, Gv, sum_G = build_conductances(mat, k, ap, a_m2, p, air)
        has_v = a_m2 > 0.0 and ap["v_vent"] > 0.0

        # Pick a stable time step automatically
        i_ph0 = (ap["p_shaft"] + P_NL0 * (ap["rpm"] / RPM_NL0) ** 1.5) / (ap["rpm"] / KV_MOTOR)
        dq = np.zeros_like(k)
        dq[m_sl] = i_ph0**2 * p["r_m0"] * ALPHA_CU / (nm * L_Z)
        dq[e_sl] = i_ph0**2 * p["r_e0"] * ALPHA_SI / (ne * L_Z)
        dt_grid = np.where(solid, c_cell / np.maximum(sum_G + dq, 1e-30), np.inf)
        dt_max = float(dt_grid.min())
        lr, lc = np.unravel_index(np.argmin(dt_grid), dt_grid.shape)
        n_st = max(1, int(np.ceil(dur / (SAFETY_CFL * dt_max))))
        dt = dur / n_st
        cfl_log.append((name, dt_max, MAT_NAMES[mat[lr, lc]], lr, lc))

        every = max(1, n_st // (24 if dur < 300 else 60))
        for s in range(1, n_st + 1):
            v_bus = v_bus_from_dod(e_elec / E_PACK_J)
            qm, qe, qb, ibus = losses(
                ap["rpm"], ap["p_shaft"], ap["is_hover"],
                float(T[m_sl].mean()), float(T[e_sl].mean()), float(T[b_sl].mean()), v_bus, p,
            )
            Fx, Fy = Gx * (T[:, :-1] - T[:, 1:]), Gy * (T[:-1, :] - T[1:, :])
            Fl, Ft, Fb = Gl * (T[:, 0] - tamb), Gt * (T[0, :] - tamb), Gb * (T[-1, :] - tamb)

            qn = np.zeros_like(T)
            qn[:, :-1] -= Fx; qn[:, 1:] += Fx
            qn[:-1, :] -= Fy; qn[1:, :] += Fy
            qn[:, 0] -= Fl; qn[0, :] -= Ft; qn[-1, :] -= Fb
            p_diss = float(Fl.sum() + Ft.sum() + Fb.sum() - Fx[extL].sum() + Fx[extR].sum() - Fy[extT].sum() + Fy[extB].sum())

            if has_v:
                qv = Gv * (T - tamb)
                qn -= qv
                e_vent += float(qv.sum()) * L_Z * dt
            if q_sol_l > 0.0:
                qn[top_exp] += q_sol_l
                e_sol += q_sol_l * int(top_exp.sum()) * L_Z * dt

            qn[m_sl] += qm / (nm * L_Z); qn[e_sl] += qe / (ne * L_Z); qn[b_sl] += qb / (nb * L_Z)
            T += qn * inv_c * dt
            e_gen += (qm + qe + qb) * dt
            e_diss += p_diss * L_Z * dt
            e_elec += 4.0 * v_bus * ibus * dt
            t_now += dt

            cur = np.array([T[m_sl].max(), T[c_sl].max(), T[e_sl].max(), T[b_sl].max()])
            pk = np.maximum(pk, cur)
            if store_history and (s % every == 0 or s == n_st):
                t_log.append(t_now); hist.append(cur.tolist())
        if store_history:
            snaps[name] = T.copy()

    e_st = float(((T[solid] - t0) * c_cell[solid]).sum() * L_Z)
    e_in = e_gen + e_sol
    return {
        "mat": mat, "t": np.array(t_log), "hist": np.array(hist), "snaps": snaps,
        "peaks": dict(zip(("E1", "CFPLA", "ESC", "E6"), pk)),
        "eb": (e_in, abs(e_in - (e_st + e_diss + e_vent)) / max(e_in, 1e-30)),
        "cfl": cfl_log, "drag_pen_pct": aero["Cruise"]["drag_pen_pct"], "aero": aero,
    }


# --- 6. Error check & vent size sweep ---
def adverse_params(p, n_sig=1.0):
    return {**p, **{k: float(np.clip(p[k] + d * n_sig * s, lo, hi))
                    for k, (s, d, lo, hi, _) in UNCERT_SPECS.items()}}


def propagate_uncertainty(p, a_cm2, nom_pk):
    comps, pnames = ("E1", "CFPLA", "ESC", "E6"), list(UNCERT_SPECS.keys())
    sig_x = np.array([UNCERT_SPECS[k][0] for k in pnames])
    A = np.zeros((4, len(pnames)))

    for j, k in enumerate(pnames):
        s, d, lo, hi, _ = UNCERT_SPECS[k]
        val = float(np.clip(p[k] + d * s, lo, hi))
        if val != p[k]:
            pk_p = run_step2({**p, k: val}, a_cm2, store_history=False)["peaks"]
            A[:, j] = [(pk_p[c] - nom_pk[c]) / (val - p[k]) for c in comps]

    V_y = A @ np.diag(sig_x**2) @ A.T
    std_y = np.sqrt(np.maximum(np.diag(V_y), 1e-30))
    corr_y = V_y / np.outer(std_y, std_y)
    stats = {c: (nom_pk[c], float(std_y[i])) for i, c in enumerate(comps)}
    esc_var = (A[2] * sig_x) ** 2
    shares = sorted(zip(pnames, 100.0 * esc_var / max(esc_var.sum(), 1e-30)), key=lambda x: -x[1])
    return stats, shares, corr_y


def sweep_vent(p):
    sizes = list(p["vent_sizes_cm2"])
    adv_p = adverse_params(p, 1.0)
    esc_tgt, batt_tgt = p["T_lim_pla_C"] - p["design_margin_C"], p["T_lim_batt_C"] - p["design_margin_C"]

    nom, adv, rows = {}, {}, []
    for a in sizes:
        print(f"  Testing vent = {a:4.2f} cm^2 (normal + bad case)...", flush=True)
        nom[a] = run_step2(p, a, store_history=True)
        adv[a] = run_step2(adv_p, a, store_history=False)
        cut, drag = 100.0 * a / p["neck_wall_area_cm2"], nom[a]["drag_pen_pct"]
        ok_th = adv[a]["peaks"]["ESC"] <= esc_tgt and adv[a]["peaks"]["E6"] <= batt_tgt
        ok_pen = drag <= p["max_drag_penalty_pct"] and cut <= p["max_wall_cut_pct"]
        rows.append({"a_cm2": a, "cut": cut, "drag": drag, "ok_pen": ok_pen, "feasible": ok_th and ok_pen})

    feas = [i for i, r in enumerate(rows) if r["feasible"]]
    pool = [i for i, r in enumerate(rows) if r["ok_pen"]] or list(range(len(rows)))
    idx = feas[0] if feas else min(pool, key=lambda i: adv[rows[i]["a_cm2"]]["peaks"]["ESC"])
    mode = "PASS" if feas else "FALLBACK"

    n_sig = p["n_sigma"]
    while True:
        a_opt = rows[idx]["a_cm2"]
        print(f"  Checking how uncertain the temps are at vent = {a_opt:.2f} cm^2...", flush=True)
        stats, shares, corr = propagate_uncertainty(p, a_opt, nom[a_opt]["peaks"])
        if (stats["ESC"][0] + n_sig * stats["ESC"][1] <= esc_tgt and
                stats["E6"][0] + n_sig * stats["E6"][1] <= batt_tgt) or not feas:
            break
        larger = [i for i in feas if i > idx]
        if not larger:
            break
        idx = larger[0]

    print(f"\n  Vent   | Cut%  | Drag% | ESC_nom | ESC_1sA | E6_nom | E1_nom | Status")
    for r in rows:
        a = r["a_cm2"]
        pn, pa = nom[a]["peaks"], adv[a]["peaks"]
        st = "BEST" if a == a_opt else ("OK" if r["feasible"] else ("CUT/DRG" if not r["ok_pen"] else "HOT"))
        print(f"  {a:5.2f}  | {r['cut']:4.1f}% | {r['drag']:4.1f}% | {pn['ESC']:6.1f}  | {pa['ESC']:6.1f}  | {pn['E6']:5.1f}  | {pn['E1']:5.1f}  | {st}")

    print(f"\n--- Results at best vent = {a_opt:.2f} cm^2 ({mode}) ---")
    for k, lbl, lim in (("E1", "Motor E1 (N52)", p["T_lim_n52_C"]), ("CFPLA", "CF-PLA Mount", p["T_lim_pla_C"]),
                        ("ESC", "ESC E3 (PLA)", p["T_lim_pla_C"]), ("E6", "Battery E6", p["T_lim_batt_C"])):
        mu, sd = stats[k]
        up, t_adv, tgt = mu + n_sig * sd, adv[a_opt]["peaks"][k], lim - p["design_margin_C"]
        pf = gauss_exceed_prob(mu, sd, tgt) * 100.0
        flag = "PASS" if (up <= tgt and t_adv <= tgt) else ("TIGHT" if up <= lim else "FAIL")
        print(f"  {lbl:15s}: {mu:5.1f} +/- {sd:4.1f} C | +{n_sig:.1f}s={up:5.1f} C | "
              f"1sAdv={t_adv:5.1f} C | P(T>tgt)={pf:5.2f}% | tgt={tgt:4.1f} C [{flag}]")
    print("  Biggest reasons ESC temp varies:", ", ".join(f"{n} {pct:.1f}%" for n, pct in shares[:4]))
    print("  How temps move together (E1, CFPLA, ESC, E6):\n", np.array2string(corr, precision=2, suppress_small=True))
    return nom[0.0], nom[a_opt], nom, adv, rows, a_opt, stats, shares


# --- 7. Make the summary dashboard & run everything ---
def plot_dashboard(p, t_ode, y_ode, r_pass, r_opt, nom, adv, rows, a_opt, stats, shares):
    ph = r_opt["aero"]["phases"]
    t_h1, t_tot = ph[0][1] / 60.0, sum(d for _, d, _ in ph) / 60.0
    t_l0, tamb, n_sig, mrg = t_tot - ph[-1][1] / 60.0, p["T_amb_C"], p["n_sigma"], p["design_margin_C"]

    fig = plt.figure(figsize=(14, 11.2))
    outer = fig.add_gridspec(3, 1, height_ratios=[0.95, 1.0, 1.08], hspace=0.46)
    g1 = outer[0].subgridspec(1, 3, width_ratios=[1, 1, 0.032], wspace=0.06)
    g2 = outer[1].subgridspec(1, 2, width_ratios=[1.15, 0.85], wspace=0.20)
    g3 = outer[2].subgridspec(1, 2, width_ratios=[1.05, 0.95], wspace=0.34)
    ax_p, ax_v, cax = fig.add_subplot(g1[0]), fig.add_subplot(g1[1]), fig.add_subplot(g1[2])
    ax_t2, ax_ode = fig.add_subplot(g2[0]), fig.add_subplot(g2[1])
    ax_sw, ax_bar = fig.add_subplot(g3[0]), fig.add_subplot(g3[1])

    # Row 1: Heatmaps at the end of the flight
    mat = r_opt["mat"]
    cmap = plt.get_cmap("inferno").copy(); cmap.set_bad("lightgray")
    vmax = max(r_pass["snaps"]["Landing"][mat != EXT].max(), r_opt["snaps"]["Landing"][mat != EXT].max())
    boxes = [
        ((0, 2, 4, 12), "E1", "black"),
        ((4, 1, 4, 14), "CF-PLA", "white"),
        ((10, 7, 7, 2), "ESC", "white"),
        ((28, 2, 3, 5), "K1", "white"),
        ((22, 8, 28, 7), "E6", "white"),
    ]
    for ax, snap, title in (
        (ax_p, r_pass["snaps"]["Landing"], f"No vent / sealed (t={t_tot:.1f} min)"),
        (ax_v, r_opt["snaps"]["Landing"], f"With {a_opt:.2f} cm² vent (t={t_tot:.1f} min)"),
    ):
        im = ax.imshow(
            np.where(mat == EXT, np.nan, snap), origin="upper",
            extent=[0, NX * DX * 1e3, NY * DY * 1e3, 0],
            vmin=tamb, vmax=vmax, cmap=cmap, aspect="auto",
        )
        for (c, r, w, h), lbl, txt_col in boxes:
            ax.add_patch(Rectangle((c * DX * 1e3, r * DY * 1e3), w * DX * 1e3, h * DY * 1e3,
                                   fill=False, ec="cyan", lw=1.0))
            ax.text((c + 0.5 * w) * DX * 1e3, (r + 0.5 * h) * DY * 1e3, lbl,
                    color=txt_col, fontsize=6.6, ha="center", va="center", weight="bold")
        ax.text(0.0, 1.02, "Prop / Airflow →", transform=ax.transAxes,
                fontsize=7.0, color="tab:blue", weight="bold", ha="left", va="bottom")
        ax.set_title(title, pad=16, fontsize=10.5)
        ax.set_xlabel("Front → Rear [mm]")
    ax_p.set_ylabel("Height [mm]"); ax_v.tick_params(labelleft=False)
    fig.colorbar(im, cax=cax, label="°C")

    # Row 2: Temps over time
    for i, (lbl, col) in enumerate(zip(("E1", "CF-PLA", "ESC", "E6"), ("tab:orange", "tab:red", "tab:blue", "tab:green"))):
        ax_t2.plot(r_pass["t"] / 60, r_pass["hist"][:, i], color=col, lw=1.8, label=f"{lbl} sealed")
        ax_t2.plot(r_opt["t"] / 60, r_opt["hist"][:, i], color=col, lw=1.3, ls="--", label=f"{lbl} vent")
    for col_i, (lbl, col) in enumerate((("Motor E1", "tab:orange"), ("ESC E3", "tab:blue"), ("Battery E6", "tab:green"))):
        ax_ode.plot(t_ode / 60, y_ode[:, col_i], color=col, lw=1.9, label=lbl)
    for ax in (ax_t2, ax_ode):
        ax.axhline(p["T_lim_n52_C"], color="k", ls="--", lw=0.9, label=f"N52 ({p['T_lim_n52_C']:.0f}°C)")
        ax.axhline(p["T_lim_pla_C"], color="tab:red", ls=":", lw=1.0, label=f"PLA ({p['T_lim_pla_C']:.0f}°C)")
        ax.axvspan(0, t_h1, color="gold", alpha=0.08); ax.axvspan(t_l0, t_tot, color="gold", alpha=0.08)
        ax.grid(True, alpha=0.3)

    y2_max = max(r_pass["hist"].max(), r_opt["hist"].max(), p["T_lim_n52_C"])
    ax_t2.set_ylim(tamb - 4, y2_max + 24)
    ax_t2.set(xlabel="Time [min]", ylabel="Peak T [°C]", title=f"2D grid peaks: sealed vs {a_opt:.2f} cm² vent")
    ax_t2.legend(ncol=4, fontsize=6.2, loc="upper center")

    y1_max = max(y_ode[:, :3].max(), p["T_lim_n52_C"])
    ax_ode.set_ylim(tamb - 4, y1_max + 24)
    ax_ode.set(xlabel="Time [min]", ylabel="T [°C]", title="Quick 3-node model (sealed)")
    ax_ode.legend(ncol=2, fontsize=6.5, loc="upper left")

    # Row 3 Left: Vent size vs drag
    xs = [r["a_cm2"] for r in rows]
    e_nom, e_adv = [nom[a]["peaks"]["ESC"] for a in xs], [adv[a]["peaks"]["ESC"] for a in xs]
    drag_p = [r["drag"] for r in rows]
    l1 = ax_sw.plot(xs, e_nom, "o-", color="tab:blue", lw=1.8, ms=4.5, label="ESC normal")
    l2 = ax_sw.plot(xs, e_adv, "s--", color="tab:red", lw=1.5, ms=4.0, label="ESC 1σ worse")
    ax_sw.fill_between(xs, e_nom, e_adv, color="tab:red", alpha=0.12)
    l3 = ax_sw.axhline(p["T_lim_pla_C"], color="k", ls=":", lw=1.1, label=f"PLA ({p['T_lim_pla_C']:.0f}°C)")
    l4 = ax_sw.axhline(p["T_lim_pla_C"] - mrg, color="tab:green", ls="-.", lw=1.0, label=f"Target (-{mrg:.0f}°C)")
    ax_sw.axvline(a_opt, color="tab:green", lw=1.4, alpha=0.6)
    l_star = ax_sw.errorbar(
        [a_opt], [stats["ESC"][0]], yerr=[[0], [n_sig * stats["ESC"][1]]],
        fmt="*", color="darkgreen", ms=9.5, capsize=4, lw=1.6, zorder=6,
        label=f"+{n_sig:.1f}σ upper",
    )
    ax_sw.set_xlim(min(xs) - 0.12, max(xs) + 0.18)
    ax_sw.set_ylim(min(e_nom) - 6, max(max(e_adv), p["T_lim_pla_C"]) + 20)
    ax_sw.set(xlabel="Vent size [cm²]", ylabel="Peak ESC [°C]", title="Vent size vs extra drag")
    ax_sw.grid(True, alpha=0.3)

    ax_sw2 = ax_sw.twinx()
    l5 = ax_sw2.plot(xs, drag_p, "^:", color="tab:brown", lw=1.3, ms=4.0, label="Extra drag [%]")
    ax_sw2.set_ylabel("Extra cruise drag [%]", color="tab:brown")
    ax_sw2.tick_params(axis="y", labelcolor="tab:brown")
    ax_sw2.set_ylim(0, max(max(drag_p), p["max_drag_penalty_pct"]) * 1.35)

    handles = l1 + l2 + [l3, l4, l_star] + l5
    ax_sw.legend(handles, [h.get_label() for h in handles], ncol=2, fontsize=6.1, loc="upper center")

    # Row 3 Right: Final temp bars
    comps = ("E1", "CFPLA", "ESC", "E6")
    lims = [p["T_lim_n52_C"], p["T_lim_pla_C"], p["T_lim_pla_C"], p["T_lim_batt_C"]]
    x, w = np.arange(4), 0.26
    vals_all = [
        (x - w, [stats[c][0] for c in comps], "tab:blue", "Normal"),
        (x,     [stats[c][0] + n_sig * stats[c][1] for c in comps], "tab:orange", f"+{n_sig:.1f}σ upper"),
        (x + w, [adv[a_opt]["peaks"][c] for c in comps], "tab:red", "1σ worse"),
    ]
    for pos, vals, col, lbl in vals_all:
        ax_bar.bar(pos, vals, width=w * 0.94, color=col, alpha=0.88, label=lbl, zorder=3)
        for xi, v in zip(pos, vals):
            ax_bar.text(xi, v + 1.5, f"{v:.1f}", ha="center", va="bottom", fontsize=5.6)

    for i, lim in enumerate(lims):
        ax_bar.hlines(lim, i - 0.4, i + 0.4, colors="k", linestyles="--", lw=1.3, zorder=4,
                      label="Hard limit" if i == 0 else None)
        ax_bar.hlines(lim - mrg, i - 0.4, i + 0.4, colors="tab:green", linestyles=":", lw=1.2, zorder=4,
                      label=f"Target (-{mrg:.0f}°C)" if i == 0 else None)

    ax_bar.set_xticks(x)
    ax_bar.set_xticklabels([f"{c}\n({l:.0f}°C)" for c, l in zip(("E1", "CF-PLA", "ESC", "E6"), lims)])
    ax_bar.set_ylim(0, max(max(v for _, vs, _, _ in vals_all for v in vs), max(lims)) + 26)
    ax_bar.set(ylabel="Peak T [°C]",
               title=f"Peak temps at {a_opt:.2f} cm² vent\nMain ESC drivers: " + ", ".join(f"{n} {pct:.0f}%" for n, pct in shares[:3]))
    ax_bar.grid(True, axis="y", alpha=0.3, zorder=0)
    ax_bar.legend(ncol=3, fontsize=6.0, loc="upper right")

    fig.suptitle(f"ATA-001 N1 — Air={tamb:.0f}°C, Alt={p['altitude_m']:.0f} m, Best vent={a_opt:.2f} cm²",
                 y=0.97, fontsize=12.5, weight="bold")
    fig.subplots_adjust(left=0.055, right=0.935, top=0.905, bottom=0.075)
    fig.savefig("uav_thermal_dashboard.png", dpi=150)


if __name__ == "__main__":
    validate_config(CONFIG)
    params = base_params(CONFIG)
    J_fn, A_req_fn = symbolic_tools()
    aero = build_aero(params, 0.0)
    print(f"Prop CT0 = {CT0_PROP:.4f} +/- {CT0_ERR:.4f} | Hover RPM={aero['Hover']['rpm']:.0f}, Cruise L/D={aero['Cruise']['l_over_d']:.2f}")

    # Step 1: quick 3-node model + steady-state check
    t_ode, y_ode = run_step1(aero, params)
    for lbl in ("Hover", "Cruise"):
        T_ss = fsolve(lambda T3: ode_rhs([*T3, 0, 0, 0], aero[lbl], params, aero["air"], V_BUS_NOM)[:3], [params["T_amb_C"] + 25] * 3)
        print(f"3-node steady state [{lbl:6s}]: E1={T_ss[0]:.1f}, ESC={T_ss[1]:.1f}, E6={T_ss[2]:.1f} C")

    # Step 2: 2D grid vent sweep + uncertainty check
    print("\n--- Step 2: Testing vent sizes on the 2D grid ---")
    r_pass, r_opt, nom, adv, rows, a_opt, stats, shares = sweep_vent(params)
    plot_dashboard(params, t_ode, y_ode, r_pass, r_opt, nom, adv, rows, a_opt, stats, shares)
    print("\nSaved uav_thermal_dashboard.png")
    plt.show()