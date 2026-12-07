import numpy as np
from scipy.integrate import quad
from scipy.optimize import minimize
from scipy.spatial import ConvexHull, QhullError
from bubble_metrology_core import (
    build_volume_legacy_b1,
    elliptical_section_3view,
    decide_volume_reporting,
    minimax_interval_summary,
)


# ==============================================================================
# 1. OSTRE GRANICE KLASY WYPUKŁEJ C1 (M3B / M4)
# ==============================================================================
def convex_section_bounds_2view(a: float, b: float, R: float = 1.0):
    """
    Dokładne granice pola [L_conv, U_conv] dla dowolnego przekroju wypukłego
    wpisanego w okrąg o promieniu R przy ortogonalnych półszerokościach a, b.
    """
    if a <= 0.0 or b <= 0.0:
        return 0.0, 0.0
    if a > R or b > R:
        return np.nan, np.nan

    p = np.sqrt(max(0.0, R**2 - a**2))
    q = np.sqrt(max(0.0, R**2 - b**2))
    L_conv = 2.0 * max(0.0, a * b - p * q)

    U_conv, _ = quad(lambda x: min(b, np.sqrt(max(0.0, R**2 - x**2))), 0.0, a, limit=200)
    U_conv *= 4.0
    return float(L_conv), float(U_conv)


def convex_lower_bound_3view_45deg(a: float, b: float, h45: float, R: float = 1.0) -> float:
    """
    Ostra dolna granica pola klasy wypukłej C1 dla 3 widoków (0°, 90°, 45°)
    wyznaczana przez minimalizację pola otoczki wypukłej punktów kontaktowych w rurze R.
    """
    if a > R + 1e-12 or b > R + 1e-12 or h45 > R + 1e-12:
        return np.nan

    p = np.sqrt(max(0.0, R**2 - a**2))
    q = np.sqrt(max(0.0, R**2 - b**2))
    d = np.sqrt(2.0) * h45
    disc = max(0.0, 2.0 * R**2 - d**2)
    t_disk = np.sqrt(disc) / 2.0

    t_lo = max(-t_disk, d / 2.0 - a, d / 2.0 - b)
    t_hi = min(t_disk, a - d / 2.0, b - d / 2.0)
    if t_lo > t_hi + 1e-12:
        return np.nan
    t_lo, t_hi = min(t_lo, t_hi), max(t_lo, t_hi)

    yE_lo, yE_hi = -p, min(p, d - a)
    xN_lo, xN_hi = -q, min(q, d - b)
    yW_lo, yW_hi = max(-p, a - d), p
    xS_lo, xS_hi = max(-q, b - d), q
    if yE_lo > yE_hi + 1e-12 or xN_lo > xN_hi + 1e-12 or yW_lo > yW_hi + 1e-12 or xS_lo > xS_hi + 1e-12:
        return np.nan

    def obj(u):
        yE = yE_lo + max(0.0, yE_hi - yE_lo) * u[0]
        xN = xN_lo + max(0.0, xN_hi - xN_lo) * u[1]
        yW = yW_lo + max(0.0, yW_hi - yW_lo) * u[2]
        xS = xS_lo + max(0.0, xS_hi - xS_lo) * u[3]
        tp = t_lo + (t_hi - t_lo) * u[4]
        tm = t_lo + (t_hi - t_lo) * u[5]

        pts = np.array([
            [a, yE],
            [d / 2.0 + tp, d / 2.0 - tp],
            [xN, b],
            [-a, yW],
            [-d / 2.0 - tm, -d / 2.0 + tm],
            [xS, -b],
        ])
        try:
            return float(ConvexHull(pts).volume)
        except QhullError:
            return 0.0

    best = np.inf
    rng = np.random.default_rng(42)
    corners = np.array(np.meshgrid(*([[0.0, 1.0]] * 6))).T.reshape(-1, 6)
    starts = np.vstack([corners, rng.uniform(0.0, 1.0, size=(32, 6))])
    for x0 in starts:
        res = minimize(obj, x0, method="L-BFGS-B", bounds=[(0.0, 1.0)] * 6)
        if res.fun < best:
            best = float(res.fun)
    return best


# ==============================================================================
# 2. RASTEROWY BENCHMARK B1-LEGACY (64 px) DLA TRZECH ELIPSOID Z M1/M2
# ==============================================================================
def run_legacy_64px_comparison():
    H = 64
    D_mm = 2.0
    L_mm = 6.0
    W = int(round((L_mm / D_mm) * H))
    a = b = 0.60

    z_coords = (np.arange(W) + 0.5) * (L_mm / W) - (L_mm / 2.0)
    y_coords = ((np.arange(H) - (H - 1) / 2.0) * (D_mm / H))

    print("=== 1. PORÓWNANIE B1-LEGACY (64 px) Z MODELEM IDEALNYM (M1/M2) ===")
    for rho in [0.00, 0.35, 0.60]:
        v_true = (2.0 / 3.0) * np.pi * L_mm * a * b * np.sqrt(1.0 - rho**2)
        mask_top = np.zeros((H, W), dtype=np.uint8)
        mask_side = np.zeros((H, W), dtype=np.uint8)

        for j, z in enumerate(z_coords):
            scale = np.sqrt(max(0.0, 1.0 - (2.0 * z / L_mm) ** 2))
            half_w = a * scale
            col_mask = (np.abs(y_coords) <= half_w).astype(np.uint8)
            mask_top[:, j] = col_mask
            mask_side[:, j] = col_mask

        vol, _, vox_mm = build_volume_legacy_b1(mask_top, mask_side, diameter_mm=D_mm)
        v_legacy = float(np.sum(vol)) * (vox_mm**3)
        err_legacy = 100.0 * (v_legacy - v_true) / v_true
        print(f"rho={rho:.2f} | V_true={v_true:.6f} | V_legacy(64px)={v_legacy:.6f} | Błąd B1-Legacy={err_legacy:+.1f}%")


# ==============================================================================
# 3. WERYFIKACJA GRANIC WYPUKŁYCH C1 I KONTRPRZYKŁADÓW NIEELIPTYCZNYCH (M2.6/M3B)
# ==============================================================================
def run_convex_and_counterexamples():
    print("\n=== 2. WERYFIKACJA GRANIC WYPUKŁYCH C1 (PRZEKRÓJ JEDNOSTKOWY, R=1) ===")
    L2_c, U2_c = convex_section_bounds_2view(0.80, 0.80, R=1.0)
    L3_c = convex_lower_bound_3view_45deg(0.80, 0.80, 0.80, R=1.0)
    print(f"Okrąg r=0.80R | C1 2-widoki: [{L2_c:.4f}, {U2_c:.4f}] | C1 3-widoki(45°) L3={L3_c:.4f}")

    L2_d, U2_d = convex_section_bounds_2view(1.00, 1.00, R=1.0)
    L3_d = convex_lower_bound_3view_45deg(1.00, 1.00, 1.00, R=1.0)
    print(f"Pełny dysk R=1 | C1 2-widoki: [{L2_d:.4f}, {U2_d:.4f}] | C1 3-widoki(45°) L3={L3_d:.4f} (teoria 1+sqrt(2)={1+np.sqrt(2):.4f})")

    print("\n=== 3. KONTRPRZYKŁADY NIEELIPTYCZNE I FALSIFICATION CHECKS (M2.6/M3B) ===")
    a_sq = b_sq = 0.60
    h45_sq = 0.60 * np.sqrt(2.0)
    area_sq_true = (2.0 * a_sq) ** 2
    area_ell_2v = np.pi * a_sq * b_sq
    ok_ell_3v, a_min3, a_max3 = elliptical_section_3view(a_sq, b_sq, h45_sq, theta_deg=45.0, R=1.0, eps_support=0.0)
    print(
        f"Kwadrat (bok 1.2R) | A_true={area_sq_true:.4f} | A_ellipse_2v={area_ell_2v:.4f} | "
        f"Test eliptyczności 3v(45°): {'PRZYJĘTY' if ok_ell_3v else 'ODRZUCONY (det Q <= 0)'}"
    )

    theta_rot = np.deg2rad(25.0)
    rx, ry, p_exp = 0.80, 0.50, 4.0
    q_dual = p_exp / (p_exp - 1.0)

    def support_superellipse(phi):
        ang = phi - theta_rot
        ux, uy = abs(rx * np.cos(ang)), abs(ry * np.sin(ang))
        return (ux**q_dual + uy**q_dual) ** (1.0 / q_dual)

    h0 = support_superellipse(0.0)
    h90 = support_superellipse(np.pi / 2.0)
    h45 = support_superellipse(np.pi / 4.0)
    h135 = support_superellipse(3.0 * np.pi / 4.0)

    ok_3v, e_min3, e_max3 = elliptical_section_3view(h0, h90, h45, theta_deg=45.0, R=1.0, eps_support=0.004)
    v_hat_se, err_se = minimax_interval_summary(e_min3, e_max3)
    res_se = decide_volume_reporting(0.0, np.pi * h0 * h90, tolerance=0.10, third_view_available=True,
                                     consistent_3v=ok_3v, L3=e_min3, U3=e_max3)
    invariant_gap = abs((h0**2 + h90**2) - (h45**2 + h135**2))
    print(
        f"Superelipsa (p=4, 25°) | Decyzja 3v(45°): {res_se.decision} (V_hat={v_hat_se:.4f}, err={err_se:.1%}) | "
        f"Niezgodność 4-widokowa |h0^2+h90^2 - (h45^2+h135^2)| = {invariant_gap:.4f} (dla elipsy = 0)"
    )


if __name__ == "__main__":
    run_legacy_64px_comparison()
    run_convex_and_counterexamples()