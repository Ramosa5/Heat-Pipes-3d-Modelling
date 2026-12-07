import numpy as np
from dataclasses import dataclass
from typing import Literal, Optional, Tuple

try:
    from scipy.ndimage import binary_erosion, gaussian_filter1d
    HAS_SCIPY = True
except Exception:
    HAS_SCIPY = False


# ==============================================================================
# 1. LEGACY BASELINE B1 (stan zamrożony z main_old.py / audyt M1)
# ==============================================================================
def _profile_from_mask_columns_legacy(mask_2d: np.ndarray, p_lo: float = 5.0, p_hi: float = 95.0):
    H, W = mask_2d.shape
    center = np.zeros(W, dtype=np.float32)
    half = np.zeros(W, dtype=np.float32)
    valid = np.zeros(W, dtype=bool)

    for x in range(W):
        ys = np.where(mask_2d[:, x] > 0)[0]
        if ys.size == 0:
            center[x] = (H - 1) / 2.0
            half[x] = 0.0
            valid[x] = False
            continue
        y0 = int(np.percentile(ys, p_lo))
        y1 = int(np.percentile(ys, p_hi))
        if y1 < y0:
            y0, y1 = y1, y0
        center[x] = 0.5 * (y0 + y1)
        half[x] = 0.5 * (y1 - y0)
        valid[x] = True

    return center, half, valid


def build_volume_legacy_b1(
    mask_top_yz: np.ndarray,
    mask_side_xz: np.ndarray,
    diameter_mm: float,
    voxel_mm: Optional[float] = None,
    smooth_sigma_z: float = 2.0,
    min_radius_vox: float = 0.8,
) -> Tuple[np.ndarray, float, float]:
    """Dokładna rekonstrukcja B1 z main_old.py (bez zależności od PyVista/OpenCV)."""
    H, W = mask_top_yz.shape
    mm_per_px = diameter_mm / float(H)
    if voxel_mm is None:
        voxel_mm = mm_per_px

    R_vox = int(round((diameter_mm / 2.0) / voxel_mm))
    radial_size = 2 * R_vox + 1
    z_length_size = max(1, int(round((W * mm_per_px) / voxel_mm)))
    z_map = np.linspace(0, z_length_size - 1, W).round().astype(int)
    cx = cy = R_vox

    yc_px, yhalf_px, yvalid = _profile_from_mask_columns_legacy(mask_top_yz)
    xc_px, xhalf_px, xvalid = _profile_from_mask_columns_legacy(mask_side_xz)
    valid_both = xvalid & yvalid

    xhalf_px[~valid_both] = 0.0
    yhalf_px[~valid_both] = 0.0

    px_center = (H - 1) / 2.0
    x0_vox = np.round(((xc_px - px_center) * mm_per_px) / voxel_mm).astype(np.int32) + cx
    y0_vox = np.round(((yc_px - px_center) * mm_per_px) / voxel_mm).astype(np.int32) + cy
    a_vox = np.maximum(0.0, (xhalf_px * mm_per_px) / voxel_mm).astype(np.float32)
    b_vox = np.maximum(0.0, (yhalf_px * mm_per_px) / voxel_mm).astype(np.float32)

    if smooth_sigma_z and smooth_sigma_z > 0 and HAS_SCIPY:
        a_vox = gaussian_filter1d(a_vox, sigma=smooth_sigma_z).astype(np.float32)
        b_vox = gaussian_filter1d(b_vox, sigma=smooth_sigma_z).astype(np.float32)

    a_vox = np.where(a_vox > 0.0, np.maximum(a_vox, min_radius_vox), 0.0)
    b_vox = np.where(b_vox > 0.0, np.maximum(b_vox, min_radius_vox), 0.0)

    vol = np.zeros((radial_size, radial_size, z_length_size), dtype=bool)
    xx, yy = np.meshgrid(np.arange(radial_size), np.arange(radial_size), indexing="ij")
    pipe_mask = ((xx - cx) ** 2 + (yy - cy) ** 2) <= (R_vox ** 2)

    for z_px in range(W):
        if a_vox[z_px] <= 0.0 or b_vox[z_px] <= 0.0:
            continue
        zv = int(z_map[z_px])
        x0 = int(np.clip(x0_vox[z_px], 0, radial_size - 1))
        y0 = int(np.clip(y0_vox[z_px], 0, radial_size - 1))
        ell = (((xx - x0) / float(a_vox[z_px])) ** 2 + ((yy - y0) / float(b_vox[z_px])) ** 2) <= 1.0
        vol[:, :, zv] = pipe_mask & ell

    return vol, mm_per_px, voxel_mm


def rotational_fit_score(
    points: np.ndarray,
    n_sections: int = 50,
    min_points_per_section: int = 5,
    radius_statistic: str = "median",
) -> Tuple[float, Optional[float], Optional[float]]:
    """Współczynnik dopasowania do bryły obrotowej I_rot z main_old.py."""
    if points is None or len(points) < 10:
        return 0.0, None, None

    pts = np.asarray(points, dtype=np.float64)
    centered = pts - pts.mean(axis=0)
    eigvals, eigvecs = np.linalg.eigh(np.cov(centered.T))
    main_axis = eigvecs[:, np.argmax(eigvals)]
    main_axis /= np.linalg.norm(main_axis)

    z_local = centered @ main_axis
    radii = np.linalg.norm(centered - np.outer(z_local, main_axis), axis=1)
    z_min, z_max = z_local.min(), z_local.max()
    if np.isclose(z_min, z_max):
        return 0.0, None, None

    bins = np.linspace(z_min, z_max, n_sections + 1)
    section_ids = np.clip(np.digitize(z_local, bins) - 1, 0, n_sections - 1)
    r_profile = np.full(n_sections, np.nan)

    for k in range(n_sections):
        mask = section_ids == k
        if np.sum(mask) >= min_points_per_section:
            r_profile[k] = np.percentile(radii[mask], 95) if radius_statistic == "percentile" else np.median(radii[mask])

    valid = ~np.isnan(r_profile)
    if np.sum(valid) < 3:
        return 0.0, None, None

    xs = np.arange(n_sections)
    r_profile[~valid] = np.interp(xs[~valid], xs[valid], r_profile[valid])
    mean_error = float(np.mean(np.abs(radii - r_profile[section_ids])))
    R = float(np.mean(r_profile))
    score = float(np.clip(1.0 - mean_error / R, 0.0, 1.0)) if R > 1e-9 else 0.0
    return score, mean_error, R


# ==============================================================================
# 2. WARSTWA METROLOGICZNA: Przedziały [L, U] i reguła wstrzymania raportu
# ==============================================================================
Decision = Literal["REPORT", "REQUEST_3RD_VIEW", "ABSTAIN", "REJECT_MODEL"]


@dataclass
class VolumeDecisionResult:
    decision: Decision
    lower_bound: float
    upper_bound: float
    minimax_estimate: float
    rel_half_width: float
    reason: str


def minimax_interval_summary(L: float, U: float) -> Tuple[float, float]:
    """Estymator minimaksowy V_hat = 2LU/(L+U) oraz względny promień niepewności (U-L)/(U+L)."""
    if U <= 0.0:
        return 0.0, 1.0
    if L <= 0.0:
        return 0.5 * U, 1.0
    v_hat = (2.0 * L * U) / (L + U)
    rel_err = (U - L) / (U + L)
    return v_hat, rel_err


def elliptical_section_bounds_2view(a: float, b: float, R: float = 1.0) -> Tuple[float, float]:
    """Ostre granice pola przekroju elipsy wewnątrz rury o promieniu R dla 2 rzutów."""
    if a <= 0.0 or b <= 0.0:
        return 0.0, 0.0
    if a > R or b > R:
        return np.nan, np.nan

    c_max_pipe = np.sqrt(max(0.0, (R**2 - a**2) * (R**2 - b**2)))
    c_max = min(a * b * 0.9999, c_max_pipe)

    area_max = np.pi * a * b
    area_min = np.pi * np.sqrt(max(0.0, (a * b) ** 2 - c_max**2))
    return float(area_min), float(area_max)


def elliptical_section_3view(
    a: float, b: float, h_theta: float, theta_deg: float = 45.0, R: float = 1.0, eps_support: float = 0.0
) -> Tuple[bool, float, float]:
    """Identyfikacja przekroju eliptycznego z 3. widoku pod kątem theta_deg."""
    theta = np.deg2rad(theta_deg)
    sin2t = np.sin(2.0 * theta)
    if abs(sin2t) < 1e-6:
        raise ValueError("Kąt 3. widoku nie może być wielokrotnością 90 stopni.")

    h_lo = max(0.0, h_theta - eps_support)
    h_hi = h_theta + eps_support

    base = (a * np.cos(theta)) ** 2 + (b * np.sin(theta)) ** 2
    c_lo = (h_lo**2 - base) / sin2t
    c_hi = (h_hi**2 - base) / sin2t
    if c_lo > c_hi:
        c_lo, c_hi = c_hi, c_lo

    c_pipe = np.sqrt(max(0.0, (R**2 - a**2) * (R**2 - b**2)))
    c_limit = min(a * b, c_pipe)

    eff_lo = max(-c_limit, c_lo)
    eff_hi = min(c_limit, c_hi)

    if eff_lo > eff_hi:
        return False, np.nan, np.nan

    abs_c_max = max(abs(eff_lo), abs(eff_hi))
    abs_c_min = 0.0 if (eff_lo <= 0.0 <= eff_hi) else min(abs(eff_lo), abs(eff_hi))

    # Ścisła dodatnia określoność det(Q) = a^2 b^2 - c^2 > 0 (odrzuca zdegenerowany kwadrat)
    if abs_c_min >= a * b - 1e-12:
        return False, np.nan, np.nan

    area_min = np.pi * np.sqrt(max(0.0, (a * b) ** 2 - abs_c_max**2))
    area_max = np.pi * np.sqrt(max(0.0, (a * b) ** 2 - abs_c_min**2))
    return True, float(area_min), float(area_max)


def decide_volume_reporting(
    L2: float,
    U2: float,
    tolerance: float = 0.10,
    third_view_available: bool = False,
    consistent_3v: bool = True,
    L3: Optional[float] = None,
    U3: Optional[float] = None,
) -> VolumeDecisionResult:
    """Trójstanowa reguła decyzyjna: REPORT / REQUEST_3RD_VIEW / ABSTAIN / REJECT_MODEL."""
    if np.isnan(L2) or np.isnan(U2):
        return VolumeDecisionResult("REJECT_MODEL", 0.0, 0.0, 0.0, 1.0, "Niezgodność 2-widokowa z geometrią rury.")

    v2, err2 = minimax_interval_summary(L2, U2)
    if err2 <= tolerance:
        return VolumeDecisionResult("REPORT", L2, U2, v2, err2, "2 widoki wystarczające w zadanej tolerancji.")

    if not third_view_available:
        return VolumeDecisionResult(
            "REQUEST_3RD_VIEW", L2, U2, v2, err2,
            f"Niepewność 2-widokowa ({err2:.1%}) > tolerancja ({tolerance:.1%}); zalecany 3. widok 45°."
        )

    if not consistent_3v or L3 is None or U3 is None or np.isnan(L3):
        return VolumeDecisionResult(
            "REJECT_MODEL", L2, U2, v2, err2,
            "3. widok odrzuca założenie eliptyczności przekroju."
        )

    v3, err3 = minimax_interval_summary(L3, U3)
    if err3 <= tolerance:
        return VolumeDecisionResult("REPORT", L3, U3, v3, err3, "3. widok zawęził niepewność poniżej tolerancji.")

    return VolumeDecisionResult(
        "ABSTAIN", L3, U3, v3, err3,
        f"Niepewność po 3. widoku ({err3:.1%}) nadal przekracza tolerancję ({tolerance:.1%}) — wstrzymano raport."
    )


if __name__ == "__main__":
    R = 1.0
    L_pipe = 6.0
    a = b = 0.60

    print("=== BENCHMARK IDENTYCZNYCH RZUTÓW ORTOGONALNYCH (M2) ===")
    for rho in [0.00, 0.35, 0.60]:
        v_true = (2.0 / 3.0) * np.pi * L_pipe * a * b * np.sqrt(1.0 - rho**2)
        v_ideal_2v = (2.0 / 3.0) * np.pi * L_pipe * a * b
        h_45 = a * np.sqrt(1.0 + rho)

        axial_factor = (2.0 / 3.0) * L_pipe
        a_min2, a_max2 = elliptical_section_bounds_2view(a, b, R=R)
        L2, U2 = axial_factor * a_min2, axial_factor * a_max2

        ok3, a_min3, a_max3 = elliptical_section_3view(a, b, h_45, theta_deg=45.0, R=R, eps_support=0.004)
        L3, U3 = axial_factor * a_min3, axial_factor * a_max3

        res_2v = decide_volume_reporting(L2, U2, tolerance=0.10, third_view_available=False)
        res_3v = decide_volume_reporting(L2, U2, tolerance=0.10, third_view_available=True,
                                         consistent_3v=ok3, L3=L3, U3=U3)

        ideal_err_pct = 100.0 * (v_ideal_2v - v_true) / v_true
        print(
            f"rho={rho:.2f} | V_true={v_true:.6f} | h_45={h_45:.6f} | "
            f"Błąd B1(ideal)={ideal_err_pct:+.1f}% | "
            f"Decyzja 2D: {res_2v.decision} (err={res_2v.rel_half_width:.1%}) -> "
            f"Decyzja 3D(45°): {res_3v.decision} (V_hat={res_3v.minimax_estimate:.4f}, err={res_3v.rel_half_width:.1%})"
        )