"""Mesh-derived geometric features with caller-provided gravity calibration."""
import json
from pathlib import Path
import numpy as np
import trimesh
from scipy.ndimage import binary_fill_holes, distance_transform_edt

def gravity_align_vertices(verts: np.ndarray, up: np.ndarray) -> np.ndarray:
    up = np.asarray(up, dtype=float)
    if up.shape != (3,) or not np.isfinite(up).all() or np.linalg.norm(up) == 0:
        raise ValueError("Supply a finite nonzero gravity-up vector")
    up = up / np.linalg.norm(up)
    ref = np.array([1.0, 0.0, 0.0]) if abs(up[0]) < 0.9 else np.array([0.0, 0.0, 1.0])
    e1 = np.cross(up, ref)
    e1 /= np.linalg.norm(e1)
    e2 = np.cross(up, e1)
    e2 /= np.linalg.norm(e2)
    R_grav = np.stack([e1, e2, up], axis=1)
    v_g = verts @ R_grav
    z_lo, z_hi = np.percentile(v_g[:, 2], [20, 65])
    tm = (v_g[:, 2] >= z_lo) & (v_g[:, 2] <= z_hi)
    xy = v_g[tm, :2] if tm.sum() > 50 else v_g[:, :2]
    xy_mean = xy.mean(0)
    xy_c = xy - xy_mean
    _, vecs = np.linalg.eigh(np.cov(xy_c.T))
    R_xy = vecs[:, ::-1]
    xy_rot = (v_g[:, :2] - xy_mean) @ R_xy
    if np.mean(xy_rot[:, 0] ** 3) < 0:
        xy_rot[:, 0] *= -1
    if np.mean(xy_rot[:, 1] ** 3) < 0:
        xy_rot[:, 1] *= -1
    z_shift = v_g[:, 2] - np.percentile(v_g[:, 2], 1)
    return np.stack([xy_rot[:, 0], xy_rot[:, 1], z_shift], axis=1)


def extract_biophysics_from_mesh(mesh_path: Path, report_path: Path, up: np.ndarray):
    """Exact 104-D Pure-Sensor Watertight Biophysics (no session indicators mixed in!)."""
    mesh = trimesh.load(mesh_path, force="mesh")
    rep = json.loads(report_path.read_text())

    v_ga = gravity_align_vertices(np.asarray(mesh.vertices, dtype=np.float64), up)
    m_ga = trimesh.Trimesh(vertices=v_ga, faces=mesh.faces, process=False)

    pitch = 0.005
    vox = m_ga.voxelized(pitch=pitch)
    occ = binary_fill_holes(vox.matrix.astype(bool))
    occ_pad = np.pad(occ, 1, mode="constant", constant_values=False)
    edt_m = distance_transform_edt(occ_pad, sampling=pitch)[1:-1, 1:-1, 1:-1]
    vox_vol_l = (pitch ** 3) * 1000.0

    feats = {}
    vol_total = max(float(occ.sum() * vox_vol_l), 1e-4)
    vol_mesh = max(float(rep.get("volume_litres", vol_total)), 1e-4)
    sa = max(float(rep.get("surface_area_m2", float(m_ga.area))), 1e-4)

    feats["mesh_vol_L"] = vol_mesh
    feats["vox_vol_L"] = vol_total
    feats["log_mesh_vol"] = np.log(vol_mesh)
    feats["cbrt_mesh_vol"] = vol_mesh ** (1.0 / 3.0)
    feats["surface_area_m2"] = sa
    feats["log_surface_area"] = np.log(sa)
    feats["compactness"] = ((vol_mesh * 1e-3) ** (2.0 / 3.0)) / sa
    feats["surf_to_vol"] = sa / (vol_mesh * 1e-3)
    feats["fill_frac"] = float(rep.get("fill_fraction_4mm", 0.0))

    # 1. Virtual Feather Stripping (d = 5..60 mm)
    for d_mm in (5, 10, 15, 20, 25, 30, 35, 40, 45, 50, 60):
        cv = float((edt_m >= d_mm * 0.001).sum() * vox_vol_l)
        feats[f"core_vol_d{d_mm:02d}"] = cv
        feats[f"log_core_d{d_mm:02d}"] = np.log(cv + 0.05)
        feats[f"cbrt_core_d{d_mm:02d}"] = cv ** (1.0 / 3.0)
        feats[f"core_ratio_d{d_mm:02d}"] = cv / vol_total

    feats["shell_0_15"] = vol_total - feats["core_vol_d15"]
    feats["shell_0_25"] = vol_total - feats["core_vol_d25"]
    feats["shell_15_30"] = feats["core_vol_d15"] - feats["core_vol_d30"]
    feats["core20_to_shell20"] = feats["core_vol_d20"] / max(vol_total - feats["core_vol_d20"], 1e-4)
    feats["core30_to_shell30"] = feats["core_vol_d30"] / max(vol_total - feats["core_vol_d30"], 1e-4)

    in_edt = edt_m[occ] * 1000.0
    if len(in_edt) > 0:
        feats["r_max_mm"] = float(in_edt.max())
        feats["r_mean_mm"] = float(in_edt.mean())
        feats["r_std_mm"] = float(in_edt.std())
        for q in (50, 75, 90, 95, 99):
            feats[f"r_p{q}_mm"] = float(np.percentile(in_edt, q))
        feats["inscribed_sphere_vol_L"] = (4.0 / 3.0) * np.pi * ((feats["r_max_mm"] * 0.001) ** 3) * 1000.0
        feats["log_r_max"] = np.log(max(feats["r_max_mm"], 1.0))
        feats["deep_weighted_vol"] = float(np.sum((edt_m[occ] / max(edt_m.max(), 1e-4)) ** 2) * vox_vol_l)
        feats["deep_weighted_vol3"] = float(np.sum((edt_m[occ] / max(edt_m.max(), 1e-4)) ** 3) * vox_vol_l)
    else:
        for k in ["r_max_mm", "r_mean_mm", "r_std_mm", "r_p50_mm", "r_p75_mm", "r_p90_mm",
                  "r_p95_mm", "r_p99_mm", "inscribed_sphere_vol_L", "log_r_max",
                  "deep_weighted_vol", "deep_weighted_vol3"]:
            feats[k] = 0.0

    # 2. Gravity-aligned anatomy
    z_areas_cm2 = occ.sum(axis=(0, 1)) * ((pitch * 100.0) ** 2)
    nz = len(z_areas_cm2)
    max_z_area = float(z_areas_cm2.max()) if nz else 0.0
    feats["max_horiz_area_cm2"] = max_z_area
    feats["log_max_horiz_area"] = np.log(max(max_z_area, 1.0))

    torso_z = z_areas_cm2 >= (0.30 * max_z_area)
    core_z = z_areas_cm2 >= (0.55 * max_z_area)
    feats["torso_vol_z30"] = float(z_areas_cm2[torso_z].sum() * (pitch * 100.0) * 1e-3)
    feats["torso_vol_z55"] = float(z_areas_cm2[core_z].sum() * (pitch * 100.0) * 1e-3)
    feats["log_torso_z30"] = np.log(max(feats["torso_vol_z30"], 0.05))
    feats["torso_height_cm"] = float(torso_z.sum() * pitch * 100.0)
    feats["total_height_cm"] = float(nz * pitch * 100.0)

    if torso_z.any():
        tz_idx = np.where(torso_z)[0]
        z_bot, z_top = int(tz_idx[0]), int(tz_idx[-1])
        feats["leg_vol_L"] = float(z_areas_cm2[:z_bot].sum() * (pitch * 100.0) * 1e-3)
        feats["neck_head_vol_L"] = float(z_areas_cm2[z_top + 1:].sum() * (pitch * 100.0) * 1e-3)
        feats["leg_height_cm"] = float(z_bot * pitch * 100.0)
        feats["neck_height_cm"] = float((nz - 1 - z_top) * pitch * 100.0)
        leg_areas = z_areas_cm2[:max(1, z_bot)]
        feats["shank_area_med_cm2"] = float(np.median(leg_areas[leg_areas > 0])) if (leg_areas > 0).any() else 0.0

        torso_occ = occ[:, :, z_bot:z_top + 1]
        tx, ty, _ = np.where(torso_occ)
        L_cm = float((np.percentile(tx, 98) - np.percentile(tx, 2)) * pitch * 100.0) if len(tx) > 10 else 0.0
        W_cm = float((np.percentile(ty, 98) - np.percentile(ty, 2)) * pitch * 100.0) if len(ty) > 10 else 0.0
        H_cm = float((z_top - z_bot + 1) * pitch * 100.0)
        feats["torso_len_cm"] = L_cm
        feats["chest_width_cm"] = W_cm
        feats["torso_depth_cm"] = H_cm
        feats["torso_ellipsoid_L"] = (np.pi / 6.0) * L_cm * W_cm * H_cm * 1e-3
        feats["torso_peeled_ellip_L"] = (np.pi / 6.0) * max(L_cm - 3.0, 1.0) * max(W_cm - 3.0, 1.0) * max(H_cm - 3.0, 1.0) * 1e-3
        feats["chest_girth_approx_cm"] = np.pi * (0.5 * (W_cm + H_cm))
        feats["torso_aspect_LW"] = L_cm / max(W_cm, 1.0)
        feats["torso_aspect_WH"] = W_cm / max(H_cm, 1.0)
        feats["torso_fill_factor"] = feats["torso_vol_z30"] / max(feats["torso_ellipsoid_L"], 0.05)

        torso_edt = edt_m[:, :, z_bot:z_top + 1]
        for d_mm in (15, 25, 35):
            tv_d = float((torso_edt >= d_mm * 0.001).sum() * vox_vol_l)
            feats[f"torso_core_d{d_mm}"] = tv_d
            feats[f"log_torso_core_d{d_mm}"] = np.log(tv_d + 0.05)
    else:
        for k in ["leg_vol_L", "neck_head_vol_L", "leg_height_cm", "neck_height_cm", "shank_area_med_cm2",
                  "torso_len_cm", "chest_width_cm", "torso_depth_cm", "torso_ellipsoid_L", "torso_peeled_ellip_L",
                  "chest_girth_approx_cm", "torso_aspect_LW", "torso_aspect_WH", "torso_fill_factor",
                  "torso_core_d15", "log_torso_core_d15", "torso_core_d25", "log_torso_core_d25",
                  "torso_core_d35", "log_torso_core_d35"]:
            feats[k] = 0.0

    x_areas = occ.sum(axis=(1, 2)) * ((pitch * 100.0) ** 2)
    y_areas = occ.sum(axis=(0, 2)) * ((pitch * 100.0) ** 2)
    feats["max_sagittal_area_cm2"] = float(x_areas.max()) if len(x_areas) else 0.0
    feats["max_lateral_area_cm2"] = float(y_areas.max()) if len(y_areas) else 0.0
    nz_x = np.where(x_areas > 0)[0]
    if len(nz_x) >= 5:
        for ci, ch in enumerate(np.array_split(x_areas[nz_x[0]:nz_x[-1] + 1], 5)):
            feats[f"x_prof_{ci}_cm2"] = float(ch.mean())
    else:
        for ci in range(5):
            feats[f"x_prof_{ci}_cm2"] = 0.0

    return list(feats.keys()), np.asarray(list(feats.values()), dtype=np.float32)


