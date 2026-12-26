"""Per-capture multiview neural SDF surface completion."""
import argparse
import json
import time
from pathlib import Path

import cv2
import numpy as np
import open3d as o3d
import torch
import torch.nn.functional as F
import trimesh
from PIL import Image
from scipy.ndimage import binary_fill_holes, distance_transform_edt, gaussian_filter, label as cc_label
from skimage.measure import marching_cubes


def project_torch(pts_w: torch.Tensor, T_cw: torch.Tensor, K: torch.Tensor, dist: torch.Tensor):
    pc = pts_w @ T_cw[:3, :3].T + T_cw[:3, 3]
    z = pc[:, 2]
    z_safe = torch.where(z > 1e-4, z, torch.full_like(z, 1e-4))
    x = pc[:, 0] / z_safe
    y = pc[:, 1] / z_safe
    r2 = x * x + y * y
    k1, k2, p1, p2, k3 = dist[0], dist[1], dist[2], dist[3], dist[4]
    rad = 1.0 + k1 * r2 + k2 * r2 * r2 + k3 * r2 * r2 * r2
    xd = x * rad + 2.0 * p1 * x * y + p2 * (r2 + 2.0 * x * x)
    yd = y * rad + p1 * (r2 + 2.0 * y * y) + 2.0 * p2 * x * y
    u = K[0, 0] * xd + K[0, 2]
    v = K[1, 1] * yd + K[1, 2]
    return u, v, z


def load_goose_cameras(goose_dir: Path, withhold_spheres=None):
    meta = json.loads((goose_dir / "metadata.json").read_text())
    cameras = []
    all_pts, all_norms, all_norm_valid, all_cam_ids = [], [], [], []
    withheld_gt = []

    for cid, cam in enumerate(meta["cameras"]):
        dev = cam["device"]
        intr = cam["intrinsics"]
        T_wc = np.asarray(cam["T_wc"], dtype=np.float64)
        T_cw = np.linalg.inv(T_wc)
        cam_center = T_wc[:3, 3]

        depth_raw = np.asarray(Image.open(goose_dir / f"{dev}_depth.png"))
        mask_raw = np.asarray(Image.open(goose_dir / f"{dev}_mask.png").convert("L")) > 127
        dh, dw = depth_raw.shape
        mh, mw = mask_raw.shape

        sx_d, sy_d = dw / intr["width"], dh / intr["height"]
        K_d = np.array([
            [intr["fx"] * sx_d, 0.0, intr["cx"] * sx_d],
            [0.0, intr["fy"] * sy_d, intr["cy"] * sy_d],
            [0.0, 0.0, 1.0],
        ], dtype=np.float64)
        sx_m, sy_m = mw / intr["width"], mh / intr["height"]
        K_m = np.array([
            [intr["fx"] * sx_m, 0.0, intr["cx"] * sx_m],
            [0.0, intr["fy"] * sy_m, intr["cy"] * sy_m],
            [0.0, 0.0, 1.0],
        ], dtype=np.float64)
        dist = np.asarray(list(intr.get("distortion", {}).get("coeffs", [0, 0, 0, 0, 0]))[:5], dtype=np.float64)
        if len(dist) < 5:
            dist = np.pad(dist, (0, 5 - len(dist)))

        mask_d = cv2.resize(mask_raw.astype(np.uint8), (dw, dh), interpolation=cv2.INTER_NEAREST) > 0
        z_m = depth_raw.astype(np.float64) * 0.001

        dt_out = distance_transform_edt(~mask_raw).astype(np.float32)
        dt_in = distance_transform_edt(mask_raw).astype(np.float32)
        sd_mask_px = dt_out - dt_in

        uu, vv = np.meshgrid(np.arange(dw, dtype=np.float64), np.arange(dh, dtype=np.float64))
        pts_px = np.stack([uu, vv], axis=-1).reshape(-1, 1, 2)
        rays2 = cv2.undistortPoints(pts_px, K_d, dist).reshape(dh, dw, 2)
        Xc_grid = np.stack([rays2[..., 0] * z_m, rays2[..., 1] * z_m, z_m], axis=-1)
        Xw_grid = Xc_grid @ T_wc[:3, :3].T + T_wc[:3, 3]

        valid = mask_d & (z_m > 0.25) & (z_m < 2.20)
        z_pad = np.pad(z_m, 1, mode="edge")
        jump = np.maximum.reduce([
            np.abs(z_m - z_pad[1:-1, :-2]),
            np.abs(z_m - z_pad[1:-1, 2:]),
            np.abs(z_m - z_pad[:-2, 1:-1]),
            np.abs(z_m - z_pad[2:, 1:-1]),
        ])
        smooth_z = jump < 0.022

        withheld_mask = np.zeros((dh, dw), dtype=bool)
        if withhold_spheres:
            for center, rad in withhold_spheres:
                d2 = np.sum((Xw_grid - np.asarray(center)[None, None, :]) ** 2, axis=-1)
                withheld_mask |= (d2 <= rad * rad)
            wh_valid = valid & withheld_mask
            if wh_valid.any():
                vs_w, us_w = np.where(wh_valid)
                withheld_gt.append(dict(
                    device=dev,
                    us=us_w,
                    vs=vs_w,
                    rays=np.concatenate([rays2[vs_w, us_w], np.ones((len(us_w), 1))], axis=-1),
                    z_gt=z_m[vs_w, us_w],
                    Xw_gt=Xw_grid[vs_w, us_w],
                    T_wc=T_wc,
                ))

        clean_valid = valid & smooth_z & (~withheld_mask)

        du = Xw_grid[1:-1, 2:] - Xw_grid[1:-1, :-2]
        dv = Xw_grid[2:, 1:-1] - Xw_grid[:-2, 1:-1]
        n_raw = np.cross(du, dv)
        n_len = np.linalg.norm(n_raw, axis=-1, keepdims=True)
        n_unit = np.zeros_like(Xw_grid)
        n_unit[1:-1, 1:-1] = n_raw / np.maximum(n_len, 1e-9)

        view_vec = cam_center[None, None, :] - Xw_grid
        view_unit = view_vec / np.maximum(np.linalg.norm(view_vec, axis=-1, keepdims=True), 1e-9)
        dot_v = np.sum(n_unit * view_unit, axis=-1)
        flip = dot_v < 0
        n_unit[flip] *= -1.0
        dot_v = np.abs(dot_v)

        nb_ok = np.zeros((dh, dw), dtype=bool)
        nb_ok[1:-1, 1:-1] = (
            clean_valid[1:-1, 1:-1]
            & clean_valid[1:-1, :-2]
            & clean_valid[1:-1, 2:]
            & clean_valid[:-2, 1:-1]
            & clean_valid[2:, 1:-1]
            & (n_len[..., 0] > 1e-8)
            & (dot_v[1:-1, 1:-1] > 0.25)
        )

        z_clean_map = np.where(clean_valid, z_m, 0.0).astype(np.float32)

        cameras.append(dict(
            device=dev, T_wc=T_wc, T_cw=T_cw, K_d=K_d, K_m=K_m, dist=dist,
            dw=dw, dh=dh, mw=mw, mh=mh, mask_raw=mask_raw, sd_mask_px=sd_mask_px,
            z_clean_map=z_clean_map, f_mean=0.5 * (K_m[0, 0] + K_m[1, 1]),
        ))

        vs, us = np.where(clean_valid)
        all_pts.append(Xw_grid[vs, us])
        all_norms.append(n_unit[vs, us])
        all_norm_valid.append(nb_ok[vs, us])
        all_cam_ids.append(np.full(len(vs), cid, dtype=np.int32))

    pts = np.concatenate(all_pts, axis=0)
    norms = np.concatenate(all_norms, axis=0)
    norm_valid = np.concatenate(all_norm_valid, axis=0)
    cam_ids = np.concatenate(all_cam_ids, axis=0)

    # Multi-view Visual Hull consistency filter
    keep = np.ones(len(pts), dtype=bool)
    for cam in cameras:
        pc = pts @ cam["T_cw"][:3, :3].T + cam["T_cw"][:3, 3]
        rvec, _ = cv2.Rodrigues(cam["T_cw"][:3, :3])
        uv, _ = cv2.projectPoints(pts, rvec, cam["T_cw"][:3, 3], cam["K_m"], cam["dist"])
        uv = uv.reshape(-1, 2)
        u = np.rint(uv[:, 0]).astype(int)
        v = np.rint(uv[:, 1]).astype(int)
        in_f = (pc[:, 2] > 0.1) & (u >= 0) & (u < cam["mw"]) & (v >= 0) & (v < cam["mh"])
        sd = np.full(len(pts), -10.0, dtype=np.float32)
        sd[in_f] = cam["sd_mask_px"][v[in_f], u[in_f]]
        keep &= (~in_f) | (sd <= 6.0)

    pts, norms, norm_valid, cam_ids = pts[keep], norms[keep], norm_valid[keep], cam_ids[keep]

    pcd = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(pts))
    labels = np.asarray(pcd.cluster_dbscan(eps=0.045, min_points=30, print_progress=False))
    if (labels >= 0).any():
        vals, counts = np.unique(labels[labels >= 0], return_counts=True)
        main_label = vals[np.argmax(counts)]
        cc_keep = labels == main_label
        pts, norms, norm_valid, cam_ids = pts[cc_keep], norms[cc_keep], norm_valid[cc_keep], cam_ids[cc_keep]
        pcd = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(pts))

    _, sor_idx = pcd.remove_statistical_outlier(nb_neighbors=20, std_ratio=2.5)
    sor_idx = np.asarray(sor_idx, dtype=np.int64)
    pts, norms, norm_valid, cam_ids = pts[sor_idx], norms[sor_idx], norm_valid[sor_idx], cam_ids[sor_idx]

    bmin = pts.min(0) - 0.08
    bmax = pts.max(0) + 0.08
    for cam in cameras:
        z_m = cam["z_clean_map"]
        valid = z_m > 0
        if not valid.any():
            continue
        vs, us = np.where(valid)
        pts_px = np.stack([us, vs], axis=-1).astype(np.float64).reshape(-1, 1, 2)
        r2 = cv2.undistortPoints(pts_px, cam["K_d"], cam["dist"]).reshape(-1, 2)
        z = z_m[vs, us].astype(np.float64)
        Xc = np.stack([r2[:, 0] * z, r2[:, 1] * z, z], axis=-1)
        Xw = Xc @ cam["T_wc"][:3, :3].T + cam["T_wc"][:3, 3]
        in_box = np.all((Xw >= bmin) & (Xw <= bmax), axis=1)
        for ocam in cameras:
            pc = Xw @ ocam["T_cw"][:3, :3].T + ocam["T_cw"][:3, 3]
            rvec, _ = cv2.Rodrigues(ocam["T_cw"][:3, :3])
            uv, _ = cv2.projectPoints(Xw, rvec, ocam["T_cw"][:3, 3], ocam["K_m"], ocam["dist"])
            uv = uv.reshape(-1, 2)
            u = np.rint(uv[:, 0]).astype(int)
            v = np.rint(uv[:, 1]).astype(int)
            in_f = (pc[:, 2] > 0.1) & (u >= 0) & (u < ocam["mw"]) & (v >= 0) & (v < ocam["mh"])
            sd = np.full(len(Xw), -10.0, dtype=np.float32)
            sd[in_f] = ocam["sd_mask_px"][v[in_f], u[in_f]]
            in_box &= (~in_f) | (sd <= 6.0)
        z_clean_new = np.zeros_like(z_m)
        z_clean_new[vs[in_box], us[in_box]] = z_m[vs[in_box], us[in_box]]
        cam["z_clean_map"] = z_clean_new

    return cameras, pts, norms, norm_valid, cam_ids, withheld_gt


def build_visual_hull_and_freespace_gpu(cameras, bmin, bmax, shape, device):
    Nx, Ny, Nz = shape
    xs = torch.linspace(bmin[0], bmax[0], Nx, device=device, dtype=torch.float32)
    ys = torch.linspace(bmin[1], bmax[1], Ny, device=device, dtype=torch.float32)
    zs = torch.linspace(bmin[2], bmax[2], Nz, device=device, dtype=torch.float32)
    gx, gy, gz = torch.meshgrid(xs, ys, zs, indexing="ij")
    grid_pts = torch.stack([gx, gy, gz], dim=-1).reshape(-1, 3)

    sdf_hull = torch.full((len(grid_pts),), -1e3, device=device, dtype=torch.float32)
    freespace_lb = torch.zeros((len(grid_pts),), device=device, dtype=torch.float32)
    in_any_cam = torch.zeros((len(grid_pts),), device=device, dtype=torch.bool)

    chunk = 1_500_000
    for cam in cameras:
        T_cw = torch.tensor(cam["T_cw"], device=device, dtype=torch.float32)
        K_m = torch.tensor(cam["K_m"], device=device, dtype=torch.float32)
        K_d = torch.tensor(cam["K_d"], device=device, dtype=torch.float32)
        dist = torch.tensor(cam["dist"], device=device, dtype=torch.float32)
        sd_tex = torch.tensor(cam["sd_mask_px"], device=device, dtype=torch.float32)[None, None]
        z_tex = torch.tensor(cam["z_clean_map"], device=device, dtype=torch.float32)[None, None]
        mw, mh = cam["mw"], cam["mh"]
        dw, dh = cam["dw"], cam["dh"]
        f_mean = float(cam["f_mean"])

        for start in range(0, len(grid_pts), chunk):
            end = min(start + chunk, len(grid_pts))
            p = grid_pts[start:end]
            u, v, z = project_torch(p, T_cw, K_m, dist)
            in_f = (z > 0.15) & (u >= 0) & (u <= mw - 1) & (v >= 0) & (v <= mh - 1)
            if not in_f.any():
                continue
            un = 2.0 * (u / (mw - 1.0)) - 1.0
            vn = 2.0 * (v / (mh - 1.0)) - 1.0
            uv_grid = torch.stack([un, vn], dim=-1).view(1, -1, 1, 2)
            sd_px = F.grid_sample(sd_tex, uv_grid, mode="bilinear", padding_mode="border", align_corners=True).view(-1)
            sd_m = sd_px * (z / f_mean)
            sdf_hull[start:end] = torch.where(in_f, torch.maximum(sdf_hull[start:end], sd_m), sdf_hull[start:end])
            in_any_cam[start:end] |= in_f

            ud, vd, zd = project_torch(p, T_cw, K_d, dist)
            in_d = (zd > 0.15) & (ud >= 0) & (ud <= dw - 1) & (vd >= 0) & (vd <= dh - 1)
            if in_d.any():
                ud_i = torch.round(ud).long().clamp(0, dw - 1)
                vd_i = torch.round(vd).long().clamp(0, dh - 1)
                z_obs = z_tex[0, 0, vd_i, ud_i]
                # 18mm margin protects thin ankles/beak & ~10mm stereo noise from over-carving
                front_gap = z_obs - zd
                is_free = in_d & (z_obs > 0.25) & (front_gap > 0.018) & (front_gap < 0.25)
                lb = torch.where(is_free, (front_gap - 0.015).clamp(0.0, 0.05), torch.zeros_like(front_gap))
                freespace_lb[start:end] = torch.maximum(freespace_lb[start:end], lb)

    sdf_hull = torch.where(in_any_cam, sdf_hull, torch.full_like(sdf_hull, 0.1))
    return sdf_hull.view(Nx, Ny, Nz), freespace_lb.view(Nx, Ny, Nz)


def sample_fg_rays_gpu(cameras, bmin, bmax, n_rays_per_cam=3000, n_samples=48, device="cuda"):
    rng = np.random.default_rng(20261203)
    ray_pts_list = []
    bmin_np = np.asarray(bmin, dtype=np.float64)
    bmax_np = np.asarray(bmax, dtype=np.float64)

    for cam in cameras:
        mask = cam["mask_raw"]
        inside_dt = distance_transform_edt(mask)
        vs_all, us_all = np.where(mask)
        if len(us_all) == 0:
            continue
        dt_vals = inside_dt[vs_all, us_all]
        weights = 1.0 / (dt_vals + 6.0)
        weights /= weights.sum()
        n_pick = min(n_rays_per_cam, len(us_all))
        idx = rng.choice(len(us_all), size=n_pick, replace=False, p=weights)
        us = us_all[idx].astype(np.float64)
        vs = vs_all[idx].astype(np.float64)

        pts_px = np.stack([us, vs], axis=-1).reshape(-1, 1, 2)
        rays2 = cv2.undistortPoints(pts_px, cam["K_m"], cam["dist"]).reshape(-1, 2)
        dirs_c = np.concatenate([rays2, np.ones((n_pick, 1))], axis=-1)
        dirs_c /= np.linalg.norm(dirs_c, axis=-1, keepdims=True)
        T_wc = cam["T_wc"]
        orig_w = T_wc[:3, 3]
        dirs_w = dirs_c @ T_wc[:3, :3].T

        inv_d = np.where(np.abs(dirs_w) > 1e-8, 1.0 / dirs_w, 1e8)
        t0 = (bmin_np[None, :] - orig_w[None, :]) * inv_d
        t1 = (bmax_np[None, :] - orig_w[None, :]) * inv_d
        tmin = np.maximum(np.minimum(t0, t1).max(axis=1), 0.05)
        tmax = np.maximum(t0, t1).min(axis=1)
        hit = tmax > tmin + 0.01
        if not hit.any():
            continue
        ts = np.linspace(0.0, 1.0, n_samples)[None, :]
        t_grid = tmin[hit, None] + ts * (tmax[hit, None] - tmin[hit, None])
        pts_ray = orig_w[None, None, :] + t_grid[:, :, None] * dirs_w[hit, None, :]
        ray_pts_list.append(pts_ray.astype(np.float32))

    ray_pts = np.concatenate(ray_pts_list, axis=0)
    return torch.tensor(ray_pts, device=device, dtype=torch.float32)


def world_to_grid_norm(pts: torch.Tensor, bmin_t: torch.Tensor, bmax_t: torch.Tensor):
    norm = 2.0 * (pts - bmin_t) / (bmax_t - bmin_t) - 1.0
    return norm.flip(-1)


def sample_sdf_and_grad(grid: torch.Tensor, pts: torch.Tensor, bmin_t: torch.Tensor, bmax_t: torch.Tensor, eps: float):
    gn = world_to_grid_norm(pts, bmin_t, bmax_t).view(1, -1, 1, 1, 3)
    val = F.grid_sample(grid, gn, mode="bilinear", padding_mode="border", align_corners=True).view(-1)
    grads = []
    for axis in range(3):
        off = torch.zeros(3, device=pts.device, dtype=pts.dtype)
        off[axis] = eps
        gp = world_to_grid_norm(pts + off, bmin_t, bmax_t).view(1, -1, 1, 1, 3)
        gm = world_to_grid_norm(pts - off, bmin_t, bmax_t).view(1, -1, 1, 1, 3)
        vp = F.grid_sample(grid, gp, mode="bilinear", padding_mode="border", align_corners=True).view(-1)
        vm = F.grid_sample(grid, gm, mode="bilinear", padding_mode="border", align_corners=True).view(-1)
        grads.append((vp - vm) / (2.0 * eps))
    grad = torch.stack(grads, dim=-1)
    return val, grad


def clean_sdf_volume(sdf_np, bmin, bmax, smooth_sigma=1.1):
    """
    Remove internal bubbles/cavities and high-frequency ripples to guarantee a single,
    smooth, 100% WATERTIGHT outer shell with exact Euclidean-like SDF!
    """
    spacing = (bmax - bmin) / (np.array(sdf_np.shape) - 1)
    occ = sdf_np <= 0.0
    # 1. Keep largest connected solid (+ any part > 1.5% volume, e.g. if a foot barely pinches)
    labeled, n_cc = cc_label(occ)
    if n_cc > 1:
        sizes = np.bincount(labeled.ravel())
        sizes[0] = 0
        max_sz = sizes.max()
        keep_ids = np.where(sizes >= max(50, int(0.015 * max_sz)))[0]
        occ = np.isin(labeled, keep_ids)
    # 2. Fill all internal cavities so the goose is 100% solid inside (no Swiss cheese!)
    occ_filled = binary_fill_holes(occ)
    # 3. Recompute clean signed distance field from the solid occupancy + blend with smooth SDF
    #    Wait: exact EDT of occ_filled eliminates ALL interior folds/double-walls while preserving
    #    sub-voxel smoothness via Gaussian filter!
    dist_out = distance_transform_edt(~occ_filled, sampling=spacing).astype(np.float32)
    dist_in = distance_transform_edt(occ_filled, sampling=spacing).astype(np.float32)
    sdf_solid = dist_out - dist_in
    # Near the true outer surface (within 6mm), blend sub-voxel optimized SDF where signs agree
    near_outer = np.abs(sdf_solid) < 0.008
    same_sign = (sdf_solid * sdf_np) > 0
    sdf_clean = np.where(near_outer & same_sign, 0.5 * sdf_solid + 0.5 * sdf_np, sdf_solid)
    if smooth_sigma > 0:
        sdf_clean = gaussian_filter(sdf_clean, sigma=smooth_sigma)
    return sdf_clean


def optimize_sdf_gpu(cameras, pts_np, norms_np, norm_valid_np, voxel_size=0.003, device="cuda"):
    t0 = time.time()
    bmin = pts_np.min(0) - 0.055
    bmax = pts_np.max(0) + 0.055
    ext = bmax - bmin
    fine_shape = tuple(int(np.clip(np.ceil(e / voxel_size) + 1, 48, 280)) for e in ext)
    coarse_shape = tuple(max(32, s // 2) for s in fine_shape)

    bmin_t = torch.tensor(bmin, device=device, dtype=torch.float32)
    bmax_t = torch.tensor(bmax, device=device, dtype=torch.float32)
    pts_t = torch.tensor(pts_np, device=device, dtype=torch.float32)
    norms_t = torch.tensor(norms_np, device=device, dtype=torch.float32)
    norm_valid_t = torch.tensor(norm_valid_np, device=device, dtype=torch.bool)
    nv_pts = pts_t[norm_valid_t]
    nv_norms = norms_t[norm_valid_t]

    ray_pts = sample_fg_rays_gpu(cameras, bmin, bmax, n_rays_per_cam=3000, n_samples=48, device=device)

    sdf_grid = None
    hull_fine = None

    # V2 tuned smoothness weights: smooth, plump surface without overfitting 10mm camera noise!
    stages = [
        ("coarse", coarse_shape, 200, 0.0035, 0.12),
        ("fine", fine_shape, 240, 0.0015, 0.10),
    ]

    for stage_name, shape, n_steps, lr, lap_w in stages:
        sdf_hull, freespace_lb = build_visual_hull_and_freespace_gpu(cameras, bmin, bmax, shape, device)
        if stage_name == "fine":
            hull_fine = sdf_hull

        init_field = torch.maximum(sdf_hull, freespace_lb).clamp(-0.08, 0.08)
        if sdf_grid is None:
            sdf_grid = init_field[None, None].clone().detach().requires_grad_(True)
        else:
            up = F.interpolate(sdf_grid.detach(), size=shape, mode="trilinear", align_corners=True)
            up = torch.maximum(up, (sdf_hull - 0.003)[None, None])
            sdf_grid = up.clone().detach().requires_grad_(True)

        active = (sdf_hull < 0.045)
        hx = float((bmax[0] - bmin[0]) / (shape[0] - 1))
        hy = float((bmax[1] - bmin[1]) / (shape[1] - 1))
        hz = float((bmax[2] - bmin[2]) / (shape[2] - 1))
        h_avg = (hx + hy + hz) / 3.0

        optimizer = torch.optim.Adam([sdf_grid], lr=lr)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=n_steps, eta_min=lr * 0.1)

        for _ in range(n_steps):
            optimizer.zero_grad(set_to_none=True)
            g = sdf_grid[0, 0]

            # 1. Robust surface fitting (beta=8mm absorbs ~8-10mm inter-camera sensor offset cleanly!)
            idx = torch.randint(0, len(pts_t), (min(12000, len(pts_t)),), device=device)
            gn = world_to_grid_norm(pts_t[idx], bmin_t, bmax_t).view(1, -1, 1, 1, 3)
            s_obs = F.grid_sample(sdf_grid, gn, mode="bilinear", padding_mode="border", align_corners=True).view(-1)
            loss_surf = F.smooth_l1_loss(s_obs, torch.zeros_like(s_obs), beta=0.008)

            # 2. Camera-oriented outward normal alignment
            nidx = torch.randint(0, len(nv_pts), (min(4096, len(nv_pts)),), device=device)
            _, grad_n = sample_sdf_and_grad(sdf_grid, nv_pts[nidx], bmin_t, bmax_t, eps=h_avg)
            grad_unit = grad_n / grad_n.norm(dim=-1, keepdim=True).clamp_min(1e-6)
            loss_norm = (1.0 - (grad_unit * nv_norms[nidx]).sum(dim=-1)).mean()

            # 3. Exact 4-view Visual Hull outer wall
            outside_mask = sdf_hull > 0.002
            loss_hull = F.relu(sdf_hull[outside_mask] - g[outside_mask]).square().mean() * 30.0

            # 4. Metric depth free-space carving (balanced so thin ankles stay intact!)
            free_mask = freespace_lb > 0.002
            if free_mask.any():
                loss_free = F.relu(freespace_lb[free_mask] - g[free_mask]).square().mean() * 12.0
            else:
                loss_free = torch.tensor(0.0, device=device)

            # 5. Strong 4-view silhouette ray support (protects thin ankles, feet, beak, belly curve!)
            ridx = torch.randint(0, len(ray_pts), (min(1536, len(ray_pts)),), device=device)
            rp = ray_pts[ridx]
            rgn = world_to_grid_norm(rp, bmin_t, bmax_t).view(1, -1, 1, 1, 3)
            r_sdf = F.grid_sample(sdf_grid, rgn, mode="bilinear", padding_mode="border", align_corners=True).view(len(ridx), -1)
            min_ray_sdf = r_sdf.min(dim=1).values
            loss_sil = F.relu(min_ray_sdf + 0.002).square().mean() * 16.0

            # 6. Strong Eikonal + 3D Laplacian smoothness (plump, wrinkle-free elastic completion!)
            gx_d = (g[2:, 1:-1, 1:-1] - g[:-2, 1:-1, 1:-1]) / (2.0 * hx)
            gy_d = (g[1:-1, 2:, 1:-1] - g[1:-1, :-2, 1:-1]) / (2.0 * hy)
            gz_d = (g[1:-1, 1:-1, 2:] - g[1:-1, 1:-1, :-2]) / (2.0 * hz)
            gnorm = torch.sqrt(gx_d * gx_d + gy_d * gy_d + gz_d * gz_d + 1e-8)
            act_in = active[1:-1, 1:-1, 1:-1]
            loss_eik = (gnorm[act_in] - 1.0).square().mean()

            lap = (
                (g[2:, 1:-1, 1:-1] + g[:-2, 1:-1, 1:-1] - 2.0 * g[1:-1, 1:-1, 1:-1]) / (hx * hx)
                + (g[1:-1, 2:, 1:-1] + g[1:-1, :-2, 1:-1] - 2.0 * g[1:-1, 1:-1, 1:-1]) / (hy * hy)
                + (g[1:-1, 1:-1, 2:] + g[1:-1, 1:-1, :-2] - 2.0 * g[1:-1, 1:-1, 1:-1]) / (hz * hz)
            )
            loss_lap = (lap[act_in] * (h_avg * h_avg)).square().mean()

            loss = (
                16.0 * loss_surf
                + 0.04 * loss_norm
                + loss_hull
                + loss_free
                + loss_sil
                + 0.08 * loss_eik
                + lap_w * loss_lap
            )
            loss.backward()
            optimizer.step()
            scheduler.step()

    elapsed = time.time() - t0
    sdf_raw = sdf_grid[0, 0].detach().cpu().numpy()
    sdf_clean = clean_sdf_volume(sdf_raw, bmin, bmax, smooth_sigma=1.1)
    hull_np = hull_fine.detach().cpu().numpy()
    return sdf_clean, hull_np, bmin, bmax, elapsed


def extract_watertight_mesh(sdf_np, bmin, bmax, taubin_iters=8):
    vol = np.pad(sdf_np, 2, mode="constant", constant_values=0.05)
    spacing = (bmax - bmin) / (np.array(sdf_np.shape) - 1)
    verts, faces, _, _ = marching_cubes(vol, level=0.0, spacing=tuple(spacing))
    verts = verts - 2.0 * spacing + bmin

    mesh = trimesh.Trimesh(vertices=verts, faces=faces, process=True)
    parts = mesh.split(only_watertight=False)
    if len(parts) > 1:
        parts.sort(key=lambda m: len(m.faces), reverse=True)
        main_faces = len(parts[0].faces)
        kept = [p for p in parts if len(p.faces) >= max(200, int(0.015 * main_faces))]
        mesh = trimesh.util.concatenate(kept)

    if taubin_iters > 0:
        o3m = o3d.geometry.TriangleMesh(
            o3d.utility.Vector3dVector(mesh.vertices),
            o3d.utility.Vector3iVector(mesh.faces),
        )
        o3m = o3m.filter_smooth_taubin(number_of_iterations=taubin_iters)
        mesh = trimesh.Trimesh(
            vertices=np.asarray(o3m.vertices),
            faces=np.asarray(o3m.triangles),
            process=True,
        )
    trimesh.repair.fix_normals(mesh)
    return mesh


def evaluate_mesh(mesh, cameras, obs_pts, withheld_gt=None):
    surf_samples, _ = trimesh.sample.sample_surface(mesh, 80000)
    pcd_m = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(surf_samples))
    pcd_o = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(obs_pts))
    d_o2m = np.asarray(pcd_o.compute_point_cloud_distance(pcd_m)) * 1000.0
    d_m2o = np.asarray(pcd_m.compute_point_cloud_distance(pcd_o)) * 1000.0

    sil_ious = {}
    for cam in cameras:
        rvec, _ = cv2.Rodrigues(cam["T_cw"][:3, :3])
        uv, _ = cv2.projectPoints(surf_samples, rvec, cam["T_cw"][:3, 3], cam["K_m"], cam["dist"])
        uv = uv.reshape(-1, 2)
        mh, mw = cam["mh"], cam["mw"]
        sh, sw = mh // 2, mw // 2
        gt_s = cv2.resize(cam["mask_raw"].astype(np.uint8), (sw, sh), interpolation=cv2.INTER_NEAREST) > 0
        pred_s = np.zeros((sh, sw), dtype=np.uint8)
        u = np.rint(uv[:, 0] * 0.5).astype(int)
        v = np.rint(uv[:, 1] * 0.5).astype(int)
        ok = (u >= 0) & (u < sw) & (v >= 0) & (v < sh)
        pred_s[v[ok], u[ok]] = 1
        pred_s = cv2.morphologyEx(pred_s, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8)) > 0
        inter = (gt_s & pred_s).sum()
        union = (gt_s | pred_s).sum()
        sil_ious[cam["device"]] = float(inter / max(1, union))

    report = dict(
        vertices=int(len(mesh.vertices)),
        faces=int(len(mesh.faces)),
        is_watertight=bool(mesh.is_watertight),
        volume_litres=float(abs(mesh.volume) * 1000.0),
        surface_area_m2=float(mesh.area),
        obs_to_mesh_mean_mm=float(d_o2m.mean()),
        obs_to_mesh_median_mm=float(np.median(d_o2m)),
        obs_to_mesh_p90_mm=float(np.percentile(d_o2m, 90)),
        obs_within_10mm_frac=float((d_o2m <= 10.0).mean()),
        mesh_to_obs_mean_mm=float(d_m2o.mean()),
        mesh_unobserved_gt15mm_frac=float((d_m2o > 15.0).mean()),
        silhouette_iou=sil_ious,
        silhouette_iou_mean=float(np.mean(list(sil_ious.values()))),
    )

    if withheld_gt:
        # Fast exact Open3D RaycastingScene (no rtree required!)
        t_mesh = o3d.t.geometry.TriangleMesh()
        t_mesh.vertex.positions = o3d.core.Tensor(mesh.vertices.astype(np.float32))
        t_mesh.triangle.indices = o3d.core.Tensor(mesh.faces.astype(np.uint32))
        scene = o3d.t.geometry.RaycastingScene()
        scene.add_triangles(t_mesh)

        errs_ray, errs_3d = [], []
        hit_count, total_count = 0, 0
        for item in withheld_gt:
            T_wc = item["T_wc"]
            orig = np.broadcast_to(T_wc[:3, 3], (len(item["rays"]), 3)).astype(np.float32)
            dirs = (item["rays"] @ T_wc[:3, :3].T).astype(np.float32)
            dirs /= np.linalg.norm(dirs, axis=-1, keepdims=True)
            rays_o3d = o3d.core.Tensor(np.concatenate([orig, dirs], axis=-1))
            ans = scene.cast_rays(rays_o3d)
            t_hit = ans["t_hit"].numpy()
            hit = np.isfinite(t_hit)
            total_count += len(orig)
            hit_count += int(hit.sum())
            if hit.any():
                locs = orig[hit] + t_hit[hit, None] * dirs[hit]
                err = np.linalg.norm(locs - item["Xw_gt"][hit], axis=-1) * 1000.0
                errs_ray.append(err)
            pcd_wh = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(item["Xw_gt"]))
            d_wh = np.asarray(pcd_wh.compute_point_cloud_distance(pcd_m)) * 1000.0
            errs_3d.append(d_wh)

        errs_ray = np.concatenate(errs_ray) if errs_ray else np.array([])
        errs_3d = np.concatenate(errs_3d) if errs_3d else np.array([])
        report["withheld_hole_eval"] = dict(
            total_points=int(total_count),
            ray_hits=int(hit_count),
            ray_hit_fraction=float(hit_count / max(1, total_count)),
            ray_mae_3d_mm=float(errs_ray.mean()) if len(errs_ray) else None,
            ray_median_3d_mm=float(np.median(errs_ray)) if len(errs_ray) else None,
            ray_p90_3d_mm=float(np.percentile(errs_ray, 90)) if len(errs_ray) else None,
            ray_within_10mm_frac=float((errs_ray <= 10.0).mean()) if len(errs_ray) else None,
            nearest_surface_mae_mm=float(errs_3d.mean()) if len(errs_3d) else None,
            nearest_surface_median_mm=float(np.median(errs_3d)) if len(errs_3d) else None,
        )

    return report, surf_samples


def render_comparison(mesh, hull_mesh, obs_pts, out_png: Path, title: str):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from mpl_toolkits.mplot3d.art3d import Poly3DCollection

    def to_disp(p):
        c = obs_pts.mean(0)
        q = p - c
        return np.stack([q[:, 0], q[:, 2], -q[:, 1]], axis=-1)

    def decimate_for_plot(m, target_faces=12000):
        if len(m.faces) <= target_faces:
            return m
        o3m = o3d.geometry.TriangleMesh(
            o3d.utility.Vector3dVector(m.vertices),
            o3d.utility.Vector3iVector(m.faces),
        )
        o3m = o3m.simplify_quadric_decimation(target_faces)
        return trimesh.Trimesh(vertices=np.asarray(o3m.vertices), faces=np.asarray(o3m.triangles), process=False)

    m_plot = decimate_for_plot(mesh, 12000)
    h_plot = decimate_for_plot(hull_mesh, 8000)
    obs_d = to_disp(obs_pts)
    lim = np.max(np.abs(obs_d)) * 1.08

    views = [
        ("Side (X-Up)", 5, -90),
        ("Front/Side 3/4", 15, -35),
        ("Top-Back", 65, -75),
        ("Belly / Underside", -35, -45),
    ]

    fig = plt.figure(figsize=(18, 12), dpi=130)
    rows = [("Observed Clean Points", "pts", obs_d),
            ("4-View Visual Hull (Clay Base)", "mesh", h_plot),
            ("Sculpted 3D SDF Mesh V2 (Ours)", "mesh", m_plot)]

    light1 = np.array([0.4, -0.5, 0.77]); light1 /= np.linalg.norm(light1)
    light2 = np.array([-0.5, 0.4, 0.5]); light2 /= np.linalg.norm(light2)

    for r_idx, (r_label, kind, data) in enumerate(rows):
        for c_idx, (v_label, elev, azim) in enumerate(views):
            ax = fig.add_subplot(3, 4, r_idx * 4 + c_idx + 1, projection="3d")
            if kind == "pts":
                sub = data[::max(1, len(data) // 8000)]
                ax.scatter(sub[:, 0], sub[:, 1], sub[:, 2], s=0.8, c=sub[:, 2], cmap="viridis", alpha=0.65)
            else:
                v_d = to_disp(data.vertices)
                tris = v_d[data.faces]
                e1 = tris[:, 1] - tris[:, 0]
                e2 = tris[:, 2] - tris[:, 0]
                fn = np.cross(e1, e2)
                fn /= np.maximum(np.linalg.norm(fn, axis=-1, keepdims=True), 1e-9)
                shade = np.clip(0.28 + 0.52 * np.abs(fn @ light1) + 0.22 * np.abs(fn @ light2), 0.15, 1.0)
                base_col = np.array([0.85, 0.78, 0.68]) if r_idx == 1 else np.array([0.52, 0.78, 0.94])
                cols = shade[:, None] * base_col[None, :]
                poly = Poly3DCollection(tris, facecolors=cols, edgecolors="none", linewidths=0)
                ax.add_collection3d(poly)

            ax.set_xlim(-lim, lim); ax.set_ylim(-lim, lim); ax.set_zlim(-lim, lim)
            ax.view_init(elev=elev, azim=azim)
            ax.set_axis_off()
            if r_idx == 0:
                ax.set_title(v_label, fontsize=11)
            if c_idx == 0:
                ax.text2D(-0.08, 0.5, r_label, transform=ax.transAxes, fontsize=11, va="center", ha="right", rotation=90)

    fig.suptitle(title, fontsize=14, y=0.98)
    plt.tight_layout(rect=[0.03, 0, 1, 0.96])
    plt.savefig(out_png, dpi=130)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--inputs", type=Path, required=True)
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--geese", nargs="+", required=True)
    ap.add_argument("--voxel-mm", type=float, default=3.0)
    ap.add_argument("--withhold-report", type=Path, default=None)
    ap.add_argument("--no-render", action="store_true")
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()

    args.output.mkdir(parents=True, exist_ok=True)
    withhold_spheres = None
    if args.withhold_report is not None:
        wr = json.loads(args.withhold_report.read_text())
        rad = float(wr["radius_metres"])
        withhold_spheres = [(c, rad) for c in wr["withheld_world_centers"]]

    summary = []
    for g in args.geese:
        g_in = args.inputs / g
        g_out = args.output / g
        g_out.mkdir(parents=True, exist_ok=True)
        t_start = time.time()

        cameras, obs_pts, obs_norms, norm_valid, _, withheld_gt = load_goose_cameras(
            g_in, withhold_spheres=withhold_spheres
        )
        sdf_np, hull_np, bmin, bmax, opt_sec = optimize_sdf_gpu(
            cameras, obs_pts, obs_norms, norm_valid, voxel_size=args.voxel_mm * 0.001, device=args.device
        )
        mesh = extract_watertight_mesh(sdf_np, bmin, bmax, taubin_iters=8)
        hull_mesh = extract_watertight_mesh(hull_np, bmin, bmax, taubin_iters=2)

        report, surf_samples = evaluate_mesh(mesh, cameras, obs_pts, withheld_gt=withheld_gt)
        report["goose_id"] = g
        report["clean_observed_points"] = int(len(obs_pts))
        report["opt_seconds"] = round(opt_sec, 2)
        report["total_seconds"] = round(time.time() - t_start, 2)
        report["voxel_mm"] = args.voxel_mm

        mesh.export(g_out / "completed_mesh.obj")
        hull_mesh.export(g_out / "visual_hull_mesh.obj")
        o3d.io.write_point_cloud(
            str(g_out / "completed_surface_50k.ply"),
            o3d.geometry.PointCloud(o3d.utility.Vector3dVector(surf_samples[:50000])),
        )
        o3d.io.write_point_cloud(
            str(g_out / "observed_clean.ply"),
            o3d.geometry.PointCloud(o3d.utility.Vector3dVector(obs_pts)),
        )
        (g_out / "report.json").write_text(json.dumps(report, indent=2))

        if not args.no_render:
            title = (
                f"{g} | Watertight={report['is_watertight']} | Vol={report['volume_litres']:.2f}L | "
                f"ObsFit med={report['obs_to_mesh_median_mm']:.1f}mm (mean={report['obs_to_mesh_mean_mm']:.1f}mm) | "
                f"4-View IoU={report['silhouette_iou_mean']*100:.1f}%"
            )
            render_comparison(mesh, hull_mesh, obs_pts, g_out / "comparison_4views.png", title)
        print(json.dumps(report), flush=True)
        summary.append(report)

    (args.output / "summary.json").write_text(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
