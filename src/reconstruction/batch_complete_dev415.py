#!/usr/bin/env python3
"""
Fast, resilient, resumable, shard-parallel GPU Neural SDF V2 completion for ALL 415 development captures.
Strictly development-only (sealed test geese are excluded upstream).
"""
import argparse
import json
import time
import traceback
from pathlib import Path

import cv2
import numpy as np
import open3d as o3d
import torch
import torch.nn.functional as F
import trimesh
from PIL import Image
from scipy.ndimage import distance_transform_edt

from compare_methods import NeuralSDF, build_hull_and_shielded_freespace_gpu, make_watertight_from_sdf
from reconstruct_goose_sdf import evaluate_mesh, sample_fg_rays_gpu

torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True
torch.set_float32_matmul_precision("high")


def load_goose_cameras_robust(goose_dir: Path):
    """Robust 4-camera loader that gracefully handles occasional single-camera mask defects across 415 captures."""
    meta = json.loads((goose_dir / "metadata.json").read_text())
    cameras = []
    all_pts, all_norms, all_norm_valid = [], [], []

    for cam in meta["cameras"]:
        dev = cam["device"]
        intr = cam["intrinsics"]
        T_wc = np.asarray(cam["T_wc"], dtype=np.float64)
        T_cw = np.linalg.inv(T_wc)
        cam_center = T_wc[:3, 3]

        depth_raw = np.asarray(Image.open(goose_dir / f"{dev}_depth.png"))
        mask_raw = np.asarray(Image.open(goose_dir / f"{dev}_mask.png").convert("L")) > 127
        if int(mask_raw.sum()) < 200:
            continue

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
        clean_valid = valid & (jump < 0.022)
        if int(clean_valid.sum()) < 50:
            clean_valid = valid

        du = Xw_grid[1:-1, 2:] - Xw_grid[1:-1, :-2]
        dv = Xw_grid[2:, 1:-1] - Xw_grid[:-2, 1:-1]
        n_raw = np.cross(du, dv)
        n_len = np.linalg.norm(n_raw, axis=-1, keepdims=True)
        n_unit = np.zeros_like(Xw_grid)
        n_unit[1:-1, 1:-1] = n_raw / np.maximum(n_len, 1e-9)

        view_vec = cam_center[None, None, :] - Xw_grid
        view_unit = view_vec / np.maximum(np.linalg.norm(view_vec, axis=-1, keepdims=True), 1e-9)
        dot_v = np.sum(n_unit * view_unit, axis=-1)
        n_unit[dot_v < 0] *= -1.0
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

    pts = np.concatenate(all_pts, axis=0)
    norms = np.concatenate(all_norms, axis=0)
    norm_valid = np.concatenate(all_norm_valid, axis=0)

    # Check how many cameras agree with each point (strict all-cam first; fallback to >= N-1 if 1 camera mask broke)
    agree_counts = np.zeros(len(pts), dtype=np.int32)
    in_frame_counts = np.zeros(len(pts), dtype=np.int32)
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
        in_frame_counts += in_f.astype(np.int32)
        agree_counts += (in_f & (sd <= 6.0)).astype(np.int32)

    strict_keep = agree_counts == in_frame_counts
    if strict_keep.sum() >= max(2000, int(0.35 * len(pts))):
        keep = strict_keep
    else:
        # 1 camera mask likely had a severe dropout; relax to allowing 1 disagreement!
        keep = agree_counts >= np.maximum(1, in_frame_counts - 1)
        if keep.sum() < 500:
            keep = np.ones(len(pts), dtype=bool)

    pts, norms, norm_valid = pts[keep], norms[keep], norm_valid[keep]

    pcd = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(pts))
    labels = np.asarray(pcd.cluster_dbscan(eps=0.045, min_points=30, print_progress=False))
    if (labels >= 0).any():
        vals, counts = np.unique(labels[labels >= 0], return_counts=True)
        cc_keep = labels == vals[np.argmax(counts)]
        if cc_keep.sum() >= 500:
            pts, norms, norm_valid = pts[cc_keep], norms[cc_keep], norm_valid[cc_keep]
            pcd = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(pts))

    _, sor_idx = pcd.remove_statistical_outlier(nb_neighbors=20, std_ratio=2.5)
    sor_idx = np.asarray(sor_idx, dtype=np.int64)
    pts, norms, norm_valid = pts[sor_idx], norms[sor_idx], norm_valid[sor_idx]

    # Also drop any broken camera whose mask excludes >45% of the clean 3D goose points!
    good_cameras = []
    for cam in cameras:
        pc = pts @ cam["T_cw"][:3, :3].T + cam["T_cw"][:3, 3]
        rvec, _ = cv2.Rodrigues(cam["T_cw"][:3, :3])
        uv, _ = cv2.projectPoints(pts, rvec, cam["T_cw"][:3, 3], cam["K_m"], cam["dist"])
        uv = uv.reshape(-1, 2)
        u = np.rint(uv[:, 0]).astype(int)
        v = np.rint(uv[:, 1]).astype(int)
        in_f = (pc[:, 2] > 0.1) & (u >= 0) & (u < cam["mw"]) & (v >= 0) & (v < cam["mh"])
        if in_f.mean() > 0.2:
            inside_frac = float((cam["sd_mask_px"][v[in_f], u[in_f]] <= 10.0).mean())
            if inside_frac >= 0.55:
                good_cameras.append(cam)
    if len(good_cameras) >= 2:
        cameras = good_cameras

    # Clean z_clean_map outside goose bbox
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
        z_clean_new = np.zeros_like(z_m)
        z_clean_new[vs[in_box], us[in_box]] = z_m[vs[in_box], us[in_box]]
        cam["z_clean_map"] = z_clean_new

    return cameras, pts, norms, norm_valid


def reconstruct_fast_neural_sdf_v2(cameras, obs_pts, obs_norms, norm_valid, voxel_size=0.003, steps=1000, device="cuda"):
    torch.manual_seed(20261203)
    np.random.seed(20261203)
    t0 = time.time()

    bmin = obs_pts.min(0) - 0.055
    bmax = obs_pts.max(0) + 0.055
    center = 0.5 * (bmin + bmax)
    scale = 0.5 * float(np.max(bmax - bmin))

    ext = bmax - bmin
    shape = tuple(int(np.clip(np.ceil(e / voxel_size) + 1, 48, 224)) for e in ext)

    sdf_hull_f, freespace_f, _ = build_hull_and_shielded_freespace_gpu(
        cameras, obs_pts, bmin, bmax, shape, device
    )
    xs = torch.linspace(bmin[0], bmax[0], shape[0], device=device)
    ys = torch.linspace(bmin[1], bmax[1], shape[1], device=device)
    zs = torch.linspace(bmin[2], bmax[2], shape[2], device=device)
    gx, gy, gz = torch.meshgrid(xs, ys, zs, indexing="ij")
    all_v_w = torch.stack([gx, gy, gz], dim=-1)

    out_mask = (sdf_hull_f > 0.001) & (sdf_hull_f < 0.075)
    out_pts_w = all_v_w[out_mask]
    out_lb_norm = (sdf_hull_f[out_mask] - 0.0005).clamp_min(0.0) / scale

    free_mask = freespace_f > 0.002
    free_pts_w = all_v_w[free_mask]
    free_lb_norm = freespace_f[free_mask] / scale

    band_mask = (sdf_hull_f > -0.06) & (sdf_hull_f < 0.04)
    band_pts_w = all_v_w[band_mask]

    center_t = torch.tensor(center, device=device, dtype=torch.float32)
    pts_n = torch.tensor((obs_pts - center) / scale, device=device, dtype=torch.float32)
    norms_t = torch.tensor(obs_norms, device=device, dtype=torch.float32)
    nv_mask = torch.tensor(norm_valid, device=device, dtype=torch.bool)
    nv_pts_n = pts_n[nv_mask] if nv_mask.sum() >= 64 else pts_n
    nv_norms = norms_t[nv_mask] if nv_mask.sum() >= 64 else norms_t

    out_pts_n = (out_pts_w - center_t) / scale
    free_pts_n = (free_pts_w - center_t) / scale
    band_pts_n = (band_pts_w - center_t) / scale

    ray_pts_w = sample_fg_rays_gpu(cameras, bmin, bmax, n_rays_per_cam=2500, n_samples=40, device=device)
    ray_pts_n = (ray_pts_w - center_t) / scale

    net = NeuralSDF(n_freqs=5, hidden=256, n_layers=6).to(device)
    optimizer = torch.optim.Adam(net.parameters(), lr=1.8e-3)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=steps, eta_min=1e-4)
    eps_curv = 0.006 / scale

    for _ in range(steps):
        optimizer.zero_grad(set_to_none=True)

        idx = torch.randint(0, len(pts_n), (min(4096, len(pts_n)),), device=device)
        s_obs = net(pts_n[idx])
        loss_surf = F.smooth_l1_loss(s_obs, torch.zeros_like(s_obs), beta=0.006 / scale)

        nidx = torch.randint(0, len(nv_pts_n), (min(1280, len(nv_pts_n)),), device=device)
        bidx = torch.randint(0, len(band_pts_n), (min(1280, len(band_pts_n)),), device=device)
        p_surf = nv_pts_n[nidx].clone().detach().requires_grad_(True)
        p_band = (band_pts_n[bidx] + (torch.rand(len(bidx), 3, device=device) - 0.5) * (0.004 / scale)).requires_grad_(True)
        rand_dir = torch.randn_like(p_band)
        rand_dir = rand_dir / rand_dir.norm(dim=-1, keepdim=True).clamp_min(1e-6)
        p_band2 = (p_band.detach() + eps_curv * rand_dir).requires_grad_(True)

        p_cat = torch.cat([p_surf, p_band, p_band2], dim=0)
        s_cat = net(p_cat)
        g_cat = torch.autograd.grad(s_cat.sum(), p_cat, create_graph=True)[0]
        n1, n2 = len(p_surf), len(p_band)
        g_surf, g_b1, g_b2 = g_cat[:n1], g_cat[n1:n1 + n2], g_cat[n1 + n2:]

        g_surf_u = g_surf / g_surf.norm(dim=-1, keepdim=True).clamp_min(1e-6)
        loss_norm = (1.0 - (g_surf_u * nv_norms[nidx]).sum(dim=-1)).mean()
        loss_eik = (g_cat.norm(dim=-1) - 1.0).square().mean()

        g_b1_u = g_b1 / g_b1.norm(dim=-1, keepdim=True).clamp_min(1e-6)
        g_b2_u = g_b2 / g_b2.norm(dim=-1, keepdim=True).clamp_min(1e-6)
        loss_curv = (g_b1_u - g_b2_u).square().sum(dim=-1).mean()

        oidx = torch.randint(0, len(out_pts_n), (min(3584, len(out_pts_n)),), device=device)
        jitter = (torch.rand(len(oidx), 3, device=device) - 0.5) * (0.003 / scale)
        s_out = net(out_pts_n[oidx] + jitter)
        loss_hull = F.relu(out_lb_norm[oidx] - s_out).square().mean() * 20.0

        if len(free_pts_n) > 0:
            fidx = torch.randint(0, len(free_pts_n), (min(2048, len(free_pts_n)),), device=device)
            s_free = net(free_pts_n[fidx])
            loss_free = F.relu(free_lb_norm[fidx] - s_free).square().mean() * 12.0
        else:
            loss_free = 0.0

        ridx = torch.randint(0, len(ray_pts_n), (min(384, len(ray_pts_n)),), device=device)
        rp = ray_pts_n[ridx]
        r_s = net(rp.reshape(-1, 3)).view(len(ridx), -1)
        loss_sil = F.relu(r_s.min(dim=1).values + 0.0015 / scale).square().mean() * 12.0

        loss = 26.0 * loss_surf + 0.08 * loss_norm + 0.08 * loss_eik + 0.025 * loss_curv + loss_hull + loss_free + loss_sil
        loss.backward()
        optimizer.step()
        scheduler.step()

    q_n = (all_v_w.reshape(-1, 3) - center_t) / scale
    vals = []
    with torch.no_grad():
        for start in range(0, len(q_n), 300_000):
            vals.append(net(q_n[start:start + 300_000]) * scale)
    sdf_np = torch.cat(vals, dim=0).view(shape).cpu().numpy()

    mesh, sdf_clean = make_watertight_from_sdf(sdf_np, bmin, bmax, smooth_sigma=0.35, taubin_iters=14)

    # Extra physics features from exact watertight SDF volume!
    spacing = (bmax - bmin) / (np.array(shape) - 1)
    voxel_vol_l = float(np.prod(spacing) * 1000.0)
    occ = sdf_clean <= 0.0
    # Compute vertical (Y is downward in camera38) slice areas -> separate lower torso vs thin upper neck!
    y_slice_vols = occ.sum(axis=(0, 2)) * voxel_vol_l  # litres per Y-slice
    # Torso slices = slices whose cross-sectional area >= 25% of max slice area (excludes thin neck & thin feet!)
    max_slice = float(y_slice_vols.max()) if len(y_slice_vols) else 0.0
    torso_vol_l = float(y_slice_vols[y_slice_vols >= 0.25 * max_slice].sum()) if max_slice > 0 else 0.0
    core_vol_l = float(y_slice_vols[y_slice_vols >= 0.50 * max_slice].sum()) if max_slice > 0 else 0.0

    elapsed = time.time() - t0
    extra_phys = dict(
        sdf_voxel_volume_litres=float(occ.sum() * voxel_vol_l),
        torso_volume_litres=torso_vol_l,
        core_volume_litres=core_vol_l,
        max_horizontal_area_cm2=float((occ.sum(axis=(0, 2)).max() * spacing[0] * spacing[2]) * 1e4),
        cameras_used=len(cameras),
    )
    return mesh, extra_phys, elapsed


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--inputs", type=Path, required=True)
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--shard-idx", type=int, default=0)
    ap.add_argument("--num-shards", type=int, default=1)
    ap.add_argument("--steps", type=int, default=1000)
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)

    manifest = json.loads((args.inputs / "manifest.json").read_text())
    rows = manifest["rows"]
    if args.limit > 0:
        rows = rows[:args.limit]
    my_rows = [r for i, r in enumerate(rows) if i % args.num_shards == args.shard_idx]
    print(f"[Shard {args.shard_idx}/{args.num_shards}] Processing {len(my_rows)} captures...", flush=True)

    t_all = time.time()
    done_cnt = 0
    for idx, row in enumerate(my_rows):
        key = row["key"]
        g_in = args.inputs / key
        g_out = args.output / key
        g_out.mkdir(parents=True, exist_ok=True)

        if (g_out / "report.json").exists() and (g_out / "completed_uniform_16k.ply").exists():
            done_cnt += 1
            continue

        try:
            t0 = time.time()
            cameras, obs_pts, obs_norms, norm_valid = load_goose_cameras_robust(g_in)
            mesh, extra_phys, opt_sec = reconstruct_fast_neural_sdf_v2(
                cameras, obs_pts, obs_norms, norm_valid, voxel_size=0.003, steps=args.steps, device="cuda"
            )
            rep, surf_samples = evaluate_mesh(mesh, cameras, obs_pts)
            rep.update(extra_phys)
            rep["key"] = key
            rep["goose_id"] = row["goose_id"]
            rep["capture"] = row["capture"]
            rep["period"] = row["period"]
            rep["clean_observed_points"] = int(len(obs_pts))
            rep["opt_seconds"] = round(opt_sec, 2)

            # Save watertight mesh + smooth uniform 16k + merged 4mm point clouds
            mesh.export(g_out / "completed_mesh.obj")
            o3m = o3d.geometry.TriangleMesh(
                o3d.utility.Vector3dVector(mesh.vertices),
                o3d.utility.Vector3iVector(mesh.faces),
            )
            o3m.compute_vertex_normals()
            pcd_dense = o3m.sample_points_uniformly(number_of_points=80000)
            pcd_4mm = pcd_dense.voxel_down_sample(voxel_size=0.004)
            pcd_16k = o3m.sample_points_poisson_disk(number_of_points=16384, init_factor=3)
            o3d.io.write_point_cloud(str(g_out / "completed_uniform_16k.ply"), pcd_16k)

            obs_pcd = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(obs_pts))
            obs_4mm = obs_pcd.voxel_down_sample(voxel_size=0.004)
            d_to_obs = np.asarray(pcd_4mm.compute_point_cloud_distance(obs_pcd))
            fill_pts = np.asarray(pcd_4mm.points)[d_to_obs > 0.005]
            merged_pts = np.concatenate([np.asarray(obs_4mm.points), fill_pts], axis=0)
            pcd_m4 = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(merged_pts))
            o3d.io.write_point_cloud(str(g_out / "completed_merged_4mm.ply"), pcd_m4)

            rep["fill_fraction_4mm"] = float(len(fill_pts) / max(1, len(merged_pts)))
            rep["total_seconds"] = round(time.time() - t0, 2)
            (g_out / "report.json").write_text(json.dumps(rep, indent=2))
            done_cnt += 1
            if done_cnt <= 5 or done_cnt % 10 == 0 or done_cnt == len(my_rows):
                rate = done_cnt / max(1e-3, time.time() - t_all)
                eta_m = (len(my_rows) - done_cnt) / max(1e-3, rate) / 60.0
                print(
                    f"[S{args.shard_idx} {done_cnt:3d}/{len(my_rows)}] {key}: WT={rep['is_watertight']} "
                    f"vol={rep['volume_litres']:.2f}L torso={rep['torso_volume_litres']:.2f}L "
                    f"med={rep['obs_to_mesh_median_mm']:.1f}mm IoU={rep['silhouette_iou_mean']*100:.0f}% "
                    f"({rep['total_seconds']:.1f}s, ETA {eta_m:.1f}m)",
                    flush=True,
                )
        except Exception as exc:
            err = dict(key=key, error=str(exc), traceback=traceback.format_exc())
            (g_out / "error.json").write_text(json.dumps(err, indent=2))
            print(f"[S{args.shard_idx} ERR] {key}: {exc}", flush=True)

    print(f"[Shard {args.shard_idx}/{args.num_shards}] DONE {done_cnt}/{len(my_rows)} in {(time.time()-t_all)/60:.1f}m", flush=True)


if __name__ == "__main__":
    main()
