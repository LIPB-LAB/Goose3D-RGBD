#!/usr/bin/env python3
"""
Polished V2 Continuous Neural Implicit SDF (IGR-MLP + 4-View Visual Hull + Metric Depth/Normal +
Observed-Point Shield + Surface Curvature Smoothness) for full 20-goose metric 3D completion.

Outputs per goose (in exact metric world coordinates, metres):
  - completed_mesh.obj                  : 100% watertight smooth 3D mesh
  - completed_surface_50k.ply           : 50,000 uniform points sampled on completed mesh
  - observed_clean.ply                  : cleaned 4-camera metric observed point cloud
  - merged_observed_plus_completed.ply  : exact observed points + completed fill points (>5mm from obs)
  - renders_and_overlays.png            : 4-angle shaded 3D renders + 4-camera mask overlays
  - report.json                         : full geometry & silhouette metrics
"""
import argparse
import json
import math
import time
from pathlib import Path

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d.art3d import Poly3DCollection
import numpy as np
import open3d as o3d
import torch
import torch.nn as nn
import torch.nn.functional as F
import trimesh
from PIL import Image
from scipy.ndimage import binary_fill_holes, distance_transform_edt, gaussian_filter, label as cc_label
from skimage.measure import marching_cubes

from compare_methods import NeuralSDF, build_hull_and_shielded_freespace_gpu, make_watertight_from_sdf
from reconstruct_goose_sdf import evaluate_mesh, load_goose_cameras, sample_fg_rays_gpu


def reconstruct_neural_sdf_v2(
    cameras,
    obs_pts,
    obs_norms,
    norm_valid,
    voxel_size=0.003,
    steps=1500,
    seed=20261203,
    device="cuda",
):
    """
    Continuous Neural SDF V2:
      - Fine 3mm Visual Hull + Observed-Point-Shielded Free-Space supervision (tighter hull fit!)
      - Exact autograd outward normal alignment + Eikonal regularization
      - Finite-difference normal-smoothness (curvature) prior for porcelain-smooth organic surfaces
      - 4-view foreground ray silhouette support to preserve thin ankles, webbed feet, beak & belly
    """
    torch.manual_seed(seed)
    np.random.seed(seed)
    t0 = time.time()

    bmin = obs_pts.min(0) - 0.055
    bmax = obs_pts.max(0) + 0.055
    center = 0.5 * (bmin + bmax)
    scale = 0.5 * float(np.max(bmax - bmin))

    ext = bmax - bmin
    shape = tuple(int(np.clip(np.ceil(e / voxel_size) + 1, 48, 240)) for e in ext)

    # Fine-resolution (3mm) Visual Hull + Shielded Free-Space reference grid
    sdf_hull_f, freespace_f, _ = build_hull_and_shielded_freespace_gpu(
        cameras, obs_pts, bmin, bmax, shape, device
    )
    xs = torch.linspace(bmin[0], bmax[0], shape[0], device=device)
    ys = torch.linspace(bmin[1], bmax[1], shape[1], device=device)
    zs = torch.linspace(bmin[2], bmax[2], shape[2], device=device)
    gx, gy, gz = torch.meshgrid(xs, ys, zs, indexing="ij")
    all_v_w = torch.stack([gx, gy, gz], dim=-1)

    # Exterior Visual Hull points (0.5mm tight barrier, up to 7cm out)
    out_mask = (sdf_hull_f > 0.001) & (sdf_hull_f < 0.075)
    out_pts_w = all_v_w[out_mask]
    out_lb_norm = (sdf_hull_f[out_mask] - 0.0005).clamp_min(0.0) / scale

    # Shielded metric depth free-space points
    free_mask = freespace_f > 0.002
    free_pts_w = all_v_w[free_mask]
    free_lb_norm = freespace_f[free_mask] / scale

    # Active near-hull points for Eikonal + curvature smoothness sampling
    band_mask = (sdf_hull_f > -0.06) & (sdf_hull_f < 0.04)
    band_pts_w = all_v_w[band_mask]

    center_t = torch.tensor(center, device=device, dtype=torch.float32)
    pts_n = torch.tensor((obs_pts - center) / scale, device=device, dtype=torch.float32)
    norms_t = torch.tensor(obs_norms, device=device, dtype=torch.float32)
    nv_mask = torch.tensor(norm_valid, device=device, dtype=torch.bool)
    nv_pts_n, nv_norms = pts_n[nv_mask], norms_t[nv_mask]

    out_pts_n = (out_pts_w - center_t) / scale
    free_pts_n = (free_pts_w - center_t) / scale
    band_pts_n = (band_pts_w - center_t) / scale

    ray_pts_w = sample_fg_rays_gpu(cameras, bmin, bmax, n_rays_per_cam=3000, n_samples=44, device=device)
    ray_pts_n = (ray_pts_w - center_t) / scale

    net = NeuralSDF(n_freqs=5, hidden=256, n_layers=6).to(device)
    optimizer = torch.optim.Adam(net.parameters(), lr=1.5e-3)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=steps, eta_min=8e-5)

    eps_curv = 0.006 / scale  # 6mm neighbor perturbation for organic curvature smoothness

    for step in range(steps):
        optimizer.zero_grad(set_to_none=True)

        # 1. Observed surface fit (Huber beta = 6mm)
        idx = torch.randint(0, len(pts_n), (min(4096, len(pts_n)),), device=device)
        s_obs = net(pts_n[idx])
        loss_surf = F.smooth_l1_loss(s_obs, torch.zeros_like(s_obs), beta=0.006 / scale)

        # 2. Exact autograd normals + Eikonal + Curvature smoothness on surface + band
        nidx = torch.randint(0, len(nv_pts_n), (min(1536, len(nv_pts_n)),), device=device)
        bidx = torch.randint(0, len(band_pts_n), (min(1536, len(band_pts_n)),), device=device)
        p_surf = nv_pts_n[nidx].clone().detach().requires_grad_(True)
        p_band = (band_pts_n[bidx] + (torch.rand(len(bidx), 3, device=device) - 0.5) * (0.004 / scale)).requires_grad_(True)
        # Curvature smoothness pair (perturbed point 6mm away on random direction)
        rand_dir = torch.randn_like(p_band)
        rand_dir = rand_dir / rand_dir.norm(dim=-1, keepdim=True).clamp_min(1e-6)
        p_band2 = (p_band.detach() + eps_curv * rand_dir).requires_grad_(True)

        p_cat = torch.cat([p_surf, p_band, p_band2], dim=0)
        s_cat = net(p_cat)
        g_cat = torch.autograd.grad(s_cat.sum(), p_cat, create_graph=True)[0]
        n1 = len(p_surf)
        n2 = len(p_band)
        g_surf = g_cat[:n1]
        g_b1 = g_cat[n1:n1 + n2]
        g_b2 = g_cat[n1 + n2:]

        g_surf_u = g_surf / g_surf.norm(dim=-1, keepdim=True).clamp_min(1e-6)
        loss_norm = (1.0 - (g_surf_u * nv_norms[nidx]).sum(dim=-1)).mean()
        loss_eik = (g_cat.norm(dim=-1) - 1.0).square().mean()

        # Normal smoothness (curvature regularization) — smoothly bridges missing belly & cage shadows!
        g_b1_u = g_b1 / g_b1.norm(dim=-1, keepdim=True).clamp_min(1e-6)
        g_b2_u = g_b2 / g_b2.norm(dim=-1, keepdim=True).clamp_min(1e-6)
        loss_curv = (g_b1_u - g_b2_u).square().sum(dim=-1).mean()

        # 3. Tight 4-view Visual Hull exterior barrier (3mm fine resolution!)
        oidx = torch.randint(0, len(out_pts_n), (min(4096, len(out_pts_n)),), device=device)
        jitter = (torch.rand(len(oidx), 3, device=device) - 0.5) * (0.003 / scale)
        s_out = net(out_pts_n[oidx] + jitter)
        loss_hull = F.relu(out_lb_norm[oidx] - s_out).square().mean() * 20.0

        # 4. Shielded metric depth free-space carving
        if len(free_pts_n) > 0:
            fidx = torch.randint(0, len(free_pts_n), (min(2560, len(free_pts_n)),), device=device)
            s_free = net(free_pts_n[fidx])
            loss_free = F.relu(free_lb_norm[fidx] - s_free).square().mean() * 12.0
        else:
            loss_free = 0.0

        # 5. 4-view foreground ray silhouette support (keeps ankles, webbed feet, beak & belly solid!)
        ridx = torch.randint(0, len(ray_pts_n), (min(448, len(ray_pts_n)),), device=device)
        rp = ray_pts_n[ridx]
        r_s = net(rp.reshape(-1, 3)).view(len(ridx), -1)
        loss_sil = F.relu(r_s.min(dim=1).values + 0.0015 / scale).square().mean() * 12.0

        loss = (
            26.0 * loss_surf
            + 0.08 * loss_norm
            + 0.08 * loss_eik
            + 0.025 * loss_curv
            + loss_hull
            + loss_free
            + loss_sil
        )
        loss.backward()
        optimizer.step()
        scheduler.step()

    # Evaluate continuous Neural SDF on fine 3mm grid
    q_n = (all_v_w.reshape(-1, 3) - center_t) / scale
    vals = []
    with torch.no_grad():
        for start in range(0, len(q_n), 250_000):
            vals.append(net(q_n[start:start + 250_000]) * scale)
    sdf_np = torch.cat(vals, dim=0).view(shape).cpu().numpy()

    mesh, _ = make_watertight_from_sdf(sdf_np, bmin, bmax, smooth_sigma=0.35, taubin_iters=4)
    elapsed = time.time() - t0
    return mesh, elapsed


def render_goose_card(mesh, obs_pts, cameras, surf_samples, out_png: Path, title: str):
    """Render 2x4 QA sheet: Top row = 4-angle shaded 3D mesh; Bottom row = 4-camera silhouette overlays."""
    def to_disp(p):
        q = p - obs_pts.mean(0)
        return np.stack([q[:, 0], q[:, 2], -q[:, 1]], axis=-1)

    o3m = o3d.geometry.TriangleMesh(
        o3d.utility.Vector3dVector(mesh.vertices),
        o3d.utility.Vector3iVector(mesh.faces),
    )
    if len(mesh.faces) > 12000:
        o3m = o3m.simplify_quadric_decimation(12000)
    mp = trimesh.Trimesh(vertices=np.asarray(o3m.vertices), faces=np.asarray(o3m.triangles), process=False)

    v_d = to_disp(mp.vertices)
    tris = v_d[mp.faces]
    lim = np.max(np.abs(v_d)) * 1.12
    e1 = tris[:, 1] - tris[:, 0]
    e2 = tris[:, 2] - tris[:, 0]
    fn = np.cross(e1, e2)
    fn /= np.maximum(np.linalg.norm(fn, axis=-1, keepdims=True), 1e-9)
    light1 = np.array([0.4, -0.5, 0.77]); light1 /= np.linalg.norm(light1)
    light2 = np.array([-0.5, 0.4, 0.5]); light2 /= np.linalg.norm(light2)
    shade = np.clip(0.28 + 0.52 * np.abs(fn @ light1) + 0.22 * np.abs(fn @ light2), 0.15, 1.0)
    cols = shade[:, None] * np.array([0.55, 0.84, 0.68])[None, :]

    views = [
        ("Side", 5, -90),
        ("Front/Side 3/4", 15, -35),
        ("Top-Back", 65, -75),
        ("Belly / Underside", -35, -45),
    ]

    fig = plt.figure(figsize=(18, 9), dpi=130)
    for idx, (lbl, elev, azim) in enumerate(views):
        ax = fig.add_subplot(2, 4, idx + 1, projection="3d")
        poly = Poly3DCollection(tris, facecolors=cols, edgecolors="none", linewidths=0)
        ax.add_collection3d(poly)
        ax.set_xlim(-lim, lim); ax.set_ylim(-lim, lim); ax.set_zlim(-lim, lim)
        ax.view_init(elev=elev, azim=azim); ax.set_axis_off()
        ax.set_title(lbl, fontsize=11)

    # Bottom row: 4-camera silhouette overlap (Green=Both, Red=Mask only, Blue=Mesh only)
    for idx, cam in enumerate(cameras[:4]):
        ax = fig.add_subplot(2, 4, 4 + idx + 1)
        rvec, _ = cv2.Rodrigues(cam["T_cw"][:3, :3])
        uv, _ = cv2.projectPoints(surf_samples, rvec, cam["T_cw"][:3, 3], cam["K_m"], cam["dist"])
        uv = uv.reshape(-1, 2)
        sh, sw = cam["mh"] // 2, cam["mw"] // 2
        gt = cv2.resize(cam["mask_raw"].astype(np.uint8), (sw, sh), interpolation=cv2.INTER_NEAREST) > 0
        pred = np.zeros((sh, sw), dtype=np.uint8)
        u = np.rint(uv[:, 0] * 0.5).astype(int)
        v = np.rint(uv[:, 1] * 0.5).astype(int)
        ok = (u >= 0) & (u < sw) & (v >= 0) & (v < sh)
        pred[v[ok], u[ok]] = 1
        pred = cv2.morphologyEx(pred, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8)) > 0

        # Crop tightly around union mask
        union = gt | pred
        ys, xs = np.where(union)
        if len(ys) > 0:
            y0, y1 = max(0, ys.min() - 15), min(sh, ys.max() + 15)
            x0, x1 = max(0, xs.min() - 15), min(sw, xs.max() + 15)
        else:
            y0, y1, x0, x1 = 0, sh, 0, sw
        canvas = np.ones((y1 - y0, x1 - x0, 3), dtype=np.float32) * 0.96
        gt_c, pr_c = gt[y0:y1, x0:x1], pred[y0:y1, x0:x1]
        canvas[gt_c & pr_c] = [0.22, 0.72, 0.42]   # Green: Match
        canvas[gt_c & ~pr_c] = [0.88, 0.25, 0.25]  # Red: Missed mask
        canvas[~gt_c & pr_c] = [0.25, 0.48, 0.88]  # Blue: Outside mask
        iou = (gt & pred).sum() / max(1, union.sum())
        ax.imshow(canvas)
        ax.set_title(f"Cam {cam['device']} Overlay (IoU={iou*100:.1f}%)", fontsize=10)
        ax.set_axis_off()

    fig.suptitle(title, fontsize=13, y=0.98)
    plt.tight_layout(rect=[0, 0, 1, 0.95])
    plt.savefig(out_png, dpi=130)
    plt.close(fig)


def render_gallery_20(goose_meshes, out_png: Path):
    """Render a crisp 4x5 contact sheet of ALL 20 completed watertight 3D geese (Front/Side 3/4 view)."""
    n = len(goose_meshes)
    cols_n = 5
    rows_n = math.ceil(n / cols_n)
    fig = plt.figure(figsize=(20, 4.2 * rows_n), dpi=130)
    light1 = np.array([0.4, -0.5, 0.77]); light1 /= np.linalg.norm(light1)
    light2 = np.array([-0.5, 0.4, 0.5]); light2 /= np.linalg.norm(light2)

    for i, (gid, mesh, rep) in enumerate(goose_meshes):
        ax = fig.add_subplot(rows_n, cols_n, i + 1, projection="3d")
        o3m = o3d.geometry.TriangleMesh(
            o3d.utility.Vector3dVector(mesh.vertices),
            o3d.utility.Vector3iVector(mesh.faces),
        )
        if len(mesh.faces) > 6000:
            o3m = o3m.simplify_quadric_decimation(6000)
        v = np.asarray(o3m.vertices)
        f = np.asarray(o3m.triangles)
        q = v - v.mean(0)
        v_d = np.stack([q[:, 0], q[:, 2], -q[:, 1]], axis=-1)
        tris = v_d[f]
        lim = np.max(np.abs(v_d)) * 1.12
        fn = np.cross(tris[:, 1] - tris[:, 0], tris[:, 2] - tris[:, 0])
        fn /= np.maximum(np.linalg.norm(fn, axis=-1, keepdims=True), 1e-9)
        shade = np.clip(0.28 + 0.52 * np.abs(fn @ light1) + 0.22 * np.abs(fn @ light2), 0.15, 1.0)
        c = shade[:, None] * np.array([0.55, 0.84, 0.68])[None, :]
        ax.add_collection3d(Poly3DCollection(tris, facecolors=c, edgecolors="none", linewidths=0))
        ax.set_xlim(-lim, lim); ax.set_ylim(-lim, lim); ax.set_zlim(-lim, lim)
        ax.view_init(elev=14, azim=-40)
        ax.set_axis_off()
        wt = "WT" if rep["is_watertight"] else "OPEN"
        ax.set_title(
            f"{gid} ({wt}, {rep['volume_litres']:.1f}L)\nFit={rep['obs_to_mesh_median_mm']:.1f}mm IoU={rep['silhouette_iou_mean']*100:.0f}%",
            fontsize=9.5,
        )

    fig.suptitle("All 20 Geese — Continuous Neural SDF V2 Watertight 3D Completion (Metric World Coordinates)", fontsize=14, y=0.992)
    plt.tight_layout(rect=[0, 0, 1, 0.975])
    plt.savefig(out_png, dpi=130)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--inputs", type=Path, required=True)
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--geese", nargs="+", default=None, help="Specific geese or omit for all in inputs")
    ap.add_argument("--withhold-report", type=Path, default=None)
    ap.add_argument("--steps", type=int, default=1500)
    ap.add_argument("--voxel-mm", type=float, default=3.0)
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)

    geese = args.geese if args.geese else sorted([p.name for p in args.inputs.iterdir() if p.is_dir() and p.name.startswith("goose_")])
    withhold_spheres = None
    if args.withhold_report is not None:
        wr = json.loads(args.withhold_report.read_text())
        withhold_spheres = [(c, float(wr["radius_metres"])) for c in wr["withheld_world_centers"]]

    summary = []
    gallery_items = []

    for idx, g in enumerate(geese):
        g_in = args.inputs / g
        g_out = args.output / g
        g_out.mkdir(parents=True, exist_ok=True)
        t_start = time.time()

        cameras, obs_pts, obs_norms, norm_valid, _, withheld_gt = load_goose_cameras(
            g_in, withhold_spheres=withhold_spheres
        )
        mesh, opt_sec = reconstruct_neural_sdf_v2(
            cameras, obs_pts, obs_norms, norm_valid,
            voxel_size=args.voxel_mm * 0.001, steps=args.steps, device=args.device
        )
        rep, surf_samples = evaluate_mesh(mesh, cameras, obs_pts, withheld_gt=withheld_gt)
        rep["goose_id"] = g
        rep["clean_observed_points"] = int(len(obs_pts))
        rep["opt_seconds"] = round(opt_sec, 2)
        rep["total_seconds"] = round(time.time() - t_start, 2)

        # Save completed mesh, dense completed surface, clean observed, and merged (immutable obs + fill >5mm)
        mesh.export(g_out / "completed_mesh.obj")
        o3d.io.write_point_cloud(
            str(g_out / "completed_surface_50k.ply"),
            o3d.geometry.PointCloud(o3d.utility.Vector3dVector(surf_samples[:50000])),
        )
        pcd_obs = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(obs_pts))
        o3d.io.write_point_cloud(str(g_out / "observed_clean.ply"), pcd_obs)

        pcd_surf = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(surf_samples[:50000]))
        d_s2o = np.asarray(pcd_surf.compute_point_cloud_distance(pcd_obs))
        fill_pts = surf_samples[:50000][d_s2o > 0.005]  # new completed points >5mm from observed
        merged_pts = np.concatenate([obs_pts, fill_pts], axis=0)
        # Color-code merged cloud: observed=blue-gray, newly completed fill=warm orange for easy MeshLab/CloudCompare inspection!
        merged_cols = np.concatenate([
            np.tile([0.35, 0.55, 0.78], (len(obs_pts), 1)),
            np.tile([0.95, 0.55, 0.25], (len(fill_pts), 1)),
        ], axis=0)
        pcd_merged = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(merged_pts))
        pcd_merged.colors = o3d.utility.Vector3dVector(merged_cols)
        o3d.io.write_point_cloud(str(g_out / "merged_observed_plus_completed.ply"), pcd_merged)
        rep["new_fill_points_gt5mm"] = int(len(fill_pts))

        (g_out / "report.json").write_text(json.dumps(rep, indent=2))
        title = (
            f"{g} | Neural SDF V2 | Watertight={rep['is_watertight']} | Vol={rep['volume_litres']:.2f}L | "
            f"ObsFit med={rep['obs_to_mesh_median_mm']:.1f}mm (p90={rep['obs_to_mesh_p90_mm']:.1f}mm) | "
            f"4-View IoU={rep['silhouette_iou_mean']*100:.1f}% | {opt_sec:.1f}s"
        )
        render_goose_card(mesh, obs_pts, cameras, surf_samples, g_out / "renders_and_overlays.png", title)

        extra = ""
        if "withheld_hole_eval" in rep:
            wh = rep["withheld_hole_eval"]
            extra = (f" | WH_hit={wh['ray_hit_fraction']*100:.1f}% "
                     f"WH_ray_med={wh['ray_median_3d_mm']:.2f}mm WH_ray_mae={wh['ray_mae_3d_mm']:.2f}mm "
                     f"WH_surf_med={wh['nearest_surface_median_mm']:.2f}mm WH_surf_mae={wh['nearest_surface_mae_mm']:.2f}mm")
        print(f"[{idx+1:2d}/{len(geese)}] {g}: WT={rep['is_watertight']} vol={rep['volume_litres']:.2f}L "
              f"obs_med={rep['obs_to_mesh_median_mm']:.2f}mm obs_mean={rep['obs_to_mesh_mean_mm']:.2f}mm "
              f"IoU={rep['silhouette_iou_mean']*100:.1f}% sec={opt_sec:.1f}s{extra}", flush=True)
        summary.append(rep)
        gallery_items.append((g, mesh, rep))

    (args.output / "suite_summary.json").write_text(json.dumps(summary, indent=2))
    if len(gallery_items) >= 4:
        render_gallery_20(gallery_items, args.output / "gallery_all20.png")


if __name__ == "__main__":
    main()
