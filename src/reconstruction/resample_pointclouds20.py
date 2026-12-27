#!/usr/bin/env python3
"""Resample all 20 completed watertight Neural SDF V2 meshes into clean uniform point clouds."""
import json
from pathlib import Path
import numpy as np
import open3d as o3d
import trimesh
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import argparse
import os
_ap = argparse.ArgumentParser(description="Post-process completed Neural SDF V2 meshes")
_ap.add_argument("--base", type=Path, default=Path(os.environ.get("GOOSE3D_SDF_DIR", "./neural_sdf_v2_all20")))
_args, _ = _ap.parse_known_args()
base = _args.base
geese = sorted([p.name for p in base.iterdir() if p.is_dir() and p.name.startswith("goose_")])
print(f"Resampling {len(geese)} completed geese to clean uniform point clouds...", flush=True)

pc_items = []
for g in geese:
    gd = base / g
    mesh = trimesh.load(gd / "completed_mesh.obj", force="mesh")
    trimesh.smoothing.filter_taubin(mesh, lamb=0.45, nu=-0.47, iterations=18)
    trimesh.repair.fix_normals(mesh)

    o3m = o3d.geometry.TriangleMesh(
        o3d.utility.Vector3dVector(mesh.vertices),
        o3d.utility.Vector3iVector(mesh.faces),
    )
    o3m.compute_vertex_normals()

    pcd_dense = o3m.sample_points_uniformly(number_of_points=120000)
    pcd_4mm = pcd_dense.voxel_down_sample(voxel_size=0.004)
    o3d.io.write_point_cloud(str(gd / "completed_uniform_4mm.ply"), pcd_4mm)

    pcd_16k = o3m.sample_points_poisson_disk(number_of_points=16384, init_factor=4)
    o3d.io.write_point_cloud(str(gd / "completed_uniform_16k.ply"), pcd_16k)

    obs_pcd = o3d.io.read_point_cloud(str(gd / "observed_clean.ply"))
    obs_pts = np.asarray(obs_pcd.points)
    obs_4mm = obs_pcd.voxel_down_sample(voxel_size=0.004)
    obs_4mm_pts = np.asarray(obs_4mm.points)
    u4_pts = np.asarray(pcd_4mm.points)
    d_to_obs = np.asarray(pcd_4mm.compute_point_cloud_distance(obs_pcd))
    fill_pts = u4_pts[d_to_obs > 0.005]
    merged_4mm_pts = np.concatenate([obs_4mm_pts, fill_pts], axis=0)
    merged_cols = np.concatenate([
        np.tile([0.22, 0.48, 0.78], (len(obs_4mm_pts), 1)),
        np.tile([0.95, 0.45, 0.15], (len(fill_pts), 1)),
    ], axis=0)
    pcd_m4 = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(merged_4mm_pts))
    pcd_m4.colors = o3d.utility.Vector3dVector(merged_cols)
    o3d.io.write_point_cloud(str(gd / "completed_merged_4mm.ply"), pcd_m4)

    rep = json.loads((gd / "report.json").read_text())
    fill_frac = float(len(fill_pts) / max(1, len(merged_4mm_pts)))
    rep["uniform_4mm_points"] = int(len(u4_pts))
    rep["uniform_16k_points"] = int(len(pcd_16k.points))
    rep["merged_4mm_obs_points"] = int(len(obs_4mm_pts))
    rep["merged_4mm_fill_points"] = int(len(fill_pts))
    rep["fill_fraction_4mm"] = fill_frac
    (gd / "report.json").write_text(json.dumps(rep, indent=2))
    pc_items.append((g, obs_pts, np.asarray(pcd_16k.points), fill_pts, rep))
    print(f"  {g}: uniform_4mm={len(u4_pts):5d}, uniform_16k=16384, fill_4mm={len(fill_pts):4d} ({fill_frac*100:.1f}% new)", flush=True)


def to_disp(p, c):
    q = p - c
    return np.stack([q[:, 0], q[:, 2], -q[:, 1]], axis=-1)


views = [("Side", 5, -90), ("Front/Side 3/4", 15, -35), ("Top-Back", 65, -75), ("Belly / Underside", -35, -45)]
for g, obs_pts, u16_pts, fill_pts, rep in pc_items:
    if g not in __import__('os').environ.get('PREVIEW_IDS','').split(','):
        continue
    c = u16_pts.mean(0)
    obs_d = to_disp(obs_pts, c)
    u16_d = to_disp(u16_pts, c)
    fill_d = to_disp(fill_pts, c)
    lim = np.max(np.abs(u16_d)) * 1.10

    fig = plt.figure(figsize=(18, 12), dpi=130)
    rows_data = [
        ("Original Clean Observed Cloud", "obs"),
        ("Completed Uniform 16k Cloud (Ours)", "u16"),
        ("Merged: Observed (Blue) + Filled (Orange)", "merged"),
    ]
    for r_idx, (r_lbl, mode) in enumerate(rows_data):
        for c_idx, (v_lbl, elev, azim) in enumerate(views):
            ax = fig.add_subplot(3, 4, r_idx * 4 + c_idx + 1, projection="3d")
            if mode == "obs":
                sub = obs_d[::max(1, len(obs_d) // 10000)]
                ax.scatter(sub[:, 0], sub[:, 1], sub[:, 2], s=1.0, c=sub[:, 2], cmap="viridis", alpha=0.75, depthshade=True)
            elif mode == "u16":
                sub = u16_d[::max(1, len(u16_d) // 12000)]
                ax.scatter(sub[:, 0], sub[:, 1], sub[:, 2], s=1.1, c=sub[:, 2], cmap="viridis", alpha=0.80, depthshade=True)
            else:
                sub_o = obs_d[::max(1, len(obs_d) // 8000)]
                ax.scatter(sub_o[:, 0], sub_o[:, 1], sub_o[:, 2], s=0.9, c="#3878c8", alpha=0.50)
                if len(fill_d) > 0:
                    ax.scatter(fill_d[:, 0], fill_d[:, 1], fill_d[:, 2], s=1.8, c="#f26b1d", alpha=0.92)
            ax.set_xlim(-lim, lim); ax.set_ylim(-lim, lim); ax.set_zlim(-lim, lim)
            ax.view_init(elev=elev, azim=azim); ax.set_axis_off()
            if r_idx == 0:
                ax.set_title(v_lbl, fontsize=11)
            if c_idx == 0:
                ax.text2D(-0.06, 0.5, r_lbl, transform=ax.transAxes, fontsize=10.5, va="center", ha="right", rotation=90)
    med = rep["obs_to_mesh_median_mm"]
    iou = rep["silhouette_iou_mean"] * 100.0
    ff = rep["fill_fraction_4mm"] * 100.0
    fig.suptitle(
        f"{g} Point Cloud Completion | ObsFit med={med:.1f}mm | 4-View IoU={iou:.1f}% | New Fill={ff:.1f}% ({len(fill_pts)} pts @ 4mm)",
        fontsize=13, y=0.98,
    )
    plt.tight_layout(rect=[0.03, 0, 1, 0.96])
    plt.savefig(base / g / "pointcloud_before_after.png", dpi=130)
    plt.close(fig)

fig = plt.figure(figsize=(20, 16.5), dpi=130)
for i, (g, obs_pts, u16_pts, fill_pts, rep) in enumerate(pc_items):
    ax = fig.add_subplot(4, 5, i + 1, projection="3d")
    c = u16_pts.mean(0)
    u16_d = to_disp(u16_pts, c)
    lim = np.max(np.abs(u16_d)) * 1.12
    sub = u16_d[::2]
    ax.scatter(sub[:, 0], sub[:, 1], sub[:, 2], s=0.9, c=sub[:, 2], cmap="viridis", alpha=0.82, depthshade=True)
    ax.set_xlim(-lim, lim); ax.set_ylim(-lim, lim); ax.set_zlim(-lim, lim)
    ax.view_init(elev=14, azim=-40); ax.set_axis_off()
    med = rep["obs_to_mesh_median_mm"]
    iou = rep["silhouette_iou_mean"] * 100.0
    ff = rep["fill_fraction_4mm"] * 100.0
    ax.set_title(f"{g} (16k pts, +{ff:.0f}% fill)\nFit={med:.1f}mm IoU={iou:.0f}%", fontsize=9.5)

fig.suptitle("All 20 Geese — Uniform 16k Completed Point Clouds (Neural SDF V2 Resampled, Metric World Coords)", fontsize=14, y=0.992)
plt.tight_layout(rect=[0, 0, 1, 0.975])
plt.savefig(base / "gallery_pointclouds_all20.png", dpi=130)
plt.close(fig)
print("Done!", flush=True)
