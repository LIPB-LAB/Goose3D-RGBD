#!/usr/bin/env python3
"""Batch Neural SDF V2 completion for an input capture archive."""
import argparse
import json
import time
import traceback
from pathlib import Path

import numpy as np
import open3d as o3d
import torch

from batch_complete_dev415 import load_goose_cameras_robust, reconstruct_fast_neural_sdf_v2
from reconstruct_goose_sdf import evaluate_mesh

torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True
torch.set_float32_matmul_precision("high")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--inputs", type=Path, required=True)
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--shard-idx", type=int, default=0)
    ap.add_argument("--num-shards", type=int, default=1)
    ap.add_argument("--steps", type=int, default=950)
    args = ap.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)

    manifest = json.loads((args.inputs / "manifest.json").read_text())
    rows = manifest["rows"]
    my_rows = [r for i, r in enumerate(rows) if i % args.num_shards == args.shard_idx]
    print(f"[Shard {args.shard_idx}/{args.num_shards}] Processing {len(my_rows)} captures -> {args.output}", flush=True)

    t_all = time.time()
    done_cnt = 0
    for row in my_rows:
        cap = row["capture"]
        g_in = args.inputs / cap
        fusion_dir = args.output / cap / "fusion"
        fusion_dir.mkdir(parents=True, exist_ok=True)

        rep_path = fusion_dir / "completion_report.json"
        raw_ply = fusion_dir / "goose_masked_raw_ba.ply"
        clean_ply = fusion_dir / "goose_masked_clean_ba.ply"

        if rep_path.exists() and raw_ply.exists() and clean_ply.exists():
            done_cnt += 1
            continue

        try:
            t0 = time.time()
            cameras, obs_pts, obs_norms, norm_valid = load_goose_cameras_robust(g_in)
            mesh, extra_phys, opt_sec = reconstruct_fast_neural_sdf_v2(
                cameras, obs_pts, obs_norms, norm_valid, voxel_size=0.003, steps=args.steps, device="cuda"
            )
            rep, _ = evaluate_mesh(mesh, cameras, obs_pts)
            rep.update(extra_phys)
            rep["goose_id"] = row["goose_id"]
            rep["capture"] = cap
            rep["period"] = row["period"]
            rep["clean_observed_points"] = int(len(obs_pts))
            rep["opt_seconds"] = round(opt_sec, 2)

            # Save watertight mesh
            mesh.export(fusion_dir / "completed_mesh.obj")

            # Sample clean uniform 16k cloud (-> goose_masked_clean_ba.ply)
            o3m = o3d.geometry.TriangleMesh(
                o3d.utility.Vector3dVector(mesh.vertices),
                o3d.utility.Vector3iVector(mesh.faces),
            )
            o3m.compute_vertex_normals()
            pcd_dense = o3m.sample_points_uniformly(number_of_points=80000)
            pcd_4mm = pcd_dense.voxel_down_sample(voxel_size=0.004)
            pcd_16k = o3m.sample_points_poisson_disk(number_of_points=16384, init_factor=3)
            o3d.io.write_point_cloud(str(clean_ply), pcd_16k)

            # Merged 4mm cloud: observed + newly filled (>5mm from obs) (-> goose_masked_raw_ba.ply)
            obs_pcd = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(obs_pts))
            obs_4mm = obs_pcd.voxel_down_sample(voxel_size=0.004)
            d_to_obs = np.asarray(pcd_4mm.compute_point_cloud_distance(obs_pcd))
            fill_pts = np.asarray(pcd_4mm.points)[d_to_obs > 0.005]
            merged_pts = np.concatenate([np.asarray(obs_4mm.points), fill_pts], axis=0)
            pcd_merged = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(merged_pts))
            o3d.io.write_point_cloud(str(raw_ply), pcd_merged)

            rep["merged_raw_points"] = int(len(merged_pts))
            rep["uniform_clean_points"] = int(len(pcd_16k.points))
            rep["fill_fraction_4mm"] = float(len(fill_pts) / max(1, len(merged_pts)))
            rep["total_seconds"] = round(time.time() - t0, 2)
            rep_path.write_text(json.dumps(rep, indent=2))

            done_cnt += 1
            if done_cnt <= 3 or done_cnt % 15 == 0 or done_cnt == len(my_rows):
                rate = done_cnt / max(1e-3, time.time() - t_all)
                eta_m = (len(my_rows) - done_cnt) / max(1e-3, rate) / 60.0
                print(
                    f"[S{args.shard_idx} {done_cnt:3d}/{len(my_rows)}] {cap} ({row['goose_id']}): "
                    f"WT={rep['is_watertight']} vol={rep['volume_litres']:.2f}L torso={rep['torso_volume_litres']:.2f}L "
                    f"med={rep['obs_to_mesh_median_mm']:.1f}mm IoU={rep['silhouette_iou_mean']*100:.0f}% "
                    f"({rep['total_seconds']:.1f}s, ETA {eta_m:.1f}m)",
                    flush=True,
                )
        except Exception as exc:
            err = dict(capture=cap, goose_id=row["goose_id"], error=str(exc), traceback=traceback.format_exc())
            (fusion_dir / "completion_error.json").write_text(json.dumps(err, indent=2))
            print(f"[S{args.shard_idx} ERR] {cap}: {exc}", flush=True)

    print(f"[Shard {args.shard_idx}/{args.num_shards}] DONE {done_cnt}/{len(my_rows)} in {(time.time()-t_all)/60:.1f}m", flush=True)


if __name__ == "__main__":
    main()
