#!/usr/bin/env python3
"""
Head-to-head comparison of 3 distinct 3D goose completion paradigms on the EXACT same
4-camera metric inputs and controlled 3x35mm withheld-hole benchmark:

  Method A (Traditional):  Camera-Oriented Screened Poisson + 4-View Visual Hull Trimming
  Method B (Volumetric):   GPU Sculpted 3D Voxel SDF V3 (Observed-Point Shield + Exact Watertight)
  Method C (Neural):       GPU Continuous Neural Implicit SDF (IGR/MLP with Fourier Features + 4-View Geometry)
"""
import argparse
import json
import math
import time
from pathlib import Path

import cv2
import numpy as np
import open3d as o3d
import torch
import torch.nn as nn
import torch.nn.functional as F
import trimesh
from scipy.ndimage import binary_dilation, binary_fill_holes, distance_transform_edt, gaussian_filter, label as cc_label
from skimage.measure import marching_cubes

from reconstruct_goose_sdf import (
    evaluate_mesh,
    load_goose_cameras,
    project_torch,
    sample_fg_rays_gpu,
    sample_sdf_and_grad,
    world_to_grid_norm,
)


def make_watertight_from_sdf(sdf_np, bmin, bmax, smooth_sigma=0.8, taubin_iters=10, fix_edt_bias=True):
    """
    Clean interior bubbles, preserve exact zero-crossing (no inward shrinkage!),
    extract watertight Marching Cubes mesh, and apply topology-preserving Taubin smoothing.
    """
    spacing = (bmax - bmin) / (np.array(sdf_np.shape) - 1)
    h_avg = float(np.mean(spacing))

    occ = sdf_np <= 0.0
    # Keep largest connected component + any part >= 0.8% volume (keeps feet if barely pinched)
    labeled, n_cc = cc_label(occ)
    if n_cc > 1:
        sizes = np.bincount(labeled.ravel())
        sizes[0] = 0
        max_sz = sizes.max()
        keep_ids = np.where(sizes >= max(40, int(0.008 * max_sz)))[0]
        occ = np.isin(labeled, keep_ids)

    occ_filled = binary_fill_holes(occ)
    # Only flip voxels that were truly enclosed interior cavities (>0 inside occ_filled)
    # Keep the exact original sub-voxel SDF everywhere near the outer boundary!
    dist_out = distance_transform_edt(~occ_filled, sampling=spacing).astype(np.float32)
    dist_in = distance_transform_edt(occ_filled, sampling=spacing).astype(np.float32)
    # Half-voxel shift correction: EDT has dist_out=h on first exterior voxel and dist_in=h on first interior voxel,
    # so (dist_out - dist_in) puts 0 halfway if shifted by +0.5*h on interior vs exterior:
    # Actually at boundary voxel (occ=True), dist_out=0, dist_in=h -> val=-h; neighbor (occ=False), dist_out=h, dist_in=0 -> val=+h.
    # Zero crossing is ALREADY exactly midway between them! No bias, just keep original sdf_np near boundary!
    sdf_solid = dist_out - dist_in
    # Where occ_filled is True and sdf_np > 0 (internal bubble!), replace with negative sdf_solid
    # Where occ_filled is False and sdf_np < 0 (removed floater!), replace with positive sdf_solid
    sdf_fixed = np.where(occ_filled & (sdf_np > 0), -np.maximum(np.abs(sdf_np), dist_in), sdf_np)
    sdf_fixed = np.where((~occ_filled) & (sdf_np <= 0), np.maximum(np.abs(sdf_np), dist_out), sdf_fixed)
    if smooth_sigma > 0:
        sdf_fixed = gaussian_filter(sdf_fixed, sigma=smooth_sigma)

    vol = np.pad(sdf_fixed, 2, mode="constant", constant_values=0.05)
    verts, faces, _, _ = marching_cubes(vol, level=0.0, spacing=tuple(spacing))
    verts = verts - 2.0 * spacing + bmin

    mesh = trimesh.Trimesh(vertices=verts, faces=faces, process=True)
    # Keep components >= 0.8% of main face count
    parts = mesh.split(only_watertight=False)
    if len(parts) > 1:
        parts.sort(key=lambda m: len(m.faces), reverse=True)
        main_f = len(parts[0].faces)
        kept = [p for p in parts if len(p.faces) >= max(150, int(0.008 * main_f))]
        mesh = trimesh.util.concatenate(kept)

    if taubin_iters > 0:
        trimesh.smoothing.filter_taubin(mesh, lamb=0.45, nu=-0.47, iterations=taubin_iters)
    trimesh.repair.fix_normals(mesh)
    return mesh, sdf_fixed


def build_hull_and_shielded_freespace_gpu(cameras, obs_pts_np, bmin, bmax, shape, device):
    """
    Like build_visual_hull_and_freespace_gpu, PLUS an Observed-Point Protection Shield:
    voxels within 14mm of ANY clean measured 3D point are PROTECTED from free-space carving
    (so one camera can never chop off a thin leg/ankle/foot directly measured by another camera!).
    """
    Nx, Ny, Nz = shape
    xs = torch.linspace(bmin[0], bmax[0], Nx, device=device, dtype=torch.float32)
    ys = torch.linspace(bmin[1], bmax[1], Ny, device=device, dtype=torch.float32)
    zs = torch.linspace(bmin[2], bmax[2], Nz, device=device, dtype=torch.float32)
    gx, gy, gz = torch.meshgrid(xs, ys, zs, indexing="ij")
    grid_pts = torch.stack([gx, gy, gz], dim=-1).reshape(-1, 3)

    # Compute distance to nearest clean observed point on CPU via fast voxelized EDT!
    spacing = (bmax - bmin) / (np.array(shape) - 1)
    obs_occ = np.zeros(shape, dtype=bool)
    ijk = np.rint((obs_pts_np - bmin) / spacing).astype(int)
    valid_ijk = np.all((ijk >= 0) & (ijk < np.array(shape)), axis=1)
    ijk = ijk[valid_ijk]
    obs_occ[ijk[:, 0], ijk[:, 1], ijk[:, 2]] = True
    dist_to_obs = distance_transform_edt(~obs_occ, sampling=spacing).astype(np.float32)
    shield_mask = torch.tensor(dist_to_obs < 0.014, device=device, dtype=torch.bool).view(-1)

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
                front_gap = z_obs - zd
                # Protected by Observed-Point Shield!
                is_free = in_d & (~shield_mask[start:end]) & (z_obs > 0.25) & (front_gap > 0.016) & (front_gap < 0.25)
                lb = torch.where(is_free, (front_gap - 0.014).clamp(0.0, 0.05), torch.zeros_like(front_gap))
                freespace_lb[start:end] = torch.maximum(freespace_lb[start:end], lb)

    sdf_hull = torch.where(in_any_cam, sdf_hull, torch.full_like(sdf_hull, 0.1))
    return sdf_hull.view(Nx, Ny, Nz), freespace_lb.view(Nx, Ny, Nz), torch.tensor(dist_to_obs, device=device)


# ==============================================================================
# METHOD A: Traditional Camera-Oriented Screened Poisson + Visual Hull Carving
# ==============================================================================
def run_poisson_vh(cameras, obs_pts, obs_norms, norm_valid, voxel_size=0.003, device="cuda"):
    t0 = time.time()
    bmin = obs_pts.min(0) - 0.055
    bmax = obs_pts.max(0) + 0.055
    ext = bmax - bmin
    shape = tuple(int(np.clip(np.ceil(e / voxel_size) + 1, 48, 260)) for e in ext)

    # Use clean points with exact camera-oriented outward normals
    # For points without valid grid normal, estimate via KDTree and align to nearest valid grid normal!
    pcd = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(obs_pts))
    pts_use = obs_pts[norm_valid]
    norms_use = obs_norms[norm_valid]
    pcd_n = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(pts_use))
    pcd_n.normals = o3d.utility.Vector3dVector(norms_use)

    # Screened Poisson Surface Reconstruction
    mesh_o3d, densities = o3d.geometry.TriangleMesh.create_from_point_cloud_poisson(
        pcd_n, depth=9, width=0, scale=1.12, linear_fit=False
    )
    # Trim very low density Poisson extrapolation far from points
    dens = np.asarray(densities)
    mesh_o3d.remove_vertices_by_mask(dens < np.quantile(dens, 0.015))

    # Convert Poisson mesh to signed distance on voxel grid via Open3D RaycastingScene
    t_mesh = o3d.t.geometry.TriangleMesh.from_legacy(mesh_o3d)
    scene = o3d.t.geometry.RaycastingScene()
    scene.add_triangles(t_mesh)

    xs = np.linspace(bmin[0], bmax[0], shape[0], dtype=np.float32)
    ys = np.linspace(bmin[1], bmax[1], shape[1], dtype=np.float32)
    zs = np.linspace(bmin[2], bmax[2], shape[2], dtype=np.float32)
    gx, gy, gz = np.meshgrid(xs, ys, zs, indexing="ij")
    q_pts = np.stack([gx, gy, gz], axis=-1).reshape(-1, 3)

    sdf_poisson = scene.compute_signed_distance(o3d.core.Tensor(q_pts)).numpy().reshape(shape)
    sdf_hull, _, _ = build_hull_and_shielded_freespace_gpu(cameras, obs_pts, bmin, bmax, shape, device)
    sdf_hull_np = sdf_hull.detach().cpu().numpy()

    # Combine: intersect smooth Poisson solid with 4-view Visual Hull (+3mm tolerance so mask doesn't clip feet)
    sdf_comb = np.maximum(sdf_poisson, sdf_hull_np - 0.003)
    mesh, _ = make_watertight_from_sdf(sdf_comb, bmin, bmax, smooth_sigma=0.6, taubin_iters=6)
    elapsed = time.time() - t0
    return mesh, elapsed


# ==============================================================================
# METHOD B: GPU Sculpted 3D Voxel SDF V3 (with Observed-Point Shield)
# ==============================================================================
def run_voxel_sdf_v3(cameras, obs_pts, obs_norms, norm_valid, voxel_size=0.003, device="cuda"):
    t0 = time.time()
    bmin = obs_pts.min(0) - 0.055
    bmax = obs_pts.max(0) + 0.055
    ext = bmax - bmin
    fine_shape = tuple(int(np.clip(np.ceil(e / voxel_size) + 1, 48, 260)) for e in ext)
    coarse_shape = tuple(max(32, s // 2) for s in fine_shape)

    bmin_t = torch.tensor(bmin, device=device, dtype=torch.float32)
    bmax_t = torch.tensor(bmax, device=device, dtype=torch.float32)
    pts_t = torch.tensor(obs_pts, device=device, dtype=torch.float32)
    norms_t = torch.tensor(obs_norms, device=device, dtype=torch.float32)
    nv_mask = torch.tensor(norm_valid, device=device, dtype=torch.bool)
    nv_pts, nv_norms = pts_t[nv_mask], norms_t[nv_mask]

    ray_pts = sample_fg_rays_gpu(cameras, bmin, bmax, n_rays_per_cam=3000, n_samples=48, device=device)

    sdf_grid = None
    stages = [
        ("coarse", coarse_shape, 180, 0.0035, 0.08),
        ("fine", fine_shape, 220, 0.0015, 0.06),
    ]

    for stage_name, shape, n_steps, lr, lap_w in stages:
        sdf_hull, freespace_lb, _ = build_hull_and_shielded_freespace_gpu(
            cameras, obs_pts, bmin, bmax, shape, device
        )
        init_field = torch.maximum(sdf_hull, freespace_lb).clamp(-0.08, 0.08)
        if sdf_grid is None:
            sdf_grid = init_field[None, None].clone().detach().requires_grad_(True)
        else:
            up = F.interpolate(sdf_grid.detach(), size=shape, mode="trilinear", align_corners=True)
            up = torch.maximum(up, (sdf_hull - 0.003)[None, None])
            sdf_grid = up.clone().detach().requires_grad_(True)

        active = sdf_hull < 0.045
        hx = float((bmax[0] - bmin[0]) / (shape[0] - 1))
        hy = float((bmax[1] - bmin[1]) / (shape[1] - 1))
        hz = float((bmax[2] - bmin[2]) / (shape[2] - 1))
        h_avg = (hx + hy + hz) / 3.0

        optimizer = torch.optim.Adam([sdf_grid], lr=lr)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=n_steps, eta_min=lr * 0.1)

        for _ in range(n_steps):
            optimizer.zero_grad(set_to_none=True)
            g = sdf_grid[0, 0]

            idx = torch.randint(0, len(pts_t), (min(12000, len(pts_t)),), device=device)
            gn = world_to_grid_norm(pts_t[idx], bmin_t, bmax_t).view(1, -1, 1, 1, 3)
            s_obs = F.grid_sample(sdf_grid, gn, mode="bilinear", padding_mode="border", align_corners=True).view(-1)
            loss_surf = F.smooth_l1_loss(s_obs, torch.zeros_like(s_obs), beta=0.006)

            nidx = torch.randint(0, len(nv_pts), (min(4096, len(nv_pts)),), device=device)
            _, grad_n = sample_sdf_and_grad(sdf_grid, nv_pts[nidx], bmin_t, bmax_t, eps=h_avg)
            grad_unit = grad_n / grad_n.norm(dim=-1, keepdim=True).clamp_min(1e-6)
            loss_norm = (1.0 - (grad_unit * nv_norms[nidx]).sum(dim=-1)).mean()

            # Allow +2mm mask tolerance so boundary silhouettes are crisp without inward shrinkage
            outside_mask = sdf_hull > 0.003
            loss_hull = F.relu((sdf_hull[outside_mask] - 0.002) - g[outside_mask]).square().mean() * 25.0

            free_mask = freespace_lb > 0.002
            loss_free = F.relu(freespace_lb[free_mask] - g[free_mask]).square().mean() * 12.0 if free_mask.any() else 0.0

            ridx = torch.randint(0, len(ray_pts), (min(1536, len(ray_pts)),), device=device)
            rp = ray_pts[ridx]
            rgn = world_to_grid_norm(rp, bmin_t, bmax_t).view(1, -1, 1, 1, 3)
            r_sdf = F.grid_sample(sdf_grid, rgn, mode="bilinear", padding_mode="border", align_corners=True).view(len(ridx), -1)
            loss_sil = F.relu(r_sdf.min(dim=1).values + 0.002).square().mean() * 18.0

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

            loss = 22.0 * loss_surf + 0.04 * loss_norm + loss_hull + loss_free + loss_sil + 0.05 * loss_eik + lap_w * loss_lap
            loss.backward()
            optimizer.step()
            scheduler.step()

    sdf_raw = sdf_grid[0, 0].detach().cpu().numpy()
    mesh, _ = make_watertight_from_sdf(sdf_raw, bmin, bmax, smooth_sigma=0.85, taubin_iters=8)
    elapsed = time.time() - t0
    return mesh, elapsed


# ==============================================================================
# METHOD C: Learning-Based Continuous Neural Implicit SDF (IGR/NeuS-style MLP)
# ==============================================================================
class NeuralSDF(nn.Module):
    def __init__(self, n_freqs=6, hidden=256, n_layers=6):
        super().__init__()
        self.n_freqs = n_freqs
        in_dim = 3 + 6 * n_freqs
        self.skip = n_layers // 2
        layers = []
        for i in range(n_layers):
            d_in = in_dim if i == 0 else (hidden + in_dim if i == self.skip else hidden)
            d_out = 1 if i == n_layers - 1 else hidden
            lin = nn.Linear(d_in, d_out)
            # Geometric sphere initialization (Atzmon & Lipman / Gropp et al. IGR)
            if i == n_layers - 1:
                nn.init.normal_(lin.weight, mean=math.sqrt(math.pi) / math.sqrt(d_in), std=1e-4)
                nn.init.constant_(lin.bias, -0.5)
            elif i == 0:
                nn.init.constant_(lin.bias, 0.0)
                nn.init.constant_(lin.weight[:, 3:], 0.0)
                nn.init.normal_(lin.weight[:, :3], 0.0, math.sqrt(2.0 / d_out))
            else:
                nn.init.constant_(lin.bias, 0.0)
                nn.init.normal_(lin.weight, 0.0, math.sqrt(2.0 / d_out))
                if i == self.skip:
                    nn.init.constant_(lin.weight[:, hidden + 3:], 0.0)
            layers.append(lin)
        self.layers = nn.ModuleList(layers)
        self.act = nn.Softplus(beta=50.0)

    def encode(self, x):
        feats = [x]
        for k in range(self.n_freqs):
            freq = (2.0 ** k) * math.pi
            feats.append(torch.sin(freq * x))
            feats.append(torch.cos(freq * x))
        return torch.cat(feats, dim=-1)

    def forward(self, x):
        h0 = self.encode(x)
        h = h0
        for i, lin in enumerate(self.layers):
            if i == self.skip:
                h = torch.cat([h, h0], dim=-1)
            h = lin(h)
            if i < len(self.layers) - 1:
                h = self.act(h)
        return h.squeeze(-1)


def run_neural_sdf(cameras, obs_pts, obs_norms, norm_valid, voxel_size=0.003, steps=1200, device="cuda"):
    t0 = time.time()
    bmin = obs_pts.min(0) - 0.055
    bmax = obs_pts.max(0) + 0.055
    center = 0.5 * (bmin + bmax)
    scale = 0.5 * float(np.max(bmax - bmin))

    ext = bmax - bmin
    shape = tuple(int(np.clip(np.ceil(e / voxel_size) + 1, 48, 240)) for e in ext)

    # Precompute coarse Visual Hull + Shielded Free-Space reference grid for fast neural supervision!
    coarse_shape = tuple(max(40, s // 2) for s in shape)
    sdf_hull_c, freespace_c, _ = build_hull_and_shielded_freespace_gpu(
        cameras, obs_pts, bmin, bmax, coarse_shape, device
    )
    # Build coordinates of outside-hull and free-space voxels for direct sampling
    xs_c = torch.linspace(bmin[0], bmax[0], coarse_shape[0], device=device)
    ys_c = torch.linspace(bmin[1], bmax[1], coarse_shape[1], device=device)
    zs_c = torch.linspace(bmin[2], bmax[2], coarse_shape[2], device=device)
    gxc, gyc, gzc = torch.meshgrid(xs_c, ys_c, zs_c, indexing="ij")
    all_v_w = torch.stack([gxc, gyc, gzc], dim=-1)

    out_mask = (sdf_hull_c > 0.003) & (sdf_hull_c < 0.08)
    out_pts_w = all_v_w[out_mask]
    out_lb_norm = (sdf_hull_c[out_mask] - 0.002) / scale

    free_mask = freespace_c > 0.002
    free_pts_w = all_v_w[free_mask]
    free_lb_norm = freespace_c[free_mask] / scale

    center_t = torch.tensor(center, device=device, dtype=torch.float32)
    pts_n = torch.tensor((obs_pts - center) / scale, device=device, dtype=torch.float32)
    norms_t = torch.tensor(obs_norms, device=device, dtype=torch.float32)
    nv_mask = torch.tensor(norm_valid, device=device, dtype=torch.bool)
    nv_pts_n, nv_norms = pts_n[nv_mask], norms_t[nv_mask]

    out_pts_n = (out_pts_w - center_t) / scale
    free_pts_n = (free_pts_w - center_t) / scale

    ray_pts_w = sample_fg_rays_gpu(cameras, bmin, bmax, n_rays_per_cam=2500, n_samples=40, device=device)
    ray_pts_n = (ray_pts_w - center_t) / scale

    net = NeuralSDF(n_freqs=5, hidden=256, n_layers=6).to(device)
    optimizer = torch.optim.Adam(net.parameters(), lr=1.5e-3)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=steps, eta_min=1e-4)

    for _ in range(steps):
        optimizer.zero_grad(set_to_none=True)

        # 1. Surface zero-level on observed points (Huber beta = 6mm in normalized units)
        idx = torch.randint(0, len(pts_n), (min(4096, len(pts_n)),), device=device)
        s_obs = net(pts_n[idx])
        loss_surf = F.smooth_l1_loss(s_obs, torch.zeros_like(s_obs), beta=0.006 / scale)

        # 2. Exact autograd normals + Eikonal on surface + off-surface random samples
        nidx = torch.randint(0, len(nv_pts_n), (min(1536, len(nv_pts_n)),), device=device)
        p_grad = nv_pts_n[nidx].clone().detach().requires_grad_(True)
        p_rand = (torch.rand(1536, 3, device=device) * 2.0 - 1.0).requires_grad_(True)
        p_cat = torch.cat([p_grad, p_rand], dim=0)
        s_cat = net(p_cat)
        g_cat = torch.autograd.grad(s_cat.sum(), p_cat, create_graph=True)[0]
        g_surf = g_cat[:len(p_grad)]
        g_unit = g_surf / g_surf.norm(dim=-1, keepdim=True).clamp_min(1e-6)
        loss_norm = (1.0 - (g_unit * nv_norms[nidx]).sum(dim=-1)).mean()
        loss_eik = (g_cat.norm(dim=-1) - 1.0).square().mean()

        # 3. 4-view Visual Hull exterior barrier
        oidx = torch.randint(0, len(out_pts_n), (min(3072, len(out_pts_n)),), device=device)
        jitter = (torch.rand(len(oidx), 3, device=device) - 0.5) * (0.004 / scale)
        s_out = net(out_pts_n[oidx] + jitter)
        loss_hull = F.relu(out_lb_norm[oidx] - s_out).square().mean() * 12.0

        # 4. Shielded depth free-space carving
        if len(free_pts_n) > 0:
            fidx = torch.randint(0, len(free_pts_n), (min(2048, len(free_pts_n)),), device=device)
            s_free = net(free_pts_n[fidx])
            loss_free = F.relu(free_lb_norm[fidx] - s_free).square().mean() * 8.0
        else:
            loss_free = 0.0

        # 5. Foreground ray silhouette support
        ridx = torch.randint(0, len(ray_pts_n), (min(384, len(ray_pts_n)),), device=device)
        rp = ray_pts_n[ridx]  # (R, S, 3)
        r_s = net(rp.reshape(-1, 3)).view(len(ridx), -1)
        loss_sil = F.relu(r_s.min(dim=1).values + 0.002 / scale).square().mean() * 10.0

        loss = 25.0 * loss_surf + 0.08 * loss_norm + 0.08 * loss_eik + loss_hull + loss_free + loss_sil
        loss.backward()
        optimizer.step()
        scheduler.step()

    # Evaluate continuous Neural SDF on fine 3mm grid!
    xs = torch.linspace(bmin[0], bmax[0], shape[0], device=device)
    ys = torch.linspace(bmin[1], bmax[1], shape[1], device=device)
    zs = torch.linspace(bmin[2], bmax[2], shape[2], device=device)
    gx, gy, gz = torch.meshgrid(xs, ys, zs, indexing="ij")
    q_n = (torch.stack([gx, gy, gz], dim=-1).reshape(-1, 3) - center_t) / scale

    vals = []
    with torch.no_grad():
        for start in range(0, len(q_n), 200_000):
            vals.append(net(q_n[start:start + 200_000]) * scale)
    sdf_np = torch.cat(vals, dim=0).view(shape).cpu().numpy()

    mesh, _ = make_watertight_from_sdf(sdf_np, bmin, bmax, smooth_sigma=0.4, taubin_iters=4)
    elapsed = time.time() - t0
    return mesh, elapsed


def render_method_comparison(obs_pts, method_meshes, out_png: Path, title: str):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from mpl_toolkits.mplot3d.art3d import Poly3DCollection

    def to_disp(p):
        q = p - obs_pts.mean(0)
        return np.stack([q[:, 0], q[:, 2], -q[:, 1]], axis=-1)

    def decimate(m, target=12000):
        if len(m.faces) <= target:
            return m
        o3m = o3d.geometry.TriangleMesh(
            o3d.utility.Vector3dVector(m.vertices),
            o3d.utility.Vector3iVector(m.faces),
        ).simplify_quadric_decimation(target)
        return trimesh.Trimesh(vertices=np.asarray(o3m.vertices), faces=np.asarray(o3m.triangles), process=False)

    obs_d = to_disp(obs_pts)
    lim = np.max(np.abs(obs_d)) * 1.08
    views = [
        ("Side (X-Up)", 5, -90),
        ("Front/Side 3/4", 15, -35),
        ("Top-Back", 65, -75),
        ("Belly / Underside", -35, -45),
    ]

    nrows = 1 + len(method_meshes)
    fig = plt.figure(figsize=(18, 4.2 * nrows), dpi=130)
    light1 = np.array([0.4, -0.5, 0.77]); light1 /= np.linalg.norm(light1)
    light2 = np.array([-0.5, 0.4, 0.5]); light2 /= np.linalg.norm(light2)
    palette = [
        np.array([0.85, 0.72, 0.55]),  # Poisson + VH
        np.array([0.48, 0.78, 0.94]),  # Voxel SDF V3
        np.array([0.62, 0.86, 0.65]),  # Neural SDF
    ]

    # Row 0: Observed Clean Points
    for c_idx, (v_label, elev, azim) in enumerate(views):
        ax = fig.add_subplot(nrows, 4, c_idx + 1, projection="3d")
        sub = obs_d[::max(1, len(obs_d) // 8000)]
        ax.scatter(sub[:, 0], sub[:, 1], sub[:, 2], s=0.8, c=sub[:, 2], cmap="viridis", alpha=0.65)
        ax.set_xlim(-lim, lim); ax.set_ylim(-lim, lim); ax.set_zlim(-lim, lim)
        ax.view_init(elev=elev, azim=azim); ax.set_axis_off()
        ax.set_title(v_label, fontsize=11)
        if c_idx == 0:
            ax.text2D(-0.08, 0.5, "Observed Points", transform=ax.transAxes, fontsize=10, va="center", ha="right", rotation=90)

    for m_idx, (label, mesh) in enumerate(method_meshes):
        mp = decimate(mesh, 12000)
        v_d = to_disp(mp.vertices)
        tris = v_d[mp.faces]
        e1 = tris[:, 1] - tris[:, 0]
        e2 = tris[:, 2] - tris[:, 0]
        fn = np.cross(e1, e2)
        fn /= np.maximum(np.linalg.norm(fn, axis=-1, keepdims=True), 1e-9)
        shade = np.clip(0.28 + 0.52 * np.abs(fn @ light1) + 0.22 * np.abs(fn @ light2), 0.15, 1.0)
        cols = shade[:, None] * palette[m_idx % len(palette)][None, :]
        for c_idx, (_, elev, azim) in enumerate(views):
            ax = fig.add_subplot(nrows, 4, (m_idx + 1) * 4 + c_idx + 1, projection="3d")
            poly = Poly3DCollection(tris, facecolors=cols, edgecolors="none", linewidths=0)
            ax.add_collection3d(poly)
            ax.set_xlim(-lim, lim); ax.set_ylim(-lim, lim); ax.set_zlim(-lim, lim)
            ax.view_init(elev=elev, azim=azim); ax.set_axis_off()
            if c_idx == 0:
                ax.text2D(-0.08, 0.5, label, transform=ax.transAxes, fontsize=10, va="center", ha="right", rotation=90)

    fig.suptitle(title, fontsize=13, y=0.985)
    plt.tight_layout(rect=[0.04, 0, 1, 0.965])
    plt.savefig(out_png, dpi=130)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--inputs", type=Path, required=True)
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--geese", nargs="+", required=True)
    ap.add_argument("--withhold-report", type=Path, default=None)
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)

    withhold_spheres = None
    if args.withhold_report is not None:
        wr = json.loads(args.withhold_report.read_text())
        withhold_spheres = [(c, float(wr["radius_metres"])) for c in wr["withheld_world_centers"]]

    all_reports = {}
    for g in args.geese:
        g_out = args.output / g
        g_out.mkdir(parents=True, exist_ok=True)
        cameras, obs_pts, obs_norms, norm_valid, _, withheld_gt = load_goose_cameras(
            args.inputs / g, withhold_spheres=withhold_spheres
        )

        methods = [
            ("A_Poisson_VH", "A: Oriented Poisson + VH", run_poisson_vh),
            ("B_VoxelSDF_V3", "B: Voxel SDF V3 (Shield)", run_voxel_sdf_v3),
            ("C_NeuralSDF", "C: Neural SDF (IGR-MLP)", run_neural_sdf),
        ]

        g_rep = {}
        plot_list = []
        for key, nice_name, fn in methods:
            mesh, sec = fn(cameras, obs_pts, obs_norms, norm_valid, voxel_size=0.003, device=args.device)
            rep, surf = evaluate_mesh(mesh, cameras, obs_pts, withheld_gt=withheld_gt)
            rep["seconds"] = round(sec, 2)
            g_rep[key] = rep
            mesh.export(g_out / f"{key}.obj")
            short_lbl = f"{nice_name}\nWT={rep['is_watertight']} {rep['volume_litres']:.2f}L\nMed={rep['obs_to_mesh_median_mm']:.1f}mm IoU={rep['silhouette_iou_mean']*100:.1f}%"
            plot_list.append((short_lbl, mesh))
            print(f"[{g}] {key}: WT={rep['is_watertight']} vol={rep['volume_litres']:.2f}L "
                  f"obs_med={rep['obs_to_mesh_median_mm']:.2f}mm obs_mean={rep['obs_to_mesh_mean_mm']:.2f}mm "
                  f"IoU={rep['silhouette_iou_mean']*100:.1f}% sec={sec:.1f}s"
                  + (f" | WH_ray_mae={rep['withheld_hole_eval']['ray_mae_3d_mm']:.2f}mm "
                     f"WH_hit={rep['withheld_hole_eval']['ray_hit_fraction']*100:.1f}% "
                     f"WH_surf_mae={rep['withheld_hole_eval']['nearest_surface_mae_mm']:.2f}mm"
                     if "withheld_hole_eval" in rep else ""),
                  flush=True)

        (g_out / "comparison_report.json").write_text(json.dumps(g_rep, indent=2))
        render_method_comparison(obs_pts, plot_list, g_out / "methods_comparison.png",
                                 f"{g}: Traditional (Poisson+VH) vs Volumetric (Voxel SDF V3) vs Neural (IGR-MLP SDF)")
        all_reports[g] = g_rep

    (args.output / "all_reports.json").write_text(json.dumps(all_reports, indent=2))


if __name__ == "__main__":
    main()
