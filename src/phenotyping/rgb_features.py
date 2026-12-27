"""Frozen RGB feature extraction."""
import time
import os
from pathlib import Path
import torch
import torch.nn as nn
import torchvision.models as tvm
import torchvision.transforms as T
import numpy as np
from PIL import Image

def extract_rgb_features(caps, rgb_dir: Path, device="cuda"):
    t0 = time.time()
    tfm = T.Compose([
        T.Resize((224, 224)),
        T.ToTensor(),
        T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])
    rn = tvm.resnet50(weights=None)
    rn_ckpt = Path(os.environ.get("RESNET50_CKPT", "./weights/resnet50-11ad3fa6.pth"))
    rn.load_state_dict(torch.load(rn_ckpt, map_location="cpu", weights_only=True))
    rn.fc = nn.Identity()
    rn = rn.to(device).eval()

    dino = None
    dino_dir = Path(os.environ["DINOV2_DIR"])
    try:
        from transformers import AutoModel
        dino = AutoModel.from_pretrained(str(dino_dir), local_files_only=True).to(device).eval()
        print("Loaded local DINOv2-Giant on GPU!", flush=True)
    except Exception as e:
        print(f"DINOv2 note: {e}", flush=True)

    rn_feats, dino_feats, color_feats = [], [], []
    with torch.no_grad():
        for cap in caps:
            imgs_t, c_stats = [], []
            for dev in ("38", "49"):
                p = rgb_dir / f"{cap}_{dev}.jpg"
                if not p.exists():
                    continue
                pil = Image.open(p).convert("RGB")
                arr = np.asarray(pil, dtype=np.float32) / 255.0
                fg = np.max(np.abs(arr - 128.0 / 255.0), axis=-1) > 0.03
                if fg.sum() > 50:
                    fg_px = arr[fg]
                    gray = 0.299 * arr[..., 0] + 0.587 * arr[..., 1] + 0.114 * arr[..., 2]
                    gx = np.abs(np.diff(gray, axis=1, prepend=gray[:, :1]))
                    gy = np.abs(np.diff(gray, axis=0, prepend=gray[:1, :]))
                    grad_mag = np.sqrt(gx * gx + gy * gy)[fg]
                    lum = gray[fg]
                    sat = (fg_px.max(1) - fg_px.min(1)) / np.maximum(fg_px.max(1), 1e-4)
                    red_frac = float(((fg_px[:, 0] > 0.45) & (fg_px[:, 0] - fg_px[:, 2] > 0.15)).mean())
                    white_frac = float(((lum > 0.60) & (sat < 0.20)).mean())
                    dark_frac = float((lum < 0.35).mean())
                    c_stats.append(np.concatenate([
                        fg_px.mean(0), fg_px.std(0),
                        np.percentile(lum, [10, 50, 90]),
                        np.percentile(sat, [25, 50, 75, 90]),
                        [grad_mag.mean(), grad_mag.std(), np.percentile(grad_mag, 90), red_frac, white_frac, dark_frac],
                    ]))
                imgs_t.append(tfm(pil))
            if not imgs_t:
                rn_feats.append(np.zeros(2048, dtype=np.float32))
                if dino is not None:
                    dino_feats.append(np.zeros(1536, dtype=np.float32))
                color_feats.append(np.zeros(19, dtype=np.float32))
                continue
            batch = torch.stack(imgs_t, dim=0).to(device)
            rn_feats.append(rn(batch).mean(0).float().cpu().numpy())
            if dino is not None:
                out = dino(pixel_values=batch)
                df = out.last_hidden_state[:, 0, :].mean(0).float().cpu().numpy()
                dino_feats.append(df)
            color_feats.append(np.mean(c_stats, axis=0).astype(np.float32) if c_stats else np.zeros(19, dtype=np.float32))
    print(f"Extracted RGB embeddings for {len(caps)} captures in {time.time()-t0:.1f}s", flush=True)
    return (
        np.asarray(rn_feats, dtype=np.float32),
        np.asarray(dino_feats, dtype=np.float32) if dino is not None else None,
        np.asarray(color_feats, dtype=np.float32),
    )


