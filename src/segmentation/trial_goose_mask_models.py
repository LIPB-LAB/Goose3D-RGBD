#!/usr/bin/env python3
"""Compare RF-DETR-Seg-L and BiRefNet_lite on a frozen, remote pilot cohort."""
import argparse
import csv
import hashlib
import html
import importlib.metadata
import json
import multiprocessing as mp
import os
from pathlib import Path
import queue
import signal
import time
import traceback

import cv2
import numpy as np

from trial_goose_yoloe_masks import image, panel, save_image, sha, stop, writej

MODES = ("rf_detr", "birefnet_full", "birefnet_crop")


def mask_info(mask, task):
    raw = image(task["input_paths"]["depth"])
    if raw.ndim != 2 or raw.dtype != np.uint16:
        raise ValueError("Expected real single-channel uint16 depth")
    meta = Path(task["input_paths"]["metadata"]).read_text()
    scale = next(float(line.split("=", 1)[1]) / 1000
                 for line in meta.splitlines() if line.startswith("depth_scale_mm="))
    if not np.isfinite(scale) or scale <= 0:
        raise ValueError("Invalid depth unit")
    small = cv2.resize(mask, (raw.shape[1], raw.shape[0]), interpolation=cv2.INTER_NEAREST) > 0
    z = raw.astype(float) * scale
    valid = small & (z > .15) & (z < 4.5)
    pixels = int(np.count_nonzero(mask))
    ratio = pixels / mask.size
    flags = []
    if not pixels:
        flags.append("empty_mask")
    elif ratio < .005:
        flags.append("small_mask")
    elif ratio > .5:
        flags.append("large_mask")
    fraction = int(valid.sum()) / max(int(small.sum()), 1)
    if pixels and fraction < .5:
        flags.append("insufficient_valid_depth")
    if pixels and (mask[0].any() or mask[-1].any() or mask[:, 0].any() or mask[:, -1].any()):
        flags.append("touches_image_edge")
    return dict(pixels=pixels, area_fraction=ratio, valid_depth_fraction=fraction,
                median_depth_m=float(np.median(z[valid])) if valid.any() else None, flags=flags)


def infer_rf(model, bird_ids, task, args):
    from PIL import Image
    started = time.monotonic()
    rgb = image(task["input_paths"]["rgb"])
    pred = model.predict(Image.fromarray(cv2.cvtColor(rgb, cv2.COLOR_BGR2RGB)), threshold=args.confidence)
    out = Path(task["out"])
    candidates = []
    if pred.mask is not None:
        for i in range(len(pred)):
            if int(pred.class_id[i]) not in bird_ids:
                continue
            mask = (np.asarray(pred.mask[i]) > .5).astype(np.uint8) * 255
            if mask.shape != rgb.shape[:2]:
                mask = cv2.resize(mask, (rgb.shape[1], rgb.shape[0]), interpolation=cv2.INTER_NEAREST)
            if not mask.any():
                continue
            path = out / f"rf_detr_instance_{i:02d}.png"
            save_image(path, mask)
            candidates.append(dict(instance=i, confidence=float(pred.confidence[i]),
                box=np.asarray(pred.xyxy[i], dtype=float).tolist(), path=str(path), **mask_info(mask, task)))
    chosen = max(candidates, key=lambda c: c["confidence"] * np.sqrt(c["pixels"])) if candidates else None
    mask = image(chosen["path"]) if chosen else np.zeros(rgb.shape[:2], np.uint8)
    target = out / "rf_detr.png"
    save_image(target, mask)
    info = mask_info(mask, task)
    if len(candidates) > 1:
        info["flags"].append("multiple_target_instances")
    return dict(status="complete", seconds=time.monotonic()-started, candidates=candidates,
        selected=chosen, masks={"rf_detr": dict(path=str(target), status="complete", **info)})


def roi_for(task, args):
    path = Path(task["out"]) / "rf_detr.json"
    if not path.exists():
        return None
    record = json.loads(path.read_text())
    selected = record.get("selected")
    if (record.get("status") != "complete" or not selected
            or not .005 <= selected["area_fraction"] <= .5):
        return None
    # This crop depends on RF-DETR, not on a manually supplied truth mask.
    return dict(box=selected["box"], padding=args.roi_padding,
                rf_fingerprint=record["fingerprint"], source="rf_detr_selected_bird")


def infer_bi(model, transform, task, args):
    import torch
    import torch.nn.functional as F
    from PIL import Image
    started = time.monotonic()
    rgb = image(task["input_paths"]["rgb"])
    h, w = rgb.shape[:2]
    out = Path(task["out"])

    def segment(part):
        tensor = transform(Image.fromarray(cv2.cvtColor(part, cv2.COLOR_BGR2RGB))).unsqueeze(0).to("cuda")
        with torch.inference_mode():
            probabilities = model(tensor)[-1].sigmoid()
            probabilities = F.interpolate(probabilities, size=part.shape[:2], mode="bilinear", align_corners=False)
        return probabilities[0, 0].float().cpu().numpy()

    full_prob = segment(rgb)
    full = (full_prob >= .5).astype(np.uint8) * 255
    save_image(out / "birefnet_full.png", full)
    save_image(out / "birefnet_full_probability.png", np.round(full_prob*255).astype(np.uint8))
    masks = dict(birefnet_full=dict(path=str(out / "birefnet_full.png"), status="complete", **mask_info(full, task)))
    crop_mask = np.zeros((h, w), np.uint8)
    crop_prob = np.zeros((h, w), np.float32)
    roi = task.get("roi")
    crop_box = None
    status = "needs_roi"
    if roi:
        x0, y0, x1, y1 = roi["box"]
        px, py = max(16, (x1-x0)*args.roi_padding), max(16, (y1-y0)*args.roi_padding)
        x0, y0, x1, y1 = max(0, int(np.floor(x0-px))), max(0, int(np.floor(y0-py))), min(w, int(np.ceil(x1+px))), min(h, int(np.ceil(y1+py)))
        if x1 > x0 and y1 > y0:
            crop_box = [x0, y0, x1, y1]
            prob = segment(rgb[y0:y1, x0:x1])
            crop_prob[y0:y1, x0:x1] = prob
            crop_mask[y0:y1, x0:x1] = (prob >= .5).astype(np.uint8)*255
            status = "complete"
    save_image(out / "birefnet_crop.png", crop_mask)
    save_image(out / "birefnet_crop_probability.png", np.round(crop_prob*255).astype(np.uint8))
    info = mask_info(crop_mask, task)
    if status == "needs_roi":
        info["flags"].append("no_suitable_rf_bird_roi")
    elif crop_box:
        x0, y0, x1, y1 = crop_box
        if (crop_mask[y0, x0:x1].any() or crop_mask[y1-1, x0:x1].any()
                or crop_mask[y0:y1, x0].any() or crop_mask[y0:y1, x1-1].any()):
            info["flags"].append("touches_crop_edge")
    masks["birefnet_crop"] = dict(path=str(out / "birefnet_crop.png"), status=status, **info)
    return dict(status="complete", seconds=time.monotonic()-started, roi=roi,
                crop_box=crop_box, masks=masks)


def worker(stage, inbox, result_queue, args):
    try:
        import torch
        if not torch.cuda.is_available():
            raise RuntimeError("Remote CUDA GPU is required")
        torch.set_num_threads(1)
        if stage == "rf_detr":
            from rfdetr import RFDETRSegLarge
            from rfdetr.assets.coco_classes import COCO_CLASSES
            # The released checkpoint is checked against the official registry MD5
            # during asset preparation before legacy checkpoint loading is allowed.
            if hashlib.md5(Path(args.rf_weights).read_bytes()).hexdigest() != "275f7b094909544ed2841c94a677d07e":
                raise ValueError("RF-DETR released checkpoint fingerprint mismatch")
            model = RFDETRSegLarge(pretrain_weights=args.rf_weights, device="cuda",
                                  resolution=args.rf_resolution, trust_checkpoint=True)
            classes = COCO_CLASSES.items() if isinstance(COCO_CLASSES, dict) else enumerate(COCO_CLASSES)
            bird_ids = [i for i, label in classes if label.lower() == "bird"]
            if not bird_ids:
                raise ValueError("COCO bird class is not defined")
        else:
            from transformers import AutoModelForImageSegmentation
            from torchvision import transforms
            model = AutoModelForImageSegmentation.from_pretrained(args.bi_weights,
                trust_remote_code=True, local_files_only=True).eval().to("cuda")
            transform = transforms.Compose([transforms.Resize((args.bi_size, args.bi_size)),
                transforms.ToTensor(), transforms.Normalize([.485, .456, .406], [.229, .224, .225])])
        versions = {p: importlib.metadata.version(p) for p in ["torch", "torchvision", "transformers", "rfdetr", "timm"]}
        result_queue.put(("ready", dict(stage=stage, versions=versions, gpu=torch.cuda.get_device_name(),
            cuda=torch.version.cuda, rf_resolution=args.rf_resolution, bi_size=args.bi_size,
            script_sha256=sha(__file__))))
        while True:
            task = inbox.get()
            if task is None:
                break
            try:
                result = infer_rf(model, bird_ids, task, args) if stage == "rf_detr" else infer_bi(model, transform, task, args)
                result_queue.put(("result", result))
            except Exception:
                result_queue.put(("result", dict(status="failed", error=traceback.format_exc())))
    except BaseException:
        result_queue.put(("fatal", traceback.format_exc()))


def stage_run(stage, tasks, args, weights_signature):
    ctx = mp.get_context("spawn")
    process = None
    unavailable = None
    try:
        for index, original in enumerate(tasks):
            task = dict(original)
            if stage == "birefnet":
                task["roi"] = roi_for(task, args)
            descriptor = dict(inputs=task["input_sha256"], stage=stage, roi=task.get("roi"),
                weights=weights_signature, script=sha(__file__), confidence=args.confidence,
                rf_resolution=args.rf_resolution, bi_size=args.bi_size, roi_padding=args.roi_padding)
            fingerprint = hashlib.sha256(json.dumps(descriptor, sort_keys=True).encode()).hexdigest()
            path = Path(task["out"]) / (stage + ".json")
            if args.resume and path.exists():
                cached = json.loads(path.read_text())
                if cached.get("status") == "complete" and cached.get("fingerprint") == fingerprint:
                    if all(Path(m["path"]).is_file() and sha(m["path"]) == m["sha256"] for m in cached["masks"].values()):
                        print(json.dumps(dict(stage=stage, done=index+1, total=len(tasks), status="cached")), flush=True)
                        continue
            if process is None and unavailable is None:
                inbox, result_queue = ctx.Queue(), ctx.Queue()
                process = ctx.Process(target=worker, args=(stage, inbox, result_queue, args))
                process.start()
                print("Initializing " + stage, flush=True)
                try:
                    kind, payload = result_queue.get(timeout=180)
                    if kind != "ready":
                        raise RuntimeError(payload)
                    writej(Path(args.output) / (stage + "_environment.json"), payload)
                except Exception:
                    unavailable = traceback.format_exc()
                    print(unavailable, flush=True)
                    stop(process)
                    process = None
            if unavailable:
                result = dict(status="model_unavailable", error=unavailable)
            else:
                inbox.put(task)
                try:
                    kind, result = result_queue.get(timeout=args.timeout)
                    if kind != "result":
                        raise RuntimeError(result)
                except queue.Empty:
                    stop(process)
                    process = None
                    result = dict(status="timeout", seconds=args.timeout)
            result.update(capture=task["capture"], device=task["device"], group=task["group"],
                input_sha256=task["input_sha256"], fingerprint=fingerprint,
                review_status="pending_visual_review")
            for mask in result.get("masks", {}).values():
                mask["sha256"] = sha(mask["path"])
            writej(path, result)
            print(json.dumps(dict(stage=stage, done=index+1, total=len(tasks), capture=task["capture"],
                device=task["device"], status=result["status"], seconds=result.get("seconds"))), flush=True)
    finally:
        if process is not None and process.is_alive():
            inbox.put(None)
            process.join(5)
        stop(process)
        if process is not None:
            for channel in (inbox, result_queue):
                channel.close()
                channel.join_thread()


def report(tasks, args):
    out = Path(args.output)
    statistics = []
    result_rows = []
    manifests = {mode: [] for mode in MODES}
    sheets = {}
    for task in tasks:
        rgb = image(task["input_paths"]["rgb"])
        previous = next(m for m in task["methods"] if m["mode"] == "white_goose")
        panels = [panel(rgb, None, task["device"] + " input"), panel(rgb, image(previous["mask"]), "YOLOE: white goose")]
        records = {s: json.loads((Path(task["out"])/(s+".json")).read_text())
                   for s in ("rf_detr", "birefnet") if (Path(task["out"])/(s+".json")).exists()}
        result_rows.append(dict(capture=task["capture"], device=task["device"], group=task["group"], stages=records))
        for mode, label in [("rf_detr", "RF-DETR-Seg-L"), ("birefnet_full", "BiRefNet lite: full"), ("birefnet_crop", "RF box -> BiRefNet lite")]:
            stage = "rf_detr" if mode == "rf_detr" else "birefnet"
            record = records.get(stage, {})
            item = record.get("masks", {}).get(mode)
            mask = image(item["path"]) if item else np.zeros(rgb.shape[:2], np.uint8)
            status = item["status"] if item else record.get("status", "not_run")
            panels.append(panel(rgb, mask, label + (" / ROI missing" if status == "needs_roi" else "")))
            statistics.append(dict(capture=task["capture"], group=task["group"], device=task["device"],
                mode=mode, status=status, nonempty=bool(mask.any()), pixels=int(np.count_nonzero(mask)),
                flags=";".join(item["flags"]) if item else record.get("error", status),
                seconds_stage=record.get("seconds"), review_status="pending_visual_review"))
            if item:
                manifests[mode].append(dict(capture=task["capture"], device=task["device"], path=item["path"],
                    coordinates="rgb", alignment="rgb_aligned", review_status="pending_visual_review",
                    status=status, flags=item["flags"]))
        comparison = Path(task["out"]) / "comparison.jpg"
        save_image(comparison, np.hstack(panels))
        sheets.setdefault(task["capture"], []).append(comparison)
    sections = []
    for capture, paths in sheets.items():
        relative = "previews/" + capture + ".jpg"
        save_image(out / relative, np.vstack([image(p) for p in paths]))
        sections.append(f'<h2>{html.escape(capture)}</h2><a href="{relative}"><img loading="lazy" src="{relative}"></a>')
    for mode, masks in manifests.items():
        writej(out / ("masks."+mode+".provisional.json"), dict(masks=masks, warning="Unreviewed experiment; not evaluation truth"))
    writej(out / "results.json", result_rows)
    summary = {mode: dict(views=sum(s["mode"]==mode for s in statistics),
        completed=sum(s["mode"]==mode and s["status"]=="complete" for s in statistics),
        nonempty=sum(s["mode"]==mode and s["nonempty"] for s in statistics),
        needs_roi=sum(s["mode"]==mode and s["status"]=="needs_roi" for s in statistics)) for mode in MODES}
    writej(out / "summary.json", summary)
    with (out / "statistics.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(statistics[0]))
        writer.writeheader()
        writer.writerows(statistics)
    table = "".join(f'<tr><td>{m}</td><td>{v["completed"]}</td><td>{v["nonempty"]}</td><td>{v["needs_roi"]}</td></tr>' for m,v in summary.items())
    (out / "index.html").write_text('''<!doctype html><html lang="zh"><meta charset="utf-8"><title>非 SAM 鹅体分割比较</title>
<style>body{font:16px/1.7 sans-serif;max-width:1600px;margin:30px auto;padding:0 20px}img{width:100%;border:1px solid #ccc}td,th{padding:8px 18px;border:1px solid #aaa}table{border-collapse:collapse}.note{background:#fff4d0;padding:15px}</style>
<h1>RF-DETR-Seg-L 与 BiRefNet_lite</h1><p>同一批 12 组、48 个视角，在远端 GPU 运行，无 SAM。</p>
<p>每行从左到右：原图、已有 YOLOE white goose、RF-DETR-Seg-L、BiRefNet 全图、RF-DETR 框裁剪后 BiRefNet。</p>
<p class="note">所有结果待人工复核，非空数量不是准确率。裁剪版依赖 RF-DETR 的主候选框，并非独立模型性能；没有可用框时明确标记 ROI missing，不回退成全图结果。
全图前景提取可能同时保留人和鹅。没有人工真值，不报告 IoU、Dice 或体尺误差。</p>
<table><tr><th>模式</th><th>完成视角</th><th>非空视角</th><th>缺少 ROI</th></tr>'''+table+'</table>'+"".join(sections)+"</html>",encoding="utf-8")
    print(json.dumps(summary), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-results", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--rf-weights", required=True)
    parser.add_argument("--bi-weights", required=True)
    parser.add_argument("--stage", choices=["all", "rf_detr", "birefnet", "report"], default="all")
    parser.add_argument("--confidence", type=float, default=.15)
    parser.add_argument("--rf-resolution", type=int, default=504)
    parser.add_argument("--bi-size", type=int, default=1024)
    parser.add_argument("--roi-padding", type=float, default=.15)
    parser.add_argument("--timeout", type=float, default=30)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--limit", type=int)
    args = parser.parse_args()
    for key in ("input_results", "output", "rf_weights", "bi_weights"):
        setattr(args, key, str(Path(getattr(args, key)).resolve()))
    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=True)
    lock = out / "run.lock"
    fd = os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
    os.write(fd, str(os.getpid()).encode()); os.close(fd)
    signal.signal(signal.SIGTERM, lambda *_: (_ for _ in ()).throw(KeyboardInterrupt()))
    try:
        os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
        os.environ.setdefault("OMP_NUM_THREADS", "1")
        os.environ.setdefault("HF_HOME", str(out / "hf_cache"))
        os.environ.setdefault("RF_HOME", str(out / "rf_cache"))
        tasks = json.loads(Path(args.input_results).read_text())
        if args.limit:
            tasks = tasks[:args.limit]
        if not tasks or len({(t["capture"], t["device"]) for t in tasks}) != len(tasks):
            raise ValueError("Empty or duplicate input cohort")
        for task in tasks:
            for key, expected in task["input_sha256"].items():
                if sha(task["input_paths"][key]) != expected:
                    raise ValueError("Input fingerprint mismatch: " + task["input_paths"][key])
            task["out"] = str(out / "items" / task["capture"] / task["device"])
            Path(task["out"]).mkdir(parents=True, exist_ok=True)
        writej(out / "input_manifest.json", dict(source=args.input_results,
            source_sha256=sha(args.input_results), frames=tasks, parameters=vars(args)))
        signatures = dict(rf_detr=sha(args.rf_weights), birefnet={str(p.relative_to(args.bi_weights)):sha(p)
            for p in Path(args.bi_weights).rglob("*") if p.is_file() and p.suffix in [".json", ".py", ".safetensors"]})
        if args.stage in ("all", "rf_detr"):
            stage_run("rf_detr", tasks, args, signatures["rf_detr"])
        if args.stage in ("all", "birefnet"):
            stage_run("birefnet", tasks, args, signatures["birefnet"])
        report(tasks, args)
    finally:
        lock.unlink(missing_ok=True)


if __name__ == "__main__":
    main()
