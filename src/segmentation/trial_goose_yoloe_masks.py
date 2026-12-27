#!/usr/bin/env python3
"""Remote-only, provisional YOLOE/depth mask comparison; no SAM or pose fitting."""
import argparse
import csv
import hashlib
import html
import json
import multiprocessing as mp
import os
from pathlib import Path
import queue
import time
import traceback
from types import SimpleNamespace

import cv2
import numpy as np

cv2.setNumThreads(1)
PROMPTS = {"goose": "goose", "white_goose": "white goose", "bird": "bird"}


def writej(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
    tmp.replace(path)


def sha(path):
    h = hashlib.sha256()
    with open(path, "rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def image(path):
    result = cv2.imdecode(np.fromfile(str(path), np.uint8), cv2.IMREAD_UNCHANGED)
    if result is None:
        raise ValueError(f"Cannot read {path}")
    return result


def save_image(path, array):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    ok, encoded = cv2.imencode(path.suffix, array)
    if not ok:
        raise ValueError(f"Cannot encode {path}")
    encoded.tofile(str(path))


def panel(rgb, mask, title):
    canvas = rgb.copy()
    if mask is not None:
        canvas[mask == 0] = (canvas[mask == 0] * 0.22).astype(np.uint8)
        canvas[cv2.Canny(mask, 60, 150) > 0] = (30, 220, 255)
    # Letterbox to keep the native aspect ratio, including any non-16:9 input.
    h, w = canvas.shape[:2]
    scale = min(480 / w, 270 / h)
    resized = cv2.resize(canvas, (round(w * scale), round(h * scale)))
    tile = np.zeros((304, 480, 3), np.uint8)
    tile[34:34 + resized.shape[0], :resized.shape[1]] = resized
    cv2.putText(tile, title, (8, 23), cv2.FONT_HERSHEY_SIMPLEX, .53, (255, 255, 255), 1)
    return tile


def infer_one(task, models, args):
    from generate_goose_object_masks import segment
    started = time.monotonic()
    out = Path(task["out"])
    out.mkdir(parents=True, exist_ok=True)
    rgb = image(task["rgb"])
    raw_depth = image(task["depth"])
    if rgb.ndim != 3 or raw_depth.ndim != 2 or raw_depth.dtype != np.uint16:
        raise ValueError("Expected RGB and single-channel uint16 depth")
    scale_mm = None
    for line in Path(task["metadata"]).read_text().splitlines():
        if "depth_scale_mm" in line:
            scale_mm = float(line.split("=", 1)[1].strip())
    if scale_mm is None or not np.isfinite(scale_mm) or scale_mm <= 0:
        raise ValueError("Missing positive depth_scale_mm")
    scale = scale_mm / 1000
    baseline_args = SimpleNamespace(depth_trunc=4.5, depth_scale=scale,
        min_valid_pixels=500, near_percentile=20., depth_margin=.30,
        min_component_area=45, min_component_ratio=.00015,
        max_component_ratio=.30, min_mask_ratio=.015, max_mask_ratio=.30)
    depth_mask, info = segment(cv2.cvtColor(rgb, cv2.COLOR_BGR2RGB), raw_depth,
                               (0., 0., 1., 1.), baseline_args)
    save_image(out / "depth_only.png", depth_mask)
    depth_rgb = cv2.resize(depth_mask, (rgb.shape[1], rgb.shape[0]), interpolation=cv2.INTER_NEAREST)
    panels = [panel(rgb, None, task["device"] + " input"),
              panel(rgb, depth_rgb, "Depth-only / full-frame / +30 cm")]
    rows = []
    for key, phrase in PROMPTS.items():
        tic = time.monotonic()
        model = models[key]
        result = model.predict(source=rgb, imgsz=args.imgsz, conf=args.conf,
            iou=.6, device=0, retina_masks=True, verbose=False, max_det=20)[0]
        candidates = []
        all_masks = []
        boxes = result.boxes
        if result.masks is not None:
            all_masks = result.masks.data.cpu().numpy()
        for i in range(len(boxes)):
            if int(boxes.cls[i]) != 0 or i >= len(all_masks):
                continue
            mask = (all_masks[i] > .5).astype(np.uint8) * 255
            if mask.shape != rgb.shape[:2]:
                mask = cv2.resize(mask, (rgb.shape[1], rgb.shape[0]), interpolation=cv2.INTER_NEAREST)
            pixels = int(np.count_nonzero(mask))
            if not pixels:
                continue
            mdepth = cv2.resize(mask, (raw_depth.shape[1], raw_depth.shape[0]), interpolation=cv2.INTER_NEAREST)
            z = raw_depth[(mdepth > 0) & (raw_depth > 0)].astype(float) * scale
            item = dict(instance=i, confidence=float(boxes.conf[i]), pixels=pixels,
                area_fraction=pixels / mask.size,
                box=boxes.xyxy[i].cpu().numpy().tolist(),
                median_depth_m=float(np.median(z)) if len(z) else None,
                valid_depth_fraction=len(z) / max(int(np.count_nonzero(mdepth)), 1),
                path=str((out / (key + f"_instance_{i:02d}.png")).resolve()))
            save_image(item["path"], mask)
            candidates.append(item)
        # Preserve every instance. The primary is provisional, never a truth label.
        selected = max(candidates, key=lambda c: c["confidence"] * np.sqrt(c["pixels"])) if candidates else None
        mask = image(selected["path"]) if selected else np.zeros(rgb.shape[:2], np.uint8)
        path = out / (key + ".png")
        save_image(path, mask)
        flags = []
        if not selected:
            flags.append("no_target_detected")
        if len(candidates) > 1:
            flags.append("multiple_target_instances")
        if selected:
            if selected["area_fraction"] < .005:
                flags.append("small_mask")
            if selected["area_fraction"] > .50:
                flags.append("large_mask")
            if selected["valid_depth_fraction"] < .50:
                flags.append("insufficient_valid_depth")
            if selected["confidence"] < .35:
                flags.append("low_confidence")
        row = dict(mode=key, prompt=phrase, mask=str(path.resolve()), coordinates="rgb",
            alignment="rgb_aligned", review_status="pending_visual_review", flags=flags,
            selected_instance=selected, candidates=candidates,
            seconds=time.monotonic() - tic,
            people_detected=int((boxes.cls == 1).sum()))
        rows.append(row)
        panels.append(panel(rgb, mask, f"{phrase}: {len(candidates)} target(s)"))
    comparison = out / "comparison.jpg"
    save_image(comparison, np.hstack(panels))
    return dict(capture=task["capture"], group=task["group"], device=task["device"],
        status="complete", review_status="pending_visual_review", seconds=time.monotonic() - started,
        input_sha256=task["input_sha256"], input_paths={k: task[k] for k in ("rgb", "depth", "metadata")},
        comparison=str(comparison.resolve()), depth_baseline=info,
        depth_baseline_note="Full-frame search; no morning ROI reused for afternoon; not truth",
        methods=rows)


def gpu_worker(inbox, result_queue, args):
    try:
        import torch
        import ultralytics
        from ultralytics import YOLOE
        if not torch.cuda.is_available():
            raise RuntimeError("GPU unavailable; remote trial requires CUDA")
        model = YOLOE(args.model).to("cuda:0")
        # Encode synonyms and the exclusion class together, with the matching encoder.
        all_embeddings = model.get_text_pe([*PROMPTS.values(), "person"])
        embeddings = {key: all_embeddings[:, [i, len(PROMPTS)], :].clone()
                      for i, key in enumerate(PROMPTS)}
        # Predictors may fuse text embeddings into their heads. Keep one independent
        # model per prompt to avoid accidentally reusing the first prompt's weights.
        models = {}
        for i, (key, phrase) in enumerate(PROMPTS.items()):
            current = model if i == 0 else YOLOE(args.model).to("cuda:0")
            current.set_classes([phrase, "person"], embeddings[key])
            models[key] = current
        result_queue.put(("ready", dict(torch=torch.__version__, ultralytics=ultralytics.__version__,
            cuda=torch.version.cuda, gpu=torch.cuda.get_device_name(), model=args.model,
            model_sha256=sha(args.model), imgsz=args.imgsz, confidence=args.conf)))
        while True:
            task = inbox.get()
            if task is None:
                break
            try:
                result_queue.put(("result", infer_one(task, models, args)))
            except Exception:
                result_queue.put(("result", dict(capture=task["capture"], group=task["group"],
                    device=task["device"], status="failed", error=traceback.format_exc())))
    except BaseException:
        result_queue.put(("fatal", traceback.format_exc()))


def stop(process):
    if process and process.is_alive():
        process.terminate()
        process.join(3)
        if process.is_alive():
            process.kill()
            process.join()


def provisional_manifests(out, results):
    by_prompt = {mode: [] for mode in PROMPTS}
    for row in results:
        for method in row.get("methods", []):
            by_prompt[method["mode"]].append(dict(capture=row["capture"], device=row["device"],
                path=method["mask"], coordinates="rgb", alignment="rgb_aligned",
                review_status="pending_visual_review", auto_flags=method["flags"]))
    warning = "Unreviewed experiment. Do not use as evaluation truth or silently enroll in 535 statistics."
    for mode, masks in by_prompt.items():
        writej(Path(out) / f"masks.{mode}.provisional.json", dict(masks=masks, prompt=PROMPTS[mode], warning=warning))
    writej(Path(out) / "masks.provisional.json", dict(masks=by_prompt["white_goose"],
        prompt="white goose", warning=warning))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--raw-roots", nargs="+", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--model", default="yoloe-11l-seg.pt")
    parser.add_argument("--imgsz", type=int, default=1280)
    parser.add_argument("--conf", type=float, default=.15)
    parser.add_argument("--timeout", type=float, default=30)
    args = parser.parse_args()
    out = Path(args.output).resolve()
    out.mkdir(parents=True, exist_ok=True)
    # Do not let downloads or Ultralytics settings contaminate the existing pipeline.
    os.environ.setdefault("YOLO_CONFIG_DIR", str(out / "ultralytics_settings"))
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
    os.chdir(out)
    args.model = str(Path(args.model).resolve())
    source = json.loads(Path(args.manifest).read_text())
    selected = []
    for group in ("morning", "afternoon"):
        rows = sorted([r for r in source["captures"] if r["group"] == group], key=lambda r: r["capture"])
        selected.extend(rows[i] for i in np.linspace(0, len(rows)-1, 6, dtype=int))
    writej(out / "pilot_manifest.json", dict(captures=selected, prompts=PROMPTS,
        selection="Six time-spread captures in each layout; no outcome selection",
        source_manifest_sha256=sha(args.manifest), args=vars(args)))
    tasks = []
    results = []
    for row in selected:
        for dev, frame in row["frames"].items():
            task = dict(capture=row["capture"], group=row["group"], device=dev,
                        out=str(out / "items" / row["capture"] / dev), input_sha256={})
            try:
                for key in ("rgb", "depth", "metadata"):
                    found = next((Path(root) / frame[key] for root in args.raw_roots
                                  if (Path(root) / frame[key]).is_file()), None)
                    if found is None:
                        raise FileNotFoundError(frame[key])
                    actual = sha(found)
                    if actual != frame[key + "_sha256"]:
                        raise ValueError("Input fingerprint mismatch: " + str(found))
                    task[key] = str(found)
                    task["input_sha256"][key] = actual
                tasks.append(task)
            except Exception as exc:
                results.append(dict(capture=row["capture"], group=row["group"], device=dev,
                                    status="invalid_input", error=str(exc)))
    ctx = mp.get_context("spawn")
    process = None
    try:
        for index, task in enumerate(tasks):
            if process is None:
                inbox, result_queue = ctx.Queue(), ctx.Queue()
                process = ctx.Process(target=gpu_worker, args=(inbox, result_queue, args))
                process.start()
                print("Loading remote GPU model and text embeddings...", flush=True)
                kind, payload = result_queue.get(timeout=600)
                if kind != "ready":
                    raise RuntimeError(payload)
                writej(out / "environment.json", payload)
                print(json.dumps(payload), flush=True)
            inbox.put(task)
            try:
                kind, result = result_queue.get(timeout=args.timeout)
                if kind != "result":
                    raise RuntimeError(result)
            except queue.Empty:
                stop(process)
                process = None
                result = dict(capture=task["capture"], group=task["group"], device=task["device"],
                              status="timeout", seconds=args.timeout)
            results.append(result)
            writej(Path(task["out"]) / "result.json", result)
            writej(out / "results.json", results)
            print(json.dumps(dict(done=index+1, total=len(tasks), capture=task["capture"],
                device=task["device"], status=result["status"], seconds=result.get("seconds"))), flush=True)
    finally:
        stop(process)
        writej(out / "results.json", results)
    for capture in selected:
        views = [r for r in results if r["capture"] == capture["capture"] and r["status"] == "complete"]
        if views:
            save_image(out / "previews" / (capture["capture"] + ".jpg"),
                       np.vstack([image(r["comparison"]) for r in views]))
    flat = []
    for row in results:
        for method in row.get("methods", []):
            selected_instance = method["selected_instance"] or {}
            flat.append(dict(capture=row["capture"], group=row["group"], device=row["device"],
                mode=method["mode"], detections=len(method["candidates"]),
                confidence=selected_instance.get("confidence"),
                area_fraction=selected_instance.get("area_fraction"),
                valid_depth_fraction=selected_instance.get("valid_depth_fraction"),
                seconds=method["seconds"], flags=";".join(method["flags"]),
                review_status=method["review_status"]))
    if flat:
        with (out / "statistics.csv").open("w", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(flat[0]))
            writer.writeheader()
            writer.writerows(flat)
    provisional_manifests(out, results)
    summary = dict(captures=len(selected), views_expected=48,
        complete=sum(r["status"] == "complete" for r in results),
        statuses={s: sum(r["status"] == s for r in results) for s in set(r["status"] for r in results)},
        methods={mode: dict(nonempty=sum(r["detections"] > 0 for r in flat if r["mode"] == mode),
            multiple=sum(r["detections"] > 1 for r in flat if r["mode"] == mode),
            flagged=sum(bool(r["flags"]) for r in flat if r["mode"] == mode)) for mode in PROMPTS},
        masks_are_provisional=True, no_ground_truth_accuracy_claim=True)
    writej(out / "summary.json", summary)
    sections = []
    for capture in selected:
        name = capture["capture"]
        rel = "previews/" + name + ".jpg"
        if (out / rel).is_file():
            sections.append(f'<h2>{html.escape(name)} · {capture["group"]}</h2>'
                f'<a href="{rel}"><img loading="lazy" src="{rel}" alt="Four-view comparison"></a>')
    rows = "".join(f'<tr><td>{m}</td><td>{v["nonempty"]}/48</td>'
        f'<td>{v["multiple"]}</td><td>{v["flagged"]}</td></tr>' for m, v in summary["methods"].items())
    report = '''<!doctype html><html lang="zh"><meta charset="utf-8"><title>鹅体 mask 远端试验</title>
<style>body{font:16px/1.7 sans-serif;max-width:1600px;margin:32px auto;padding:0 20px;color:#172033}
img{width:100%;border:1px solid #ccc}table{border-collapse:collapse}td,th{padding:8px 20px;border:1px solid #ccc}
.note{background:#fff5d8;padding:16px}h2{font-size:18px;margin-top:36px}</style>
<h1>鹅体 mask：YOLOE 与深度分割</h1>
<p>远端 GPU 试跑，上午 6 组、下午 6 组，共 48 个视角。每行是一个相机；从左到右为原图、深度分割、goose、white goose、bird。</p>
<p class="note">所有 mask 均为待人工复核的候选。非空数量、置信度和面积规则不是准确率；没有人工真值，不能报告 IoU 或保证头颈喙脚完整。
主候选依据置信度 × 面积平方根选择；多目标实例另存。深度基线使用全画面搜索、20 分位近深度加 30 cm，没有把上午 ROI 套用到下午。</p>
<table><tr><th>提示</th><th>非空视角</th><th>多候选视角</th><th>规则报警视角</th></tr>'''+rows+'''</table>
<p>RelateAnything 的 53.2M 模型预测已有区域之间的关系，不生成 mask，因此没有作为独立分割器运行。
<a href="https://github.com/Maelic/RelateAnything">官方说明</a></p>'''+"".join(sections)+"</html>"
    (out / "index.html").write_text(report, encoding="utf-8")
    print(json.dumps(summary), flush=True)


if __name__ == "__main__":
    main()
