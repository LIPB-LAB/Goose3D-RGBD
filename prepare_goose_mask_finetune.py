#!/usr/bin/env python3
"""Prepare auditable, capture-disjoint RF-DETR pseudo-label experiments (no SAM)."""
import argparse
import collections
import csv
import hashlib
import json
from pathlib import Path
import shutil

import numpy as np
from PIL import Image, ImageDraw


def writej(path, data):
    Path(path).write_text(json.dumps(data, ensure_ascii=False, indent=2))


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def rle_encode(mask):
    flat = np.asarray(mask, dtype=np.uint8).ravel(order="F")
    ends = np.r_[0, np.flatnonzero(flat[1:] != flat[:-1]) + 1, len(flat)]
    counts = np.diff(ends).tolist()
    if flat[0]:
        counts.insert(0, 0)
    return dict(size=list(mask.shape), counts=counts)


def rle_decode(rle):
    bits = np.repeat(np.arange(len(rle["counts"])) % 2, rle["counts"])
    return bits.reshape(rle["size"], order="F").astype(bool)


def split_for(capture):
    # Whole one-minute acquisition blocks stay together, including all four cameras.
    block = capture.rsplit("-", 2)[0]
    number = int(hashlib.sha256(("goose-v1-20261105:" + block).encode()).hexdigest()[:8], 16) % 10
    return "valid" if number == 0 else "test" if number == 1 else "train"


def resolve(task, key, roots):
    name = Path(task["input_paths"][key]).name
    for root in roots:
        path = Path(root) / task["capture"] / task["device"] / name
        if path.is_file():
            return path
    raise FileNotFoundError((task["capture"], task["device"], name))


def csvout(path, rows):
    with Path(path).open("w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader(); writer.writerows(rows)


def inventory(args):
    source, out = Path(args.source), Path(args.output)
    out.mkdir(parents=True, exist_ok=True)
    records = json.loads((source / "results.json").read_text())
    tasks = {(x["capture"], x["device"]): x for x in json.loads((source / "input_manifest.json").read_text())["frames"]}
    medians = {}
    for r in records:
        s = r.get("selected")
        if s and s["confidence"] >= .7:
            medians.setdefault((r["group"], r["device"]), []).append(s["area_fraction"])
    medians = {k: float(np.median(v)) for k, v in medians.items()}
    rows, hard = [], []
    for r in records:
        s, key = r.get("selected"), (r["group"], r["device"])
        reasons = []
        if not s:
            reasons.append("empty_mask")
        else:
            if s["area_fraction"] < .65 * medians[key]:
                reasons.append("relative_small_mask")
            if s["confidence"] < .4:
                reasons.append("low_confidence")
            if s["valid_depth_fraction"] < .7:
                reasons.append("insufficient_depth")
        row = dict(capture=r["capture"], device=r["device"], group=r["group"],
            split=split_for(r["capture"]), reasons=";".join(reasons),
            confidence=s["confidence"] if s else 0,
            area_fraction=s["area_fraction"] if s else 0,
            reference_area_fraction=medians[key])
        rows.append(row)
        if reasons:
            hard.append(row)
    blocked = {r["capture"] for r in hard}
    selected = []
    for group in ("morning", "afternoon"):
        for device in ("38", "D7", "49", "RF"):
            for split, cap in (("train", args.per_stratum), ("valid", 4), ("test", 4)):
                pool = []
                for r in records:
                    s = r.get("selected")
                    if (r["group"] != group or r["device"] != device or r["capture"] in blocked
                            or split_for(r["capture"]) != split or not s):
                        continue
                    if (s["confidence"] < .88 or s["valid_depth_fraction"] < .9 or s["flags"]
                            or not .8*medians[(group,device)] <= s["area_fraction"] <= .35):
                        continue
                    pool.append(r)
                pool.sort(key=lambda x: x["capture"])
                indices = np.unique(np.linspace(0, len(pool)-1, min(len(pool), cap)).round().astype(int)) if pool else []
                for i in indices:
                    r = pool[i]; task = tasks[(r["capture"], device)]
                    rgb_path = resolve(task, "rgb", args.raw_roots)
                    mask_path = source / "items" / r["capture"] / device / "rf_detr.png"
                    assert digest(rgb_path) == task["input_sha256"]["rgb"]
                    assert digest(mask_path) == r["masks"]["rf_detr"]["sha256"]
                    selected.append(dict(id=len(selected), capture=r["capture"], device=device,
                        group=group, split=split, rgb=str(rgb_path), mask=str(mask_path),
                        rgb_sha256=digest(rgb_path), mask_sha256=digest(mask_path),
                        confidence=r["selected"]["confidence"], label_type="model_pseudo_label",
                        review="pending", original_box=r["selected"]["box"]))
    writej(out / "review_pool.json", selected)
    csvout(out / "hard_cases.csv", hard)
    csvout(out / "all_views.csv", rows)
    preview = out / "label_review"; preview.mkdir(exist_ok=True)
    for start in range(0, len(selected), 8):
        sheet = Image.new("RGB", (1600, 1440), "#dedede")
        for j, item in enumerate(selected[start:start+8]):
            rgb = Image.open(item["rgb"]).convert("RGB")
            mask = np.asarray(Image.open(item["mask"])) > 0
            x, y, xx, yy = item["original_box"]
            px, py = .35*(xx-x), .25*(yy-y)
            box = tuple(map(int, (max(0,x-px), max(0,y-py), min(rgb.width,xx+px), min(rgb.height,yy+py))))
            overlay = np.asarray(rgb).copy()
            overlay[mask] = (.45*overlay[mask] + .55*np.array([0,255,75])).astype(np.uint8)
            tile = Image.new("RGB", (800,360), "white")
            for c, im in enumerate((rgb, Image.fromarray(overlay))):
                crop = im.crop(box); crop.thumbnail((395,320))
                tile.paste(crop, (c*400+(395-crop.width)//2, 35))
            ImageDraw.Draw(tile).text((5,4), f'{item["id"]:03d} {item["group"]} {item["device"]} {item["split"]} {item["capture"][17:]}', fill="black")
            sheet.paste(tile, ((j%2)*800,(j//2)*360))
        sheet.save(preview / f"page_{start//8+1:02d}.jpg", quality=92)
    writej(out / "preparation.json", dict(source=str(source), source_sha256=digest(source/"results.json"),
        source_views=len(records), hard_views=len(hard), hard_captures=len(blocked),
        reasons=dict(collections.Counter(s for r in hard for s in r["reasons"].split(";"))),
        review_pool=len(selected), splits=dict(collections.Counter(r["split"] for r in selected)),
        warning="Pseudo-labels are not manual truth. Review before export. Hard captures excluded from every label split."))
    print((out / "preparation.json").read_text())


def export(args):
    out = Path(args.output)
    pool = json.loads((out / "review_pool.json").read_text())
    decisions = json.loads(Path(args.decisions).read_text())
    accepted = set(decisions["accepted_ids"])
    assert accepted.issubset({r["id"] for r in pool})
    reviewed = [dict(r, review="visually_accepted_pseudo_label") for r in pool if r["id"] in accepted]
    capture_splits = collections.defaultdict(set)
    image_hash_splits = collections.defaultdict(set)
    dataset = out / "dataset"
    if dataset.exists():
        raise FileExistsError("Select a new experiment before exporting again")
    for split in ("train", "valid", "test"):
        folder = dataset / split; folder.mkdir(parents=True)
        coco = dict(info=dict(description="Visually screened model pseudo-labels; not pixel-accurate truth"),
            images=[], annotations=[], categories=[dict(id=1,name="goose",supercategory="animal")])
        for r in [r for r in reviewed if r["split"] == split]:
            assert digest(r["rgb"]) == r["rgb_sha256"] and digest(r["mask"]) == r["mask_sha256"]
            rgb = Image.open(r["rgb"]); mask = np.asarray(Image.open(r["mask"])) > 0
            assert mask.shape == (rgb.height, rgb.width) and mask.any()
            rle = rle_encode(mask)
            assert np.array_equal(rle_decode(rle), mask)
            y,x = np.where(mask); idx=len(coco["images"])+1
            name = r["capture"]+"__"+r["device"]+".jpg"
            shutil.copy2(r["rgb"], folder/name)
            coco["images"].append(dict(id=idx,file_name=name,height=rgb.height,width=rgb.width))
            coco["annotations"].append(dict(id=idx,image_id=idx,category_id=1,
                segmentation=rle,area=int(mask.sum()),iscrowd=0,
                bbox=[int(x.min()),int(y.min()),int(x.max()-x.min()+1),int(y.max()-y.min()+1)]))
            capture_splits[r["capture"]].add(split)
            image_hash_splits[r["rgb_sha256"]].add(split)
        assert coco["images"], "Every split needs reviewed images"
        writej(folder/"_annotations.coco.json", coco)
    assert all(len(x)==1 for x in capture_splits.values())
    assert all(len(x)==1 for x in image_hash_splits.values())
    writej(out / "accepted_labels.json", reviewed)
    writej(out / "dataset_verification.json", dict(images=len(reviewed),
        splits=dict(collections.Counter(r["split"] for r in reviewed)),
        captures=len(capture_splits), capture_disjoint=True, identical_image_disjoint=True,
        one_minute_blocks_disjoint=True, rle_round_trip=True, label_type="visually_screened_pseudo_labels",
        decisions_sha256=digest(args.decisions)))
    print((out/"dataset_verification.json").read_text())


if __name__ == "__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage",choices=["prepare","export"])
    p.add_argument("--source",default="outputs/goose_mask_rf_detr_535_20261104")
    p.add_argument("--output",required=True)
    p.add_argument("--raw-roots",nargs="+",required=True)
    p.add_argument("--per-stratum",type=int,default=12)
    p.add_argument("--decisions")
    a=p.parse_args()
    inventory(a) if a.stage=="prepare" else export(a)
