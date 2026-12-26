#!/usr/bin/env python3
"""Run RF-DETR-Seg-L over the frozen 535-capture cohort on the remote GPU."""
import argparse
import collections
import csv
import html
import json
import os
from pathlib import Path
import signal
import time

import cv2
import numpy as np

from trial_goose_yoloe_masks import image, panel, save_image, sha, writej
from trial_goose_mask_models import stage_run


def csvout(path, rows):
    if rows:
        with Path(path).open("w", newline="", encoding="utf-8-sig") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)


def prepare(args):
    source = json.loads(Path(args.manifest).read_text())
    captures = source["captures"]
    counts = dict(collections.Counter(r["group"] for r in captures))
    if len(captures) != 535 or len({r["capture"] for r in captures}) != 535:
        raise ValueError("Expected the frozen, unique 535-capture cohort")
    if counts != {"morning": 386, "afternoon": 149}:
        raise ValueError("Morning/afternoon cohort mismatch")
    tasks = []
    for index, row in enumerate(captures):
        if set(row["frames"]) != {"38", "D7", "49", "RF"}:
            raise ValueError("Expected four device records: " + row["capture"])
        for device, frame in row["frames"].items():
            folder = Path(args.output)/"items"/row["capture"]/device
            folder.mkdir(parents=True, exist_ok=True)
            task = dict(capture=row["capture"], group=row["group"], calibration=row["calibration"],
                device=device, out=str(folder), input_paths={}, input_sha256={}, errors=[])
            for key in ("rgb", "depth", "metadata"):
                path = next((Path(root)/frame[key] for root in args.raw_roots
                             if (Path(root)/frame[key]).is_file()), None)
                if path is None:
                    task["errors"].append("Missing " + frame[key])
                    continue
                task["input_paths"][key] = str(path)
                actual = sha(path)
                task["input_sha256"][key] = actual
                if actual != frame[key+"_sha256"]:
                    task["errors"].append("Input fingerprint mismatch: " + str(path))
            if not task["errors"]:
                try:
                    rgb, depth = image(task["input_paths"]["rgb"]), image(task["input_paths"]["depth"])
                    if rgb.ndim != 3 or depth.ndim != 2 or depth.dtype != np.uint16:
                        raise ValueError("Expected RGB plus genuine single-channel uint16 depth")
                    lines = Path(task["input_paths"]["metadata"]).read_text().splitlines()
                    scale = next(float(line.split("=",1)[1]) for line in lines if line.startswith("depth_scale_mm="))
                    if not np.isfinite(scale) or scale <= 0:
                        raise ValueError("Invalid depth unit")
                    task["rgb_size"] = list(rgb.shape[:2])
                    task["depth_size"] = list(depth.shape)
                except Exception as exc:
                    task["errors"].append(str(exc))
            if task["errors"]:
                writej(folder/"rf_detr.json", dict(status="invalid_input", errors=task["errors"],
                    capture=task["capture"], device=device, group=row["group"]))
            tasks.append(task)
        if (index+1)%25 == 0 or index+1 == len(captures):
            print(json.dumps(dict(stage="preflight", captures=index+1, total=535)), flush=True)
    frozen = dict(source=args.manifest, source_sha256=sha(args.manifest), counts=counts,
        captures=535, views=len(tasks), frames=tasks, parameters=vars(args), script_sha256=sha(__file__))
    previous = Path(args.output)/"input_manifest.json"
    if previous.exists():
        old = json.loads(previous.read_text())
        if old["source_sha256"] != frozen["source_sha256"]:
            raise ValueError("Frozen input cohort changed; select another output directory")
    writej(previous, frozen)
    return tasks


def report(tasks, args, started):
    out = Path(args.output)
    view_rows, capture_rows, masks, sections = [], [], [], []
    records = []
    grouped = {}
    for task in tasks:
        grouped.setdefault(task["capture"], []).append(task)
    for index, (capture, views) in enumerate(grouped.items()):
        tiles, this_capture = [], []
        for task in views:
            record_path = Path(task["out"])/"rf_detr.json"
            record = json.loads(record_path.read_text()) if record_path.exists() else dict(status="not_run")
            record.update(capture=capture, group=task["group"], calibration=task["calibration"], device=task["device"])
            item = record.get("masks", {}).get("rf_detr")
            flags = list(item.get("flags", [])) if item else [record["status"]]
            try:
                rgb = image(task["input_paths"]["rgb"])
            except Exception:
                rgb = np.full((270,480,3),80,np.uint8)
            mask = np.zeros(rgb.shape[:2],np.uint8)
            if item:
                mask = image(item["path"])
                if mask.ndim != 2 or mask.shape != rgb.shape[:2] or mask.dtype != np.uint8 or not np.isin(mask,[0,255]).all():
                    raise ValueError("Invalid output mask format: " + item["path"])
                if sha(item["path"]) != item["sha256"]:
                    raise ValueError("Output mask fingerprint mismatch: " + item["path"])
            comparison = np.hstack([panel(rgb,None,task["device"]+" input"),
                panel(rgb,mask,"RF-DETR-Seg-L / "+record["status"])])
            save_image(Path(task["out"])/"comparison.jpg",comparison)
            tiles.append(comparison)
            stats = dict(capture=capture, group=task["group"], calibration=task["calibration"],
                device=task["device"], status=record["status"], nonempty=bool(mask.any()),
                candidates=len(record.get("candidates",[])), flags=";".join(flags),
                pixels=int(np.count_nonzero(mask)), seconds=record.get("seconds"),
                review_status="pending_visual_review", path=item["path"] if item else None)
            view_rows.append(stats); this_capture.append(stats); records.append(record)
            masks.append(dict(capture=capture, device=task["device"], path=item["path"] if item else None,
                coordinates="rgb", alignment="rgb_aligned", review_status="pending_visual_review",
                status=record["status"], flags=flags))
        relative="previews/"+capture+".jpg"
        save_image(out/relative,np.vstack(tiles))
        count_complete=sum(r["status"]=="complete" for r in this_capture)
        count_nonempty=sum(r["nonempty"] for r in this_capture)
        count_flagged=sum(bool(r["flags"]) for r in this_capture)
        stats=dict(capture=capture, group=views[0]["group"], calibration=views[0]["calibration"],
            devices=len(views), complete=count_complete, nonempty=count_nonempty,
            flagged=count_flagged, requires_review=bool(count_flagged or count_complete!=4 or count_nonempty!=4))
        capture_rows.append(stats)
        sections.append(f'<section data-group="{stats["group"]}" data-flag="{int(stats["requires_review"])}">'
            f'<h2>{html.escape(capture)} / {stats["group"]} / nonempty {count_nonempty}/4 / flagged {count_flagged}</h2>'
            f'<a href="{relative}"><img loading="lazy" src="{relative}"></a></section>')
        if (index+1)%25==0 or index+1==535:
            print(json.dumps(dict(stage="report",captures=index+1,total=535)),flush=True)
    statuses=dict(collections.Counter(r["status"] for r in view_rows))
    summary=dict(captures=len(capture_rows),views=len(view_rows),statuses=statuses,
        nonempty_views=sum(r["nonempty"] for r in view_rows),
        captures_with_four_nonempty_masks=sum(r["nonempty"]==4 for r in capture_rows),
        rule_flagged_views=sum(bool(r["flags"]) for r in view_rows),
        rule_flagged_captures=sum(r["requires_review"] for r in capture_rows),
        flags=dict(collections.Counter(f for r in view_rows for f in r["flags"].split(";") if f)),
        groups={g:dict(captures=sum(r["group"]==g for r in capture_rows),
            views=sum(r["group"]==g for r in view_rows),
            nonempty=sum(r["group"]==g and r["nonempty"] for r in view_rows)) for g in ("morning","afternoon")},
        elapsed_seconds=time.monotonic()-started,all_masks_provisional=True,no_accuracy_claim=True)
    writej(out/"summary.json",summary);writej(out/"results.json",records)
    writej(out/"masks.rf_detr.provisional.json",dict(masks=masks,
        warning="All candidates require visual review; nonempty is not segmentation accuracy."))
    csvout(out/"views.csv",view_rows);csvout(out/"captures.csv",capture_rows)
    csvout(out/"exceptions.csv",[r for r in view_rows if r["status"]!="complete" or r["flags"] or not r["nonempty"]])
    body='''<!doctype html><html lang="zh"><meta charset="utf-8"><title>535组 RF-DETR 鹅体 mask</title>
<style>body{font:16px/1.7 sans-serif;max-width:1100px;margin:30px auto;padding:0 20px}img{width:100%;max-width:960px;border:1px solid #ccc}h2{font-size:17px}.note{padding:15px;background:#fff3d4}select,input{font-size:16px;padding:8px;margin:6px}section[hidden]{display:none}</style>
<h1>535组 RF-DETR-Seg-L 鹅体 mask</h1><p>每行左侧为原图，右侧为原 RGB 坐标的二值 mask 叠加。计算在远端 GPU 执行。</p>
<p class="note">所有 mask 待人工复核，非空数量不是准确率。规则报警不能覆盖全部漏分或背景误入；没有人工真值，不报告 IoU 或体尺精度。本批尚未自动进入正式融合或表面一致性评价。</p>
<p>''' + html.escape(json.dumps(summary,ensure_ascii=False)) + '''</p>
<p><a href="captures.csv">逐采集表</a> · <a href="views.csv">逐视角表</a> · <a href="exceptions.csv">异常与规则报警</a></p>
<input id="q" placeholder="按采集时间搜索"><select id="g"><option value="">全部布局</option><option value="morning">上午</option><option value="afternoon">下午</option></select>
<label><input id="f" type="checkbox">仅规则报警或未完成采集</label><p id="n"></p>'''+"".join(sections)+'''
<script>function filter(){const q=document.getElementById('q'),g=document.getElementById('g'),f=document.getElementById('f');let n=0;for(const s of document.querySelectorAll('section')){const ok=s.textContent.includes(q.value)&&(!g.value||s.dataset.group===g.value)&&(!f.checked||s.dataset.flag==='1');s.hidden=!ok;if(ok)n++}document.getElementById('n').textContent='显示 '+n+' 组'}for(const id of ['q','g','f'])document.getElementById(id).addEventListener('input',filter);filter()</script></html>'''
    (out/"index.html").write_text(body,encoding="utf-8")
    print(json.dumps(summary),flush=True)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest",required=True)
    parser.add_argument("--raw-roots",nargs="+",required=True)
    parser.add_argument("--output",required=True)
    parser.add_argument("--rf-weights",required=True)
    parser.add_argument("--confidence",type=float,default=.15)
    parser.add_argument("--rf-resolution",type=int,default=504)
    parser.add_argument("--timeout",type=float,default=30)
    parser.add_argument("--resume",action="store_true")
    parser.add_argument("--report-only",action="store_true")
    args=parser.parse_args()
    for key in ("manifest","output","rf_weights"):
        setattr(args,key,str(Path(getattr(args,key)).resolve()))
    args.raw_roots=[str(Path(r).resolve()) for r in args.raw_roots]
    args.bi_size,args.roi_padding=1024,.15
    out=Path(args.output);out.mkdir(parents=True,exist_ok=True)
    lock=out/"run.lock"
    fd=os.open(lock,os.O_CREAT|os.O_EXCL|os.O_WRONLY,0o600)
    os.write(fd,str(os.getpid()).encode());os.close(fd)
    signal.signal(signal.SIGTERM,lambda *_: (_ for _ in ()).throw(KeyboardInterrupt()))
    started=time.monotonic()
    try:
        os.environ.setdefault("HF_HOME",str(out/"hf_cache"))
        os.environ.setdefault("RF_HOME",str(out/"rf_cache"))
        tasks=prepare(args)
        if not args.report_only:
            stage_run("rf_detr",[r for r in tasks if not r["errors"]],args,
                dict(weights_sha256=sha(args.rf_weights),batch_script_sha256=sha(__file__)))
        report(tasks,args,started)
    finally:
        lock.unlink(missing_ok=True)


if __name__=="__main__":main()
