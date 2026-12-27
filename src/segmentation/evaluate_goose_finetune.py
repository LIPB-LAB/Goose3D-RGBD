#!/usr/bin/env python3
"""Evaluate the actual fine-tuned checkpoint at the original inference settings."""
import argparse
import csv
import hashlib
import json
import multiprocessing as mp
from pathlib import Path
import queue
import time
import traceback

from trial_goose_yoloe_masks import image, panel, save_image, sha, stop, writej
from trial_goose_mask_models import infer_rf
from run_goose_rf_detr_batch import report


def worker(inbox, results, args):
    try:
        import torch
        from rfdetr import RFDETRSegLarge
        torch.set_num_threads(1)
        model=RFDETRSegLarge.from_checkpoint(args.weights,trust_checkpoint=True,device="cuda",resolution=args.rf_resolution)
        if model.model_config.num_classes!=1:
            raise ValueError("Expected one-class fine-tuned goose model")
        results.put(("ready",dict(num_classes=1,class_names=model.class_names)))
        while True:
            task=inbox.get()
            if task is None:
                break
            try:
                results.put(("result",infer_rf(model,[0],task,args)))
            except Exception:
                results.put(("result",dict(status="failed",error=traceback.format_exc())))
    except BaseException:
        results.put(("fatal",traceback.format_exc()))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--source",required=True)
    p.add_argument("--weights",required=True)
    p.add_argument("--output",required=True)
    p.add_argument("--confidence",type=float,default=.15)
    p.add_argument("--rf-resolution",type=int,default=504)
    p.add_argument("--timeout",type=float,default=30)
    p.add_argument("--resume",action="store_true")
    p.add_argument("--limit",type=int)
    a=p.parse_args();started=time.monotonic()
    source,out=Path(a.source),Path(a.output)
    out.mkdir(parents=True,exist_ok=True)
    manifest=json.loads((source/"input_manifest.json").read_text())
    tasks=manifest["frames"][:a.limit] if a.limit else manifest["frames"]
    weight_sha=sha(a.weights)
    summary_file=Path(a.weights).parent/"training_summary.json"
    training=json.loads(summary_file.read_text())
    if training["status"]!="complete" or weight_sha!=training["sha256"]:
        raise ValueError("Fine-tuned checkpoint is not verified against the training summary")
    for task in tasks:
        task["out"]=str(out/"items"/task["capture"]/task["device"])
        Path(task["out"]).mkdir(parents=True,exist_ok=True)
    writej(out/"input_manifest.json",dict(manifest,frames=tasks,
        evaluation=dict(weights=a.weights,weight_sha256=weight_sha,confidence=a.confidence,
            resolution=a.rf_resolution,script_sha256=sha(__file__),same_inputs_as_baseline=True)))
    ctx=mp.get_context("spawn");process=None;diff=[]
    try:
        for i,task in enumerate(tasks):
            fingerprint=hashlib.sha256(json.dumps(dict(inputs=task["input_sha256"],weights=weight_sha,
                confidence=a.confidence,resolution=a.rf_resolution,script=sha(__file__)),sort_keys=True).encode()).hexdigest()
            path=Path(task["out"])/"rf_detr.json"
            result=json.loads(path.read_text()) if path.exists() else {}
            cached=(a.resume and result.get("fingerprint")==fingerprint and result.get("status")=="complete"
                and all(Path(m["path"]).is_file() and sha(m["path"])==m["sha256"] for m in result.get("masks",{}).values()))
            if not cached:
                # Validate actual RGB, true depth and metadata rather than trusting cached path names.
                for key,path_in in task["input_paths"].items():
                    if sha(path_in)!=task["input_sha256"][key]:
                        raise ValueError("Input changed: "+path_in)
                if process is None:
                    inbox,results=ctx.Queue(),ctx.Queue()
                    process=ctx.Process(target=worker,args=(inbox,results,a));process.start()
                    kind,payload=results.get(timeout=180)
                    if kind!="ready":
                        raise RuntimeError(payload)
                    writej(out/"model.json",payload)
                inbox.put(task)
                try:
                    kind,result=results.get(timeout=a.timeout)
                    if kind!="result":raise RuntimeError(result)
                except queue.Empty:
                    stop(process);process=None
                    result=dict(status="timeout",seconds=a.timeout)
                result.update(capture=task["capture"],device=task["device"],group=task["group"],
                    input_sha256=task["input_sha256"],fingerprint=fingerprint,
                    review_status="pending_visual_review",weights_sha256=weight_sha)
                for mask in result.get("masks",{}).values():mask["sha256"]=sha(mask["path"])
                writej(path,result)
            print(json.dumps(dict(done=i+1,total=len(tasks),status=result.get("status"),cached=cached)),flush=True)
    finally:
        if process is not None and process.is_alive():
            inbox.put(None);process.join(5)
        stop(process)
    report(tasks,a,started)
    captures={}
    for task in tasks:
        capture,device=task["capture"],task["device"]
        old=json.loads((source/"items"/capture/device/"rf_detr.json").read_text())
        new=json.loads((out/"items"/capture/device/"rf_detr.json").read_text())
        m0=old["masks"]["rf_detr"];m1=new.get("masks",{}).get("rf_detr",{})
        rgb=image(task["input_paths"]["rgb"])
        before=image(m0["path"]);after=image(m1["path"]) if m1 else before*0
        tile=__import__("numpy").hstack([panel(rgb,None,device+" RGB"),panel(rgb,before,"Pretrained"),panel(rgb,after,"Fine-tuned")])
        captures.setdefault(capture,[]).append(tile)
        diff.append(dict(capture=capture,device=device,group=task["group"],status=new["status"],
            old_pixels=m0["pixels"],new_pixels=m1.get("pixels",0),
            area_ratio=m1.get("pixels",0)/max(m0["pixels"],1),
            old_confidence=(old.get("selected") or {}).get("confidence",0),
            new_confidence=(new.get("selected") or {}).get("confidence",0),
            flags=";".join(m1.get("flags",[]))))
    sections=[]
    for capture,tiles in captures.items():
        name="comparison/"+capture+".jpg"
        save_image(out/name,__import__("numpy").vstack(tiles))
        sections.append(f'<section><h2>{capture}</h2><a href="{name}"><img loading="lazy" src="{name}"></a></section>')
    with (out/"before_after.csv").open("w",newline="",encoding="utf-8-sig") as f:
        w=csv.DictWriter(f,fieldnames=list(diff[0]));w.writeheader();w.writerows(diff)
    comparison=dict(views=len(diff),old_empty=sum(r["old_pixels"]==0 for r in diff),
        new_empty=sum(r["new_pixels"]==0 for r in diff),
        recovered_nonempty=sum(r["old_pixels"]==0 and r["new_pixels"]>0 for r in diff),
        lost_nonempty=sum(r["old_pixels"]>0 and r["new_pixels"]==0 for r in diff),
        note="Nonempty, confidence and area gains do not prove anatomical completeness. Visual review required.")
    writej(out/"before_after_summary.json",comparison)
    (out/"compare.html").write_text('<!doctype html><meta charset="utf-8"><title>鹅体模型微调前后对比</title><style>body{max-width:1500px;margin:30px auto;font:16px sans-serif}img{width:100%}h2{font-size:17px}</style><h1>RF-DETR-Seg-L 真实微调前后</h1><p>左：原图；中：原预训练模型；右：微调模型。相同RGB、阈值0.15、分辨率504。全部结果待复核；面积增大不等于完整。</p><pre>'+json.dumps(comparison,ensure_ascii=False,indent=2)+'</pre>'+''.join(sections))
    print(json.dumps(comparison),flush=True)


if __name__=="__main__":main()
