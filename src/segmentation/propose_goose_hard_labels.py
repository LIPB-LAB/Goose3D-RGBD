#!/usr/bin/env python3
"""Propose hard-case labels for visual screening before a second fine-tune (no SAM)."""
import argparse
import collections
import csv
import hashlib
import json
from pathlib import Path
import time

import cv2
import numpy as np
from PIL import Image
from trial_goose_yoloe_masks import image, save_image, sha, writej, panel
from trial_goose_mask_models import mask_info


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--source",required=True)
    p.add_argument("--priorities",required=True)
    p.add_argument("--weights",required=True)
    p.add_argument("--output",required=True)
    p.add_argument("--resolution",type=int,default=1008)
    a=p.parse_args()
    import torch
    from rfdetr import RFDETRSegLarge
    torch.set_num_threads(1)
    if hashlib.md5(Path(a.weights).read_bytes()).hexdigest()!="275f7b094909544ed2841c94a677d07e":
        raise ValueError("Official pretrained checksum mismatch")
    model=RFDETRSegLarge(pretrain_weights=a.weights,device="cuda",resolution=a.resolution,trust_checkpoint=True)
    source,out=Path(a.source),Path(a.output);out.mkdir(parents=True,exist_ok=True)
    frames={(r["capture"],r["device"]):r for r in json.loads((source/"input_manifest.json").read_text())["frames"]}
    old=json.loads((source/"results.json").read_text())
    boxes=collections.defaultdict(list)
    for r in old:
        s=r.get("selected")
        if s and s["confidence"]>=.8 and s["valid_depth_fraction"]>=.8:
            boxes[(r["group"],r["device"])].append(s["box"])
    rois={}
    for key,values in boxes.items():
        box=np.asarray(values);lo=np.quantile(box[:,:2],.02,axis=0);hi=np.quantile(box[:,2:],.98,axis=0)
        margin=(hi-lo)*.2
        rois[key]=np.r_[lo-margin,hi+margin]
    priorities=list(csv.DictReader(Path(a.priorities).open(encoding="utf-8-sig")))
    results=[]
    signature=dict(weight=sha(a.weights),script=sha(__file__),resolution=a.resolution,threshold=.05,
        priorities_sha256=sha(a.priorities),source_sha256=sha(source/"results.json"))
    writej(out/"parameters.json",signature)
    for i,row in enumerate(priorities):
        task=frames[(row["capture"],row["device"])];folder=out/"items"/row["capture"]/row["device"]
        folder.mkdir(parents=True,exist_ok=True)
        fingerprint=hashlib.sha256(json.dumps(dict(signature,inputs=task["input_sha256"]),sort_keys=True).encode()).hexdigest()
        dest=folder/"proposal.json"
        if dest.exists():
            cached=json.loads(dest.read_text())
            if cached.get("fingerprint")==fingerprint:
                results.append(cached);continue
        rgb=image(task["input_paths"]["rgb"]);h,w=rgb.shape[:2]
        if sha(task["input_paths"]["rgb"])!=task["input_sha256"]["rgb"]:
            raise ValueError("RGB changed")
        region=rois[(task["group"],task["device"])].copy()
        region[[0,2]]=region[[0,2]].clip(0,w);region[[1,3]]=region[[1,3]].clip(0,h)
        region=region.round().astype(int).tolist()
        candidates=[];started=time.monotonic()
        for mode,box in (("full",[0,0,w,h]),("context",region)):
            x0,y0,x1,y1=box;crop=rgb[y0:y1,x0:x1]
            for rotation in range(4):
                inp=np.ascontiguousarray(np.rot90(crop,rotation))
                pred=model.predict(Image.fromarray(cv2.cvtColor(inp,cv2.COLOR_BGR2RGB)),threshold=.05)
                local=[]
                if pred.mask is None:continue
                for j in range(len(pred)):
                    if int(pred.class_id[j])!=16:continue
                    m=(np.asarray(pred.mask[j])>.5).astype(np.uint8)*255
                    if m.shape!=inp.shape[:2]:m=cv2.resize(m,(inp.shape[1],inp.shape[0]),interpolation=cv2.INTER_NEAREST)
                    m=np.ascontiguousarray(np.rot90(m,-rotation))
                    full=np.zeros((h,w),np.uint8);full[y0:y1,x0:x1]=m
                    info=mask_info(full,task)
                    if not .008<=info["area_fraction"]<=.4 or info["valid_depth_fraction"]<.6:continue
                    local.append((float(pred.confidence[j])*np.sqrt(info["pixels"])*info["valid_depth_fraction"],j,full,info))
                for score,j,m,info in sorted(local,key=lambda r:r[0],reverse=True)[:2]:
                    path=folder/f"{mode}_r{rotation}_{j}.png";save_image(path,m)
                    candidates.append(dict(path=str(path),sha256=sha(path),mode=mode,rotation=rotation,
                        confidence=float(pred.confidence[j]),score=score,**info))
        candidates.sort(key=lambda r:r["score"],reverse=True)
        chosen=candidates[0] if candidates else None
        result=dict(capture=task["capture"],device=task["device"],group=task["group"],
            input_paths=task["input_paths"],input_sha256=task["input_sha256"],
            candidates=candidates,selected=chosen,review="pending",fingerprint=fingerprint,
            reasons=row["reasons"],seconds=time.monotonic()-started)
        writej(dest,result);results.append(result)
        mask=image(chosen["path"]) if chosen else np.zeros((h,w),np.uint8)
        before=image(source/"items"/task["capture"]/task["device"]/"rf_detr.png")
        save_image(folder/"proposal.jpg",np.hstack([panel(rgb,None,"RGB"),panel(rgb,before,"Original"),panel(rgb,mask,"Label proposal / REVIEW")]))
        print(json.dumps(dict(done=i+1,total=len(priorities),candidates=len(candidates),nonempty=bool(chosen))),flush=True)
    writej(out/"results.json",results)
    print(json.dumps(dict(views=len(results),proposed=sum(bool(x["selected"]) for x in results))),flush=True)


if __name__=="__main__":main()
