#!/usr/bin/env python3
"""Probe fine-tuned boundary failures at higher resolution without changing weights."""
import argparse
import json
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np
from PIL import Image
from trial_goose_yoloe_masks import image, save_image, sha, writej
from trial_goose_mask_models import infer_rf


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--experiment",required=True);p.add_argument("--baseline",required=True)
    p.add_argument("--ids",nargs="+",type=int,required=True);p.add_argument("--resolution",type=int,default=1008)
    a=p.parse_args();root=Path(a.experiment);out=root/"resolution_probe";out.mkdir(exist_ok=True)
    summary=json.loads((root/"training/training_summary.json").read_text());weights=summary["best"]
    assert sha(weights)==summary["sha256"]
    from rfdetr import RFDETRSegLarge
    import torch
    torch.set_num_threads(1)
    model=RFDETRSegLarge.from_checkpoint(weights,trust_checkpoint=True,device="cuda",resolution=a.resolution)
    pool=json.loads((root/"priority_review/index.json").read_text())
    tasks={(r["capture"],r["device"]):r for r in json.loads((Path(a.baseline)/"input_manifest.json").read_text())["frames"]}
    rows=[]
    for idx in a.ids:
        r=pool[idx];task=dict(tasks[(r["capture"],r["device"])])
        task["out"]=str(out/f"{idx:03d}");Path(task["out"]).mkdir(exist_ok=True)
        result=infer_rf(model,[0],task,SimpleNamespace(confidence=.15))
        writej(Path(task["out"])/"result.json",result)
        rgb=image(task["input_paths"]["rgb"]);m0=image(r["mask"]);m1=image(result["masks"]["rf_detr"]["path"])
        union=(m0>0)|(m1>0);y,x=np.where(union)
        box=(max(0,x.min()-100),max(0,y.min()-100),min(rgb.shape[1],x.max()+100),min(rgb.shape[0],y.max()+100))
        tiles=[]
        for name,m in [("RGB",None),("Fine-tuned 504",m0),("Fine-tuned 1008",m1)]:
            v=rgb.copy()
            if m is not None:
                keep=m>0;v[keep]=(.45*v[keep]+.55*np.array([75,255,0])).astype(np.uint8)
            x0,y0,x1,y1=box;v=cv2.cvtColor(v[y0:y1,x0:x1],cv2.COLOR_BGR2RGB)
            im=Image.fromarray(v);im.thumbnail((470,500));tile=Image.new("RGB",(480,540),"white");tile.paste(im,((480-im.width)//2,35))
            __import__("PIL.ImageDraw",fromlist=["Draw"]).Draw(tile).text((5,5),f'{idx:03d} {name}',fill="black");tiles.append(tile)
        canvas=Image.new("RGB",(1440,540),"white")
        for j,tile in enumerate(tiles):canvas.paste(tile,(j*480,0))
        canvas.save(out/f"{idx:03d}.jpg",quality=92)
        rows.append(dict(id=idx,capture=r["capture"],device=r["device"],pixels504=int((m0>0).sum()),pixels1008=int((m1>0).sum())))
        print(idx,flush=True)
    writej(out/"probe.json",dict(weights_sha256=summary["sha256"],resolution=a.resolution,confidence=.15,rows=rows,script_sha256=sha(__file__)))


if __name__=="__main__":main()
