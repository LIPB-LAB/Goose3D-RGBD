#!/usr/bin/env python3
"""Render native-coordinate predictions for visible-anatomy screening."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--baseline",required=True);p.add_argument("--experiment",required=True);p.add_argument("--priorities",required=True)
    a=p.parse_args();base,root=Path(a.baseline),Path(a.experiment)
    tasks={(r["capture"],r["device"]):r for r in json.loads((base/"input_manifest.json").read_text())["frames"]}
    rows=list(csv.DictReader(Path(a.priorities).open(encoding="utf-8-sig")))
    wanted={(r["capture"],r["device"]):r["reasons"] for r in rows}
    labels=json.loads((root/"accepted_labels.json").read_text())
    trained={(r["capture"],r["device"]) for r in labels if r["split"]=="train"}
    for r in labels:
        if r["split"]=="test":wanted.setdefault((r["capture"],r["device"]),"healthy_test_control")
    folder=root/"priority_review";folder.mkdir(exist_ok=True)
    index=[]
    for key,reason in sorted(wanted.items()):
        task=tasks[key];f=root/"evaluation_535/items"/key[0]/key[1]/"rf_detr.json"
        pred=json.loads(f.read_text());path=pred["masks"]["rf_detr"]["path"]
        index.append(dict(id=len(index),capture=key[0],device=key[1],rgb=task["input_paths"]["rgb"],
            mask=path,reason=reason,used_for_training=key in trained))
    for start in range(0,len(index),8):
        sheet=Image.new("RGB",(1800,1440),"#ddd")
        for j,r in enumerate(index[start:start+8]):
            rgb=Image.open(r["rgb"]).convert("RGB");m=np.asarray(Image.open(r["mask"]))>0
            if m.any():
                y,x=np.where(m);px=max(100,int((x.max()-x.min())*.25));py=max(100,int((y.max()-y.min())*.2))
                box=(max(0,x.min()-px),max(0,y.min()-py),min(rgb.width,x.max()+px),min(rgb.height,y.max()+py))
            else:box=(0,0,rgb.width,rgb.height)
            overlay=np.asarray(rgb).copy();overlay[m]=(.45*overlay[m]+.55*np.array([0,255,75])).astype(np.uint8)
            tile=Image.new("RGB",(900,360),"white")
            for col,im in enumerate([rgb,rgb.crop(box),Image.fromarray(overlay).crop(box)]):
                im.thumbnail((295,320));tile.paste(im,(col*300+(295-im.width)//2,35))
            ImageDraw.Draw(tile).text((4,4),f'{r["id"]:03d} {r["device"]} {r["capture"][17:]} trained={r["used_for_training"]} / {r["reason"]}',fill="black")
            sheet.paste(tile,((j%2)*900,(j//2)*360))
        sheet.save(folder/f"page_{start//8+1:02d}.jpg",quality=93)
    (folder/"index.json").write_text(json.dumps(index,ensure_ascii=False,indent=2))
    pages=[f'<a href="page_{i+1:02d}.jpg"><img loading="lazy" src="page_{i+1:02d}.jpg"></a>' for i in range((len(index)+7)//8)]
    (folder/"index.html").write_text('<!doctype html><meta charset="utf-8"><title>难例与独立测试视角复核</title><style>body{max-width:1800px;margin:25px auto;font:16px sans-serif}img{width:100%}</style><h1>147个优先视角 + 独立测试健康样本</h1><p>每例：完整原图、局部原图、微调模型mask。trained表示该图是否用于第二轮训练。小mask可能对应真实截断；标签和模型边界均需复核。</p>'+''.join(pages))
    print(dict(views=len(index),pages=len(pages)))


if __name__=="__main__":main()
