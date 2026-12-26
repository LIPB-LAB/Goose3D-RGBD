#!/usr/bin/env python3
"""Visually screen hard-label proposals and extend the frozen fine-tuning dataset."""
import argparse
import collections
import json
from pathlib import Path
import shutil

import numpy as np
from PIL import Image, ImageDraw
from prepare_goose_mask_finetune import writej, digest, split_for, rle_encode, rle_decode


def review(a):
    base=Path(a.base);root=base/"hard_label_proposals"
    proposals=json.loads((root/"results.json").read_text())
    extras=collections.defaultdict(list)
    wanted=[r for r in proposals if r["reasons"]=="empty_mask"]
    for r in proposals:
        if "relative_small_mask" in r["reasons"]:
            extras[(r["group"],r["device"])].append(r)
    for values in extras.values():
        indices=np.arange(len(values))
        wanted.extend(values[i] for i in indices)
    wanted.sort(key=lambda r:(r["capture"],r["device"]))
    pool=[]
    for r in wanted:
        if not r["selected"]:continue
        # This is a label proposal, never an automatic production-mask expansion.
        # Agreeing transformations may recover different visible appendages.
        seed=np.asarray(Image.open(r["selected"]["path"]))>0
        combined=seed.copy();support=[]
        for c in r["candidates"]:
            m=np.asarray(Image.open(c["path"]))>0
            overlap=np.count_nonzero(m & seed)/max(np.count_nonzero(m | seed),1)
            ratio=m.sum()/max(seed.sum(),1)
            if overlap>=.7 and .65<=ratio<=1.4 and c["confidence"]>=.12:
                combined|=m;support.append(c["path"])
        proposed=Path(r["selected"]["path"]).parent/"consensus_union_proposal.png"
        Image.fromarray(combined.astype(np.uint8)*255).save(proposed)
        pool.append(dict(id=len(pool),capture=r["capture"],device=r["device"],group=r["group"],
            split=split_for(r["capture"]),rgb=r["input_paths"]["rgb"],
            mask=str(proposed),rgb_sha256=r["input_sha256"]["rgb"],
            mask_sha256=digest(proposed),reasons=r["reasons"],
            label_type="screened_multi_transform_pseudo_label",review="pending",
            seed_mask=r["selected"]["path"],support=support,requires_review=True,
            teacher_resolution=1008,teacher_rotation=r["selected"]["rotation"],teacher_mode=r["selected"]["mode"]))
    folder=root/"review";folder.mkdir(exist_ok=True)
    for start in range(0,len(pool),8):
        sheet=Image.new("RGB",(1800,1440),"#ddd")
        for j,r in enumerate(pool[start:start+8]):
            im=Image.open(r["rgb"]).convert("RGB");m=np.asarray(Image.open(r["mask"]))>0
            y,x=np.where(m);padx=max(100,int((x.max()-x.min())*.25));pady=max(100,int((y.max()-y.min())*.2))
            box=(max(0,x.min()-padx),max(0,y.min()-pady),min(im.width,x.max()+padx),min(im.height,y.max()+pady))
            overlay=np.asarray(im).copy();overlay[m]=(.45*overlay[m]+.55*np.array([0,255,75])).astype(np.uint8)
            tile=Image.new("RGB",(900,360),"white")
            for col,v in enumerate([im,im.crop(box),Image.fromarray(overlay).crop(box)]):
                v.thumbnail((295,320));tile.paste(v,(col*300+(295-v.width)//2,35))
            ImageDraw.Draw(tile).text((5,4),f'{r["id"]:03d} {r["device"]} {r["split"]} {r["capture"][17:]} / {r["reasons"]}',fill="black")
            sheet.paste(tile,((j%2)*900,(j//2)*360))
        sheet.save(folder/f"page_{start//8+1:02d}.jpg",quality=93)
    writej(root/"review_pool.json",pool)
    print(dict(pool=len(pool),splits=dict(collections.Counter(r["split"] for r in pool))))


def export(a):
    base,out=Path(a.base),Path(a.output)
    decisions=json.loads(Path(a.decisions).read_text())
    pool=json.loads((base/"hard_label_proposals/review_pool.json").read_text())
    accepted=set(decisions["accepted_ids"])
    assert accepted.issubset({r["id"] for r in pool})
    added=[dict(r,review="assistant_visually_screened_pseudo_label") for r in pool if r["id"] in accepted]
    out.mkdir(parents=True,exist_ok=True)
    if (out/"dataset").exists():raise FileExistsError("Do not overwrite a dataset")
    shutil.copytree(base/"dataset",out/"dataset")
    labels=json.loads((base/"accepted_labels.json").read_text())
    for split in ("train","valid","test"):
        folder=out/"dataset"/split;f=folder/"_annotations.coco.json";coco=json.loads(f.read_text())
        for r in [r for r in added if r["split"]==split]:
            assert digest(r["rgb"])==r["rgb_sha256"] and digest(r["mask"])==r["mask_sha256"]
            rgb=Image.open(r["rgb"]);m=np.asarray(Image.open(r["mask"]))>0
            assert m.shape==(rgb.height,rgb.width) and m.any()
            rle=rle_encode(m);assert np.array_equal(rle_decode(rle),m)
            y,x=np.where(m);idx=max(r["id"] for r in coco["images"])+1
            name=r["capture"]+"__"+r["device"]+".jpg"
            assert not (folder/name).exists()
            shutil.copy2(r["rgb"],folder/name)
            coco["images"].append(dict(id=idx,file_name=name,height=rgb.height,width=rgb.width))
            coco["annotations"].append(dict(id=idx,image_id=idx,category_id=1,iscrowd=0,segmentation=rle,
                area=int(m.sum()),bbox=[int(x.min()),int(y.min()),int(x.max()-x.min()+1),int(y.max()-y.min()+1)]))
        writej(f,coco)
    labels.extend(added);split_by_block=collections.defaultdict(set)
    for r in labels:split_by_block[r["capture"].rsplit("-",2)[0]].add(r["split"])
    assert all(len(s)==1 for s in split_by_block.values())
    writej(out/"accepted_labels.json",labels)
    writej(out/"label_decisions.json",dict(base_decisions_sha256=digest(base/"label_decisions.json"),hard_decisions=decisions))
    writej(out/"dataset_verification.json",dict(images=len(labels),added_hard=len(added),
        splits=dict(collections.Counter(r["split"] for r in labels)),
        one_minute_blocks_disjoint=True,rle_round_trip=True,label_type="screened_pseudo_labels_not_ground_truth"))
    print((out/"dataset_verification.json").read_text())


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage",choices=["review","export"])
    p.add_argument("--base",required=True);p.add_argument("--output");p.add_argument("--decisions")
    a=p.parse_args();review(a) if a.stage=="review" else export(a)
