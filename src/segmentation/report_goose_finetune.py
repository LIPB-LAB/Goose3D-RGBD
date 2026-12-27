#!/usr/bin/env python3
"""Audit before/after experiments and report pseudo-label agreement separately from accuracy."""
import argparse
import collections
import csv
import json
from pathlib import Path

import numpy as np
from PIL import Image
from prepare_goose_mask_finetune import digest, split_for, writej


def load_results(root):
    return {(r["capture"],r["device"]):r for r in json.loads((root/"results.json").read_text())}


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--baseline",required=True);p.add_argument("--round1",required=True);p.add_argument("--round2",required=True)
    a=p.parse_args();baseline,r1,r2=map(Path,(a.baseline,a.round1,a.round2))
    roots=[baseline,r1/"evaluation_535",r2/"evaluation_535"]
    names=["pretrained","good_pseudo_finetune","hard_pseudo_finetune"]
    records=[load_results(root) for root in roots]
    keys=set(records[0]);assert len(keys)==2140 and all(set(r)==keys for r in records)
    tasks={(t["capture"],t["device"]):t for t in json.loads((baseline/"input_manifest.json").read_text())["frames"]}
    labels=json.loads((r2/"accepted_labels.json").read_text())
    splits=collections.defaultdict(set)
    for r in labels:splits[r["capture"].rsplit("-",2)[0]].add(r["split"])
    assert all(len(s)==1 for s in splits.values())
    hard={(r["capture"],r["device"]):r for r in csv.DictReader((r1/"priority_147.csv").open(encoding="utf-8-sig"))}
    rows=[];audits={}
    for name,root,data in zip(names,roots,records):
        checked=0;zeros=0
        for key,r in data.items():
            m=r.get("masks",{}).get("rf_detr")
            if r["status"]!="complete" or not m:continue
            mask=np.asarray(Image.open(m["path"]))
            assert mask.shape==tuple(tasks[key]["rgb_size"])
            assert mask.ndim==2 and mask.dtype==np.uint8 and np.isin(mask,[0,255]).all()
            assert digest(m["path"])==m["sha256"]
            assert int(np.count_nonzero(mask))==m["pixels"]
            checked+=1;zeros+=not mask.any()
        summary=json.loads((root/"summary.json").read_text())
        rows.append(dict(model=name,views=len(data),nonempty=summary["nonempty_views"],empty=2140-summary["nonempty_views"],
            four_nonempty_captures=summary["captures_with_four_nonempty_masks"],
            absolute_small=summary["flags"].get("small_mask",0),verified_masks=checked,
            recovered_original_empty=sum(records[0][k]["masks"]["rf_detr"]["pixels"]==0 and data[k]["masks"]["rf_detr"]["pixels"]>0 for k in keys),
            lost_original_nonempty=sum(records[0][k]["masks"]["rf_detr"]["pixels"]>0 and data[k]["masks"]["rf_detr"]["pixels"]==0 for k in keys)))
        audits[name]=dict(binary_masks_checked=checked,zeros=zeros)
    with (r2/"ablation.csv").open("w",newline="",encoding="utf-8-sig") as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    test_rows=[]
    for r in labels:
        if r["split"]!="test":continue
        key=(r["capture"],r["device"])
        label_path=Path(r["mask"])
        if not label_path.is_absolute():label_path=baseline.resolve().parents[1]/label_path
        assert digest(label_path)==r["mask_sha256"]
        truth=np.asarray(Image.open(label_path))>0
        for name,data in zip(names,records):
            mask=np.asarray(Image.open(data[key]["masks"]["rf_detr"]["path"]))>0
            intersection=np.count_nonzero(mask&truth);union=np.count_nonzero(mask|truth)
            test_rows.append(dict(capture=key[0],device=key[1],model=name,
                pseudo_iou=intersection/max(union,1),pseudo_foreground_recall=intersection/max(truth.sum(),1),
                label_type=r.get("label_type","model_pseudo_label")))
    with (r2/"test_pseudo_agreement.csv").open("w",newline="",encoding="utf-8-sig") as f:
        w=csv.DictWriter(f,fieldnames=list(test_rows[0]));w.writeheader();w.writerows(test_rows)
    priority_rows=[]
    for key,r in hard.items():
        current=records[2][key];m=current["masks"]["rf_detr"]
        priority_rows.append(dict(capture=key[0],device=key[1],reasons=r["reasons"],split=split_for(key[0]),
            original_pixels=records[0][key]["masks"]["rf_detr"]["pixels"],new_pixels=m["pixels"],
            reference_area_fraction=r["reference_area_fraction"],new_area_fraction=m["area_fraction"],
            still_relative_small=m["area_fraction"]<.65*float(r["reference_area_fraction"]),
            review="pending_visible_anatomy_review",path=m["path"]))
    with (r2/"priority_147_after.csv").open("w",newline="",encoding="utf-8-sig") as f:
        w=csv.DictWriter(f,fieldnames=list(priority_rows[0]));w.writeheader();w.writerows(priority_rows)
    writej(r2/"audit.json",dict(models=audits,views=2140,captures=535,
        label_splits=dict(collections.Counter(r["split"] for r in labels)),
        one_minute_blocks_disjoint=True,ground_truth_available=False,
        pseudo_agreement_not_accuracy=True,original_data_modified=False))
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig,axes=plt.subplots(1,2,figsize=(10,3.5))
    for name,root in (("Good labels",r1),("Good + hard labels",r2)):
        log=list(csv.DictReader((root/"training/metrics.csv").open()))
        train=[r for r in log if r.get("train/loss")];val=[r for r in log if r.get("val/segm_mAP_50_95")]
        axes[0].plot([int(r["epoch"])+1 for r in train],[float(r["train/loss"]) for r in train],label=name)
        axes[1].plot([int(r["epoch"])+1 for r in val],[float(r["val/segm_mAP_50_95"]) for r in val],label=name)
    axes[0].set(xlabel="Epoch",ylabel="Training loss")
    axes[1].set(xlabel="Epoch",ylabel="Validation mask AP vs pseudo-labels",ylim=(0,1.02))
    for ax in axes:ax.grid(alpha=.2);ax.legend()
    fig.suptitle("Pseudo-label fitting curves; not segmentation ground-truth accuracy")
    fig.tight_layout();fig.savefig(r2/"training_curves.png",dpi=180);plt.close(fig)
    table="| 模型 | 非空 | 空mask | 四路非空组 | 原空mask恢复非空 | 原非空变空 |\n|---|---:|---:|---:|---:|---:|\n"
    for row in rows:
        table+=f'| {row["model"]} | {row["nonempty"]} | {row["empty"]} | {row["four_nonempty_captures"]} | {row["recovered_original_empty"]} | {row["lost_original_nonempty"]} |\n'
    text='''# 鹅体分割模型微调实验

同一535组、2140视角，对比原始RF-DETR-Seg-L、仅好样本微调、加入难例标签后的微调。三者推理均为504分辨率、阈值0.15，无SAM。新模型实际更新编码器、分割头及分类头，参数更新证据见training/parameter_update_verification.json。

'''+table+'''
“非空”只表示生成了前景，不代表可见头颈、身体、喙脚完整，也不代表排除了全部笼架或人物。所有输出保持待复核状态；没有自动进入融合。

第一轮：86个筛查伪标签（48训练、14验证、24测试）。第二轮：新增110个筛查难例标签，合计196个（130训练、23验证、43测试）。按一分钟采集块划分，禁止同组相机或同一时间块跨集合。第二轮训练从相同官方初始化开始，保留第一轮作为对照。

难例标签采用同一预训练模型的1008分辨率、上下文裁剪和旋转候选，筛查一致候选并集作为标注建议，逐页检查后排除37个不可靠建议。并集只用于待审核的标签建议，不是部署时自动扩大mask。标签仍为近似伪标签；没有逐像素人工真值，不能将验证AP、test_pseudo_agreement.csv里的IoU和召回解释为真实分割精度。全量表包含训练采集上的部署修复结果；泛化讨论只能使用独立测试采集，并说明伪标签局限。

- [原模型与第二轮微调的535组对比](evaluation_535/compare.html)
- [147个优先视角的状态](priority_147_after.csv)
- [三模型对照表](ablation.csv)
- [训练曲线](training_curves.png)
- [数据与输出核验](audit.json)

目标为分完整可见鹅体，允许画面截断和完全遮挡处缺失。小mask有时来自真实画面截断，不能为了增加点数补出画面外身体。原始RGB、深度、历史SAM结果和原标定均未修改。

论文贡献应由领域适配策略和对照实验支撑，不能仅凭使用现有模型的微调API就宣称新网络方法。当前已实现筛查伪标签、难例迭代训练及受控对比；若要报告正式精度，还需要独立人工逐像素标注与完整性评价。
'''
    (r2/"report.md").write_text(text)
    print(json.dumps(rows),flush=True)


if __name__=="__main__":main()
