#!/usr/bin/env python3
"""Fine-tune RF-DETR-Seg-L on reviewed goose pseudo-labels; keep experiment provenance."""
import argparse
import hashlib
import importlib.metadata
import json
from pathlib import Path
import time


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--experiment",required=True)
    p.add_argument("--weights",required=True)
    p.add_argument("--epochs",type=int,default=30)
    p.add_argument("--resume")
    a=p.parse_args()
    import torch
    from rfdetr import RFDETRSegLarge
    from rfdetr.assets.coco_classes import COCO_CLASSES
    torch.set_num_threads(2)
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU required for this experiment")
    root=Path(a.experiment).resolve(); output=root/"training"
    output.mkdir(exist_ok=True)
    if (output/"training_summary.json").exists() and not a.resume:
        raise FileExistsError("Completed experiment exists; use a new output directory")
    labels=json.loads((root/"accepted_labels.json").read_text())
    split_captures={s:{r["capture"] for r in labels if r["split"]==s} for s in ("train","valid","test")}
    assert not(split_captures["train"] & split_captures["valid"])
    assert not(split_captures["train"] & split_captures["test"])
    assert not(split_captures["valid"] & split_captures["test"])
    if hashlib.md5(Path(a.weights).read_bytes()).hexdigest()!="275f7b094909544ed2841c94a677d07e":
        raise ValueError("Official pretrained weight checksum mismatch")
    classes=COCO_CLASSES.items() if isinstance(COCO_CLASSES,dict) else enumerate(COCO_CLASSES)
    bird=next(i for i,name in classes if name.lower()=="bird")
    # The upstream default truncates the classification head when reducing classes.
    # Explicitly transfer the pretrained bird row, rather than a COCO person row.
    checkpoint=torch.load(a.weights,map_location="cpu",weights_only=False)
    state=checkpoint["model"]
    changed=[]
    for key,value in list(state.items()):
        if (key.startswith("class_embed.") or ".enc_out_class_embed." in key) and key.endswith(("weight","bias")):
            assert value.shape[0]==91,(key,value.shape)
            state[key]=value[[bird,90]].clone()
            changed.append(key)
    assert len(changed)>=2
    checkpoint.pop("optimizer",None);checkpoint.pop("lr_scheduler",None);checkpoint.pop("ema_model",None)
    saved_args=checkpoint.get("args")
    if isinstance(saved_args,dict):
        saved_args.update(num_classes=1,class_names=["goose"])
    elif saved_args is not None:
        saved_args.num_classes=1;saved_args.class_names=["goose"]
    checkpoint["class_names"]=["goose"]
    initial=root/"goose_bird_initialized.pth"
    torch.save(checkpoint,initial)
    del checkpoint,state
    config=dict(dataset_dir=str(root/"dataset"),output_dir=str(output),
        dataset_file="roboflow",epochs=a.epochs,batch_size=2,grad_accum_steps=4,
        lr=3e-5,lr_encoder=3e-6,lr_scheduler="step",
        lr_scheduler_kwargs=dict(lr_drop=max(1,a.epochs-5)),warmup_epochs=1,
        multi_scale=False,expanded_scales=False,num_workers=2,eval_batch_size=2,
        early_stopping=True,early_stopping_patience=8,early_stopping_min_delta=.001,
        early_stopping_use_ema=True,use_ema=True,tensorboard=False,wandb=False,
        eval_backend="faster_coco_eval",
        run_test=False,seed=20261105,checkpoint_interval=5,amp_dtype="bf16",
        accelerator="gpu",devices=1,
        notes=dict(label_type="visually_screened_model_pseudo_labels",no_ground_truth_accuracy_claim=True,
            source_weight_sha256=sha(a.weights),dataset_decisions_sha256=sha(root/"label_decisions.json"),
            bird_initialization_rows=[bird,90],script_sha256=sha(__file__)))
    if a.resume:
        config["resume"]=a.resume
    manifest=dict(config=config,initialization_sha256=sha(initial),head_keys=changed,
        versions={k:importlib.metadata.version(k) for k in ("torch","torchvision","rfdetr","pytorch_lightning","transformers")},
        gpu=torch.cuda.get_device_name(),labels=len(labels),resolution=504,trainable_encoder=True,
        annotation_sha256={s:sha(root/"dataset"/s/"_annotations.coco.json") for s in ("train","valid","test")})
    (output/"experiment.json").write_text(json.dumps(manifest,indent=2))
    model=RFDETRSegLarge(pretrain_weights=str(initial),num_classes=1,
        resolution=504,device="cuda",trust_checkpoint=True)
    started=time.monotonic()
    model.train(**config)
    best=output/"checkpoint_best_total.pth"
    if not best.is_file():
        raise RuntimeError("Training returned without best checkpoint")
    before=torch.load(initial,map_location="cpu",weights_only=False)["model"]
    final=torch.load(best,map_location="cpu",weights_only=False)
    after=final["model"];updates={}
    for block in ("backbone","segmentation_head","class_embed"):
        keys=[k for k in before if block in k and k in after and before[k].shape==after[k].shape and before[k].is_floating_point()]
        modified=[k for k in keys if not torch.equal(before[k],after[k])]
        if not modified:raise RuntimeError("No parameter update in "+block)
        assert all(torch.isfinite(after[k]).all() for k in keys)
        updates[block]=dict(tensors=len(keys),changed=len(modified),
            max_absolute_change=max(float((before[k]-after[k]).abs().max()) for k in modified))
    (output/"parameter_update_verification.json").write_text(json.dumps(dict(
        initial_sha256=sha(initial),fine_tuned_sha256=sha(best),global_step=final.get("global_step"),
        changes=updates,all_checked_parameters_finite=True),indent=2))
    (output/"training_summary.json").write_text(json.dumps(dict(status="complete",
        seconds=time.monotonic()-started,best=str(best),sha256=sha(best),
        source_sha256=sha(a.weights),fine_tuned=True,original_overwritten=False),indent=2))


if __name__=="__main__":
    main()
