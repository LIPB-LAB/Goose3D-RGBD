#!/usr/bin/env python3
"""Run the frozen fine-tuned model on an explicit supplementary capture manifest."""
import argparse
import hashlib
import json
import multiprocessing as mp
from pathlib import Path
from types import SimpleNamespace
import queue

from trial_goose_yoloe_masks import stop, writej


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def worker(inbox, results, args):
    try:
        import torch
        from rfdetr import RFDETRSegLarge
        from trial_goose_mask_models import infer_rf
        torch.set_num_threads(1)
        model = RFDETRSegLarge.from_checkpoint(args.weights, trust_checkpoint=True,
                                               device=args.device, resolution=504)
        assert model.model_config.num_classes == 1
        results.put(('ready', dict(classes=model.class_names, device=args.device)))
        while True:
            task = inbox.get()
            if task is None:
                return
            try:
                results.put(('result', infer_rf(model, [0], task, args)))
            except Exception as e:
                results.put(('error', repr(e)))
    except Exception as e:
        results.put(('error', repr(e)))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--work-root', type=Path, required=True)
    p.add_argument('--weights', required=True)
    p.add_argument('--device', default='cuda', choices=['cuda', 'cpu'])
    p.add_argument('--timeout', type=float, default=30)
    a = p.parse_args()
    manifest = json.loads((a.work_root/'input_manifest.json').read_text())
    digest = sha(a.weights)
    assert digest == manifest['model_weight_sha256']
    a.confidence = manifest['confidence']
    tasks = manifest['frames']
    for task in tasks:
        for key, path in task['input_paths'].items():
            assert sha(path) == task['input_sha256'][key]
        folder = a.work_root/'items'/task['capture']/task['device']
        folder.mkdir(parents=True, exist_ok=True)
        task['out'] = str(folder)
    ctx = mp.get_context('spawn')
    inbox, results = ctx.Queue(), ctx.Queue()
    process = ctx.Process(target=worker, args=(inbox, results, a))
    process.start()
    records = []
    try:
        kind, payload = results.get(timeout=180)
        if kind != 'ready':
            raise RuntimeError(payload)
        for task in tasks:
            inbox.put(task)
            kind, result = results.get(timeout=a.timeout)
            if kind != 'result':
                raise RuntimeError(result)
            assert result['status'] == 'complete'
            for m in result['masks'].values():
                m['sha256'] = sha(m['path'])
            result.update(capture=task['capture'], device=task['device'], group=task['group'],
                          calibration=task['calibration'], input_sha256=task['input_sha256'],
                          weights_sha256=digest, resolution=504, confidence=a.confidence,
                          review_status='pending_visual_review')
            writej(Path(task['out'])/'rf_detr.json', result)
            records.append(result)
            print(json.dumps(dict(device=task['device'], pixels=result['masks']['rf_detr']['pixels'])), flush=True)
        writej(a.work_root/'results.json', records)
        writej(a.work_root/'summary.json', dict(views=len(records),
            nonempty=sum(r['masks']['rf_detr']['pixels']>0 for r in records),
            weight_sha256=digest, resolution=504, confidence=a.confidence,
            original_frozen_535_modified=False))
    finally:
        if process.is_alive():
            inbox.put(None)
            process.join(5)
        stop(process)


if __name__ == '__main__':
    main()
