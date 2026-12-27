#!/usr/bin/env python3
"""Export verified final goose masks and RGB/RGBA cutouts into individual groups."""
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from datetime import datetime
import hashlib
import json
from pathlib import Path
import shutil

import numpy as np
from PIL import Image

WEIGHT = __import__('os').environ.get('MASK_WEIGHT_SHA256')
DEVICES = {'38', 'D7', '49', 'RF'}


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write_json(path, value):
    path = Path(path)
    temp = path.with_suffix(path.suffix + '.tmp')
    temp.write_text(json.dumps(value, ensure_ascii=False, indent=2))
    temp.replace(path)


def export_one(task):
    source, rgb_path, folder = map(Path, (task['source_mask'], task['source_rgb'], task['work_folder']))
    assert sha(source) == task['mask_sha256'], f'Mask fingerprint mismatch: {source}'
    assert sha(rgb_path) == task['rgb_sha256'], f'RGB fingerprint mismatch: {rgb_path}'
    with Image.open(source) as im:
        assert im.mode == 'L', (source, im.mode)
        mask = np.array(im)
    with Image.open(rgb_path) as im:
        rgb = np.array(im.convert('RGB'))
    assert mask.shape == rgb.shape[:2], f'Coordinate size mismatch: {source}'
    assert np.all((mask == 0) | (mask == 255)), f'Nonbinary mask: {source}'
    fg = mask == 255
    pixels = int(np.count_nonzero(fg))
    assert pixels == task['pixels'], f'Mask pixel count mismatch: {source}'
    black = rgb.copy()
    black[~fg] = 0
    rgba = np.concatenate([black, mask[:, :, None]], axis=2)
    folder.mkdir(parents=True, exist_ok=True)
    paths = {'mask': folder/'goose_mask.png', 'black': folder/'goose_cutout.png',
             'rgba': folder/'goose_cutout_rgba.png'}
    if not paths['mask'].exists():
        temp = folder/'goose_mask.png.tmp'
        shutil.copyfile(source, temp)
        temp.replace(paths['mask'])
    for key, arr in [('black', black), ('rgba', rgba)]:
        if not paths[key].exists():
            temp = paths[key].with_suffix('.png.tmp')
            Image.fromarray(arr).save(temp, format='PNG', compress_level=3)
            temp.replace(paths[key])
    # Check decoded files, not only the arrays used to generate them.
    assert sha(paths['mask']) == task['mask_sha256']
    with Image.open(paths['mask']) as im:
        assert np.array_equal(np.array(im), mask)
    with Image.open(paths['black']) as im:
        assert im.mode == 'RGB'
        actual = np.array(im)
        assert np.array_equal(actual, black)
        assert np.all(actual[~fg] == 0)
        assert np.array_equal(actual[fg], rgb[fg])
    with Image.open(paths['rgba']) as im:
        assert im.mode == 'RGBA'
        actual = np.array(im)
        assert np.array_equal(actual, rgba)
        assert np.array_equal(actual[:, :, 3], mask)
        assert np.array_equal(actual[:, :, :3][fg], rgb[fg])
    out = {k: v for k, v in task.items() if k != 'work_folder'}
    out.update(size_wh=[mask.shape[1], mask.shape[0]], verified=True,
               status='target_not_visible' if pixels == 0 else 'exported',
               outputs={k: {'path': str(Path(task['relative_folder'])/p.name),
                            'sha256': sha(p)} for k, p in paths.items()})
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--grouped-root', type=Path, required=True)
    p.add_argument('--final-results', type=Path, required=True)
    p.add_argument('--workers', type=int, default=4)
    a = p.parse_args()
    output = a.grouped_root/'geese_mask'
    staging = a.grouped_root/'.geese_mask.inprogress'
    if output.exists():
        raise FileExistsError(f'Refusing to overwrite published output: {output}')
    grouping_path = a.grouped_root/'manifest.json'
    entries = json.loads(grouping_path.read_text())['entries']
    geese = [e for e in entries if e['kind'] == 'goose']
    by_capture = {e['name']: e for e in geese}
    assert len(by_capture) == len(geese), 'Duplicate captures in grouping'
    result_path = a.final_results/'results.json'
    rows = json.loads(result_path.read_text())
    frames = json.loads((a.final_results/'input_manifest.json').read_text())['frames']
    inputs = {(r['capture'], r['device']): r for r in frames}
    assert len(rows) == len(inputs) == 2140
    assert len({(r['capture'], r['device']) for r in rows}) == 2140
    captures = {r['capture'] for r in rows}
    assert len(captures) == 535 and captures <= by_capture.keys()
    assert all({r['device'] for r in rows if r['capture'] == c} == DEVICES for c in captures)
    tasks = []
    for r in sorted(rows, key=lambda r: (by_capture[r['capture']]['goose_id'], r['capture'], r['device'])):
        assert r['status'] == 'complete' and r['weights_sha256'] == WEIGHT
        entry = by_capture[r['capture']]
        assert entry['status'] == 'confirmed'
        frame = inputs[(r['capture'], r['device'])]
        rgb = a.grouped_root/entry['target']/r['device']/Path(frame['input_paths']['rgb']).name
        relative = Path(entry['goose_id'])/r['capture']/r['device']
        mask = r['masks']['rf_detr']
        assert rgb.is_file() and Path(mask['path']).is_file()
        assert frame['input_sha256']['rgb'] == r['input_sha256']['rgb']
        tasks.append(dict(goose_id=entry['goose_id'], capture=r['capture'], device=r['device'],
                          group=r['group'], calibration=r['calibration'], source_rgb=str(rgb),
                          source_mask=mask['path'], rgb_sha256=r['input_sha256']['rgb'],
                          mask_sha256=mask['sha256'], pixels=mask['pixels'],
                          relative_folder=str(relative), work_folder=str(staging/relative)))
    assert sum(t['pixels'] > 0 for t in tasks) == 2139
    missing = [dict(goose_id=e['goose_id'], capture=e['name'], status='missing_segmentation_result')
               for e in geese if e['name'] not in captures]
    assert len(missing) == 1 and missing[0]['capture'] == __import__('os').environ['SUPPLEMENT_CAPTURE']
    staging.mkdir(exist_ok=True)
    provenance = dict(grouping_sha256=sha(grouping_path), results_sha256=sha(result_path), weight_sha256=WEIGHT)
    provenance_file = staging/'provenance.json'
    if provenance_file.exists():
        assert json.loads(provenance_file.read_text()) == provenance, 'Resume inputs changed'
    else:
        write_json(provenance_file, provenance)
    verified = []
    with ProcessPoolExecutor(max_workers=a.workers) as pool:
        futures = [pool.submit(export_one, t) for t in tasks]
        for future in as_completed(futures):
            verified.append(future.result())
            if len(verified) % 100 == 0 or len(verified) == len(tasks):
                print(f'Exported and pixel-verified {len(verified)}/{len(tasks)} views', flush=True)
                write_json(staging/'progress.json', dict(verified=len(verified), total=len(tasks)))
    verified.sort(key=lambda r: (r['goose_id'], r['capture'], r['device']))
    pngs = list(staging.rglob('*.png'))
    assert len(pngs) == 6420
    report = dict(verified=True, captures=535, views=2140, nonempty=2139, empty=1,
                  missing_captures=missing, mask_images=2140, black_cutouts=2140,
                  rgba_cutouts=2140, total_png_images=len(pngs),
                  input_fingerprints_checked=True, all_output_pixels_checked=True,
                  mask_byte_identical=True, original_data_modified=False)
    write_json(staging/'manifest.json', dict(created=datetime.now().astimezone().isoformat(),
               output=str(output), sources=provenance, description='Final fine-tuned masks, black RGB and transparent RGBA; no resize or feathering',
               views=verified, missing_captures=missing))
    write_json(staging/'verification.json', report)
    staging.rename(output)
    print(json.dumps(dict(output=str(output), **report), ensure_ascii=False), flush=True)


if __name__ == '__main__':
    main()
