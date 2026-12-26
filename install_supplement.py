#!/usr/bin/env python3
"""Add verified supplementary masks/cutouts without modifying original RGB-D or old inference."""
from pathlib import Path
import json
import shutil
from export_grouped_goose_cutouts import export_one, write_json, sha


def main():
    import os
    base=Path(os.environ['GROUPED_ROOT'])
    out=base/'geese_mask'
    work=Path(os.environ['SUPPLEMENT_WORK'])
    m=json.loads((out/'manifest.json').read_text())
    frames=json.loads((work/'input_manifest.json').read_text())['frames']
    results=json.loads((work/'results.json').read_text())
    by_device={r['device']:r for r in results}
    capture=os.environ['SUPPLEMENT_CAPTURE']
    goose_id=os.environ['SUPPLEMENT_ID']
    if any(not s or Path(s).name!=s or s in ('.','..') for s in (capture,goose_id)): raise ValueError('Invalid ID')
    assert len(results)==4 and set(by_device)=={'38','D7','49','RF'}
    assert all(r['capture']==capture and r['status']=='complete' and
               r['weights_sha256']==m['sources']['weight_sha256'] for r in results)
    if any(r['capture']==capture for r in m['views']):
        raise RuntimeError('Capture already installed; refusing duplicate manifest entries')
    staging=out/'.supplement_staging'
    verified=[]
    for f in frames:
        r=by_device[f['device']];mask=r['masks']['rf_detr']
        relative=Path(goose_id)/capture/f['device']
        task=dict(goose_id=goose_id,capture=capture,device=f['device'],group=f['group'],
                  calibration=f['calibration'],source_rgb=f['source_rgb'],source_mask=mask['path'],
                  rgb_sha256=f['input_sha256']['rgb'],mask_sha256=mask['sha256'],pixels=mask['pixels'],
                  relative_folder=str(relative),work_folder=str(staging/relative))
        verified.append(export_one(task))
    dest=out/goose_id
    assert not dest.exists()
    (staging/goose_id).rename(dest)
    staging.rmdir()
    backups=work/'installation_backups';backups.mkdir(exist_ok=True)
    for name in ['manifest.json','verification.json','index.html','progress.json']:
        if (out/name).exists() and not (backups/name).exists():shutil.copy2(out/name,backups/name)
    # Install the same binary masks alongside the grouped RGB-D, like other geese.
    # Only new ancillary files are added; RGB/depth/point-cloud files are untouched.
    for row in verified:
        d=base/'geese'/row['relative_folder'];mask=out/row['outputs']['mask']['path']
        target=d/'goose_mask.png'
        assert not target.exists() or sha(target)==row['mask_sha256']
        if not target.exists():shutil.copy2(mask,target)
        metadata=dict(installed_by='install_supplement.py',capture=capture,
            device=row['device'],coordinates='rgb',alignment='rgb_aligned',
            rgb_file=Path(row['source_rgb']).name,mask_file=target.name,mask_size_wh=row['size_wh'],
            source_mask=row['source_mask'],mask_sha256=row['mask_sha256'],
            weight_sha256=m['sources']['weight_sha256'],empty_mask=row['pixels']==0,
            review_status='pending_visual_review',user_confirmed_usable=False,
            point_cloud_modified=False,calibration=None)
        if (d/'goose_mask.json').exists():raise RuntimeError('Existing mask metadata would be overwritten')
        write_json(d/'goose_mask.json',metadata)
        assert sha(Path(row['source_rgb']))==row['rgb_sha256']
    m['views']+=verified
    m['views'].sort(key=lambda r:(r['goose_id'],r['capture'],r['device']))
    m['missing_captures']=[r for r in m['missing_captures'] if r['capture']!=capture]
    m.setdefault('supplements',[]).append(dict(capture=capture,goose_id=goose_id,
        result_manifest=str(work/'input_manifest.json'),result_manifest_sha256=sha(work/'input_manifest.json'),
        results=str(work/'results.json'),results_sha256=sha(work/'results.json'),
        calibration='unassigned; segmentation does not use calibration'))
    write_json(out/'manifest.json',m)
    v=json.loads((out/'verification.json').read_text())
    count=len(m['views']);empty=sum(r['pixels']==0 for r in m['views'])
    v.update(captures=len({r['capture'] for r in m['views']}),views=count,
        nonempty=count-empty,empty=empty,missing_captures=m['missing_captures'],
        mask_images=count,black_cutouts=count,rgba_cutouts=count,total_png_images=3*count,
        supplement_capture=capture,supplement_verified_views=4,
        grouped_raw_rgbd_modified=False,grouped_ancillary_masks_added=4,
        total_png_images_note='Counts the three data images per view; excludes visualization figures and previews.')
    write_json(out/'verification.json',v)
    write_json(out/'progress.json',dict(verified=count,total=count))
    write_json(work/'installation_verification.json',dict(installed=True,views=verified,summary=v))
    print(json.dumps(v,ensure_ascii=False))


if __name__=='__main__':main()
