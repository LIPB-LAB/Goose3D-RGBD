import json,csv,os,hashlib
from pathlib import Path
src=Path(os.environ['MASK_EXPERIMENT'])
rows={r['Image_File']:r for r in csv.DictReader(open('split.csv')) if r['Goose_ID'].startswith('goose_')}
ids={s:{r['Goose_ID'] for r in rows.values() if r['Seg_Split']==s}for s in ['test','valid','train']}
labels=[];seen=set()
for s in ids:
 d=Path('dataset')/s;d.mkdir(parents=True,exist_ok=True)
 inp=src/'dataset'/s
 a=json.load(open(inp/'_annotations.coco.json'))
 keep=ids[s]-seen;seen.update(keep)
 a['images']=[r for r in a['images'] if r['file_name'] in rows and rows[r['file_name']]['Goose_ID']in keep]
 ii={r['id']for r in a['images']};a['annotations']=[r for r in a['annotations'] if r['image_id']in ii]
 print(s,len(keep),len(ii),flush=True)
 for r in a['images']:
  f=r['file_name'];v=rows[f];assert v['Seg_Split']==s
  labels.append(dict(split=s,capture=v['Capture_ID'],bird=v['Goose_ID'],file=f))
  p=d/f
  if not p.exists():p.symlink_to((inp/f).resolve(strict=True))
 (d/'_annotations.coco.json').write_text(json.dumps(a))
for f in ['accepted_labels','label_decisions']:Path(f+'.json').write_text(json.dumps(labels,indent=2))
