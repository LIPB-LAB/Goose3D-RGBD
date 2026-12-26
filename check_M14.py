"""Report MAPE at stored precision and in a 10 g sensitivity analysis."""
import csv
from decimal import Decimal as D, ROUND_HALF_UP
from pathlib import Path
from statistics import median
from collections import defaultdict
folder=Path(__import__('sys').argv[1])/'03_Data/Weight'
def read(name):
 with (folder/name).open(encoding='utf-8-sig') as f:return list(csv.DictReader(f))
w={r['Goose_ID']:D(r['Weight_kg']) for r in read('Measured_kg_211.csv')}
groups=defaultdict(list)
for r in read('capture_predictions.csv'):
 if r['Split_Role']=='Weight_Label_Holdout':groups[r['Goose_ID']].append(r)
for gate in [False,True]:
 scores=[]
 for key,L in groups.items():
  if gate and (len(L)<2 or sum(D(x['Fill_Fraction'])for x in L)>=D('.35')*len(L)):continue
  p=median(D(x['Pred_Geom3D_Plus_RGB_kg'])for x in L)
  scores.append([abs(p-y)/y for y in [w[key],w[key].quantize(D('.01'),rounding=ROUND_HALF_UP)]])
 print('n, frozen MAPE (%), sensitivity MAPE (%)',len(scores),*[round(100*sum(v)/len(scores),4) for v in zip(*scores)])
for tol in (D('0.5'),D('1')):
 print('Grid proximity using stored weights, tolerance in g',tol,sum(abs(x*88-round(x*88))*1000<=tol*88 for x in w.values()))
