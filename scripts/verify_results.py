"""Validate saved metrics against confusion matrices and saved probabilities.

Needs NumPy only; does not train or use raw flow data. Exit nonzero on mismatch.
"""
import ast,hashlib,json
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[1]
def metrics(y,p):
 q=p>=.5
 tn=int(((y==0)&~q).sum());fp=int(((y==0)&q).sum())
 fn=int(((y==1)&~q).sum());tp=int(((y==1)&q).sum())
 return dict(TN=tn,FP=fp,FN=fn,TP=tp,FNR=fn/(fn+tp),FPR=fp/(fp+tn),F1=2*tp/(2*tp+fp+fn))
checks=0
def check(m,computed=None):
 global checks
 tn,fp,fn,tp=[m[k] for k in ['TN','FP','FN','TP']]
 for k,v in {'F1':2*tp/(2*tp+fp+fn),'FNR':fn/(fn+tp),'FPR':fp/(fp+tn)}.items():assert abs(v-m[k])<1e-12,(k,v,m[k])
 if computed:
  for k,v in computed.items():assert abs(v-m[k])<1e-12,(k,v,m[k])
 checks+=1
attack=json.loads((ROOT/'results/attack/report.json').read_text())
for ds,rec in attack['datasets'].items():
 for method in ['pooled_greedy','stratified_greedy','stratified_beam']:
  for row in rec[method]:check(row['four_class_and_normal_metrics']);check(row['all_test_metrics'])
for typ in ['transfer','defense']:
 report=json.loads((ROOT/f'results/{typ}/report.json').read_text())
 assert report['status']=='complete'
 for ds,rec in report['datasets'].items():
  data=np.load(ROOT/f'results/{typ}/{ds}_predictions.npz',allow_pickle=False)
  for model,m in rec['models'].items():
   if typ=='transfer':
    for case in ['clean','modified']:check(m[case],metrics(data['label'],data[f'{model}_{case}']))
   else:
    for training in ['control','scheme_B']:
     for case in ['clean','modified']:check(m[training][case],metrics(data['label'],data[f'{model}_{training}_{case}']))
for path in list((ROOT/'code').glob('*.py'))+list((ROOT/'scripts').glob('*.py')):ast.parse(path.read_text(encoding='utf-8'),filename=str(path))
print(f'PASS: {checks} metric records checked; saved probabilities agree; Python syntax valid.')
