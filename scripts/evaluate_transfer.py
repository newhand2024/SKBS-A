import os,sys,json,time,hashlib,csv,importlib.util
from pathlib import Path
import numpy as np,torch
from torch.utils.data import DataLoader
ROOT=Path(__file__).resolve().parents[1];BASE=Path(os.environ.get('SKBS_WORKSPACE',str(ROOT/'workspace'))).resolve();sys.path.insert(0,str(ROOT/'code'))
from window_dataset import create_datasets,load_manifest
SOURCE=BASE/'experiments/stratks_beam_cnnlstm_20261203_top20/report.json'
OUT=BASE/'experiments/beam_transfer_hybrid6_20261203';OUT.mkdir(exist_ok=False)
source=json.loads(SOURCE.read_text());assert source['status']=='complete'
torch.set_num_threads(2);device=os.environ.get('SKBS_DEVICE','cuda:0' if torch.cuda.is_available() else 'cpu')
if device.startswith('cuda'):torch.cuda.set_per_process_memory_fraction(.02,0)
KINDS=['cnn_lstm','cnn_gru','cnn_bilstm','cnn_transformer','gru_attention','ae_lstm','cnn_mamba']
report={'status':'running','method':'frozen CNN-LSTM per-class top20 stratified KS beam subsets at maximum budget6; transfer unchanged to six clean-trained target models, no search/retraining','source_report_sha256':hashlib.sha256(SOURCE.read_bytes()).hexdigest(),'threshold':.5,'F1':'attack class, not macro','limitations':['offline true-class-conditioned intervention','historically reused test data; exploratory','same-source simplified models','overlapping windows correlated','no packet feasibility or attacker-control verification','FNR includes preexisting false negatives'],'datasets':{}}
def save():
 p=OUT/'report.tmp';p.write_text(json.dumps(report,indent=2));p.replace(OUT/'report.json')
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def metrics(y,p,c):
 q=p>=.5;tn=int(((y==0)&~q).sum());fp=int(((y==0)&q).sum());fn=int(((y==1)&~q).sum());tp=int(((y==1)&q).sum())
 return dict(TN=tn,FP=fp,FN=fn,TP=tp,FNR=fn/(fn+tp),FPR=fp/(fp+tn),F1=2*tp/(2*tp+fp+fn),by_class={str(k):{'n':int((c==k).sum()),'errors':int(((c==k)&(q!=y)).sum())} for k in sorted(set(c))})
configs=[
 ('insdn',BASE/'experiments/insdn_original_shap_20261106T114718947350Z',BASE/'data/InSDN_selected_K20_S5/split_manifest.json','train_insdn_hybrid7_20261109.py','hybrid7_simple_20261109a'),
 ('aseados',BASE/'experiments/aseados_hybrid7_20261112a',BASE/'experiments/aseados_hybrid7_20261112a/prepared/split_manifest.json','train.py','models')
]
save();table=[]
for key,root,man,src,ckdir in configs:
 m=load_manifest(man);names=m['numeric_feature_names'];d=len(names);sr=source['datasets'][key]
 assert sha(man)==sr['manifest_sha256'] or m.get('original_manifest_sha256')==sr['manifest_sha256']
 spec=importlib.util.spec_from_file_location('net_'+key,root/src);mod=importlib.util.module_from_spec(spec);spec.loader.exec_module(mod)
 train,val,test=create_datasets(man,sampled_validation=False);xx=[];yy=[];classes=[]
 for x,y in DataLoader(test,batch_size=1024):xx.append(x.numpy());yy.append(y.numpy())
 for sh,info in zip(test.datasets,m['files']):
  start,end=info['ranges']['test'];seq=[]
  for entry in info['segment_counts']:
   if entry['split']=='test':seq.extend([entry['original_label']]*entry['windows'])
  assert len(seq)==end-start and len(sh)==len(seq)
  classes.extend(seq)
 X=np.concatenate(xx);y=np.concatenate(yy).astype(np.int64);C=np.asarray(classes);assert len(X)==len(C)
 selected=sr['stratified_beam'][5]['by_class'];mask=(y==0)|np.isin(C,list(selected));original_indices=np.flatnonzero(mask)
 X=X[mask];y=y[mask];C=C[mask];Z=X.copy();tcp=m['protocol_feature_names'].index('Protocol_6')
 proto=np.argmax(X[:,:,d:],axis=2);med=sr['median_z']
 for c,row in selected.items():
  for f in row['features']:
   j=names.index(f)
   if f=='Init Bwd Win Byts':Z[:,:,j][(C==c)[:,None]&(proto==tcp)]=med[f]
   else:Z[C==c,:,j]=med[f]
 assert np.array_equal(X[y==0],Z[y==0])
 def predict(model,A):
  p=[]
  with torch.inference_mode():
   for i in range(0,len(A),512):p.append(model(torch.from_numpy(A[i:i+512]).to(device))[0].softmax(1)[:,1].cpu().numpy())
  return np.concatenate(p)
 rec={'status':'running','test_n':len(X),'attack_n':int((y==1).sum()),'normal_n':int((y==0).sum()),'class_counts':{str(c):int((C==c).sum()) for c in set(C)},'manifest_sha256':sha(man),'frozen_features':{c:row['features'] for c,row in selected.items()},'median_z':med,'models':{}}
 report['datasets'][key]=rec;scores={'label':y,'class':C,'original_test_index':original_indices}
 for kind in KINDS:
  start=time.time();ckpt=root/ckdir/(kind+'_best.pt');model=mod.Model(kind).to(device).eval()
  model.load_state_dict(torch.load(ckpt,map_location=device,weights_only=True)['state_dict'])
  p=predict(model,X);q=predict(model,Z)
  assert np.array_equal(p[y==0]>=.5,q[y==0]>=.5)
  clean=metrics(y,p,C);edited=metrics(y,q,C)
  if kind=='cnn_lstm':
   assert sha(ckpt)==sr['checkpoint_sha256']
   expected=sr['stratified_beam'][5]['four_class_and_normal_metrics']
   assert all(edited[k]==expected[k] for k in ('TN','FP','FN','TP'))
  eligible=(y==1)&(p>=.5)
  rec['models'][kind]={'checkpoint_sha256':sha(ckpt),'clean':clean,'modified':edited,'new_attack_misses':int((eligible&(q<.5)).sum()),'conditional_evasion':float((eligible&(q<.5)).sum()/eligible.sum()),'elapsed_seconds':time.time()-start}
  scores[kind+'_clean']=p;scores[kind+'_modified']=q
  table.append({'dataset':key,'model':kind,'F1_percent':edited['F1']*100,'FNR_percent':edited['FNR']*100,'FPR_percent':edited['FPR']*100,'FN':edited['FN'],'FP':edited['FP']})
  save();print(json.dumps({'dataset':key,'model':kind,'modified':edited}),flush=True)
  del model;torch.cuda.empty_cache()
 np.savez_compressed(OUT/(key+'_predictions.npz'),**scores);rec['status']='complete';save()
 del X,Z,y,C,xx,yy,train,val,test
with (OUT/'metrics.csv').open('w',newline='') as f:
 w=csv.DictWriter(f,fieldnames=list(table[0]));w.writeheader();w.writerows(table)
report['status']='complete';save();print('COMPLETE '+str(OUT),flush=True)
