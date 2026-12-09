import os,sys,json,time,hashlib,random,importlib.util,csv
from pathlib import Path
import numpy as np,torch
from torch.utils.data import DataLoader,TensorDataset
ROOT=Path(__file__).resolve().parents[1];BASE=Path(os.environ.get('SKBS_WORKSPACE',str(ROOT/'workspace'))).resolve();sys.path.insert(0,str(ROOT/'code'))
from window_dataset import create_datasets,load_manifest
OUT=BASE/'experiments/skbs_consistency_b_hybrid7_20261203';OUT.mkdir(exist_ok=False)
SRC=BASE/'experiments/stratks_beam_cnnlstm_20261203_top20/report.json';attack=json.loads(SRC.read_text());assert attack['status']=='complete'
SEED=20261203;LAMBDAS=[0,.1,.5,1.0];KINDS=['cnn_lstm','cnn_gru','cnn_bilstm','cnn_transformer','gru_attention','ae_lstm','cnn_mamba']
torch.set_num_threads(2);device=os.environ.get('SKBS_DEVICE','cuda:0' if torch.cuda.is_available() else 'cpu')
if device.startswith('cuda'):torch.cuda.set_per_process_memory_fraction(.02,0)
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
R={'status':'running','seed':SEED,'method':'schemeB: .5 CE(clean)+.5 CE(replaced)+lambda KL(stopgrad clean || replaced); KL averaged over attack-labeled windows','attack':'frozen per-class SKBS-A beam top20 maximum budget6, TCP-aware Init Bwd Win Byts','attack_report_sha256':sha(SRC),'training_fraction':.05,'initialization':'dataset-original clean-trained checkpoints; no random-init retraining','scaler':'unchanged pretrained scaler','lambda_candidates':LAMBDAS,'selection':'largest min(clean validation macro F1,modified validation macro F1); ties earlier epoch / smaller lambda','optimizer':'Adam lr=.001 batch256 clip1 max15 epochs patience4','AE_reconstruction':'extra .005*(MSE(clean reconstruction,clean)+MSE(replaced reconstruction,replaced))','threshold':.5,'F1':'attack-class F1 not macro','limitations':['single seed exploratory run','fixed source-CNN-LSTM attack subsets; not adaptive attacks on defended models','test historically examined; overlapping windows correlated','offline true-class-conditioned replacements with no packet feasibility guarantee','dropout-enabled models can have nonzero consistency even for unchanged attack windows'],'datasets':{}}
def save():
 p=OUT/'report.tmp';p.write_text(json.dumps(R,indent=2));p.replace(OUT/'report.json')
def load(ds,m,split):
 xx=[];yy=[];labels=[]
 for x,y in DataLoader(ds,batch_size=1024):xx.append(x.numpy());yy.append(y.numpy())
 for sh,info in zip(ds.datasets,m['files']):
  start,end=info['ranges'][split];seq=[]
  for entry in info['segment_counts']:
   if entry['split']==split:seq.extend([entry['original_label']]*entry['windows'])
  assert len(seq)==end-start
  ids=np.load(sh.index_path).astype(np.int64)-start if split=='train' else np.arange(len(seq))
  labels.extend(np.asarray(seq)[ids].tolist())
 X=np.concatenate(xx);Y=np.concatenate(yy).astype(np.int64);C=np.asarray(labels);assert len(X)==len(C)
 return X,Y,C
def metric(y,p,c):
 q=p>=.5;tn=int(((y==0)&~q).sum());fp=int(((y==0)&q).sum());fn=int(((y==1)&~q).sum());tp=int(((y==1)&q).sum())
 f1=2*tp/(2*tp+fp+fn);nf1=2*tn/(2*tn+fp+fn)
 return dict(TN=tn,FP=fp,FN=fn,TP=tp,FNR=fn/(fn+tp),FPR=fp/(fp+tn),F1=f1,macro_F1=(f1+nf1)/2,by_class={str(k):{'n':int((c==k).sum()),'errors':int(((c==k)&(q!=y)).sum())} for k in sorted(set(c))})
configs=[
 ('insdn',BASE/'experiments/insdn_original_shap_20261106T114718947350Z',BASE/'data/InSDN_selected_K20_S5/split_manifest.json','train_insdn_hybrid7_20261109.py','hybrid7_simple_20261109a'),
 ('aseados',BASE/'experiments/aseados_hybrid7_20261112a',BASE/'experiments/aseados_hybrid7_20261112a/prepared/split_manifest.json','train.py','models')
]
save();table=[]
for key,root,man,src,ckdir in configs:
 spec=importlib.util.spec_from_file_location('net_'+key,root/src);mod=importlib.util.module_from_spec(spec);spec.loader.exec_module(mod)
 m=load_manifest(man);a=attack['datasets'][key];assert sha(man)==a['manifest_sha256'] or m.get('original_manifest_sha256')==a['manifest_sha256']
 names=m['numeric_feature_names'];d=len(names);tcp=m['protocol_feature_names'].index('Protocol_6');med=a['median_z']
 selected=a['stratified_beam'][5]['by_class'];class_names=sorted(selected);class_ids={c:i+1 for i,c in enumerate(class_names)}
 tr,va,te=create_datasets(man,sampled_validation=False)
 X,Y,C=load(tr,m,'train');V,VY,VC=load(va,m,'validation');T,TY,TC=load(te,m,'test')
 def filter_data(A,y,c):
  mask=(y==0)|np.isin(c,class_names);return A[mask],y[mask],c[mask]
 X,Y,C=filter_data(X,Y,C);V,VY,VC=filter_data(V,VY,VC);T,TY,TC=filter_data(T,TY,TC)
 rng=np.random.default_rng(SEED);sel=[]
 for c in sorted(set(C)):
  ids=np.flatnonzero(C==c);n=max(1,int(np.floor(len(ids)*.05+.5)));sel.extend(rng.choice(ids,n,replace=False))
 sel=np.array(sorted(sel),dtype=np.int64);np.save(OUT/(key+'_training_indices.npy'),sel)
 X=X[sel].copy();Y=Y[sel];C=C[sel]
 def encode(c):return np.asarray([class_ids.get(s,0) for s in c],dtype=np.int64)
 XC=encode(C);VCL=encode(VC);TCL=encode(TC)
 edits={class_ids[c]:[(names.index(f),float(med[f]),f=='Init Bwd Win Byts') for f in row['features']] for c,row in selected.items()}
 def replace(x,cl):
  z=x.clone()
  for c,fields in edits.items():
   mask=cl==c
   for j,v,tcp_only in fields:
    if tcp_only:z[:,:,j][mask[:,None]&(z[:,:,d+tcp]>.5)]=v
    else:z[mask,:,j]=v
  return z
 def predict(model,A,cl,edited):
  out=[];model.eval()
  with torch.inference_mode():
   for i in range(0,len(A),512):
    x=torch.from_numpy(A[i:i+512]).to(device);classes=torch.from_numpy(cl[i:i+512]).to(device)
    if edited:x=replace(x,classes)
    out.append(model(x)[0].softmax(1)[:,1].cpu().numpy())
  return np.concatenate(out)
 rec={'status':'running','manifest_sha256':sha(man),'frozen_features':{c:row['features'] for c,row in selected.items()},'median_z':med,'train_n':len(X),'validation_n':len(V),'test_n':len(T),'test_counts':{str(c):int((TC==c).sum()) for c in set(TC)},'train_counts':{str(c):int((C==c).sum()) for c in set(C)},'models':{}}
 R['datasets'][key]=rec;scorecols={'label':TY,'class':TC}
 for kind in KINDS:
  ckpt=root/ckdir/(kind+'_best.pt');state=torch.load(ckpt,map_location='cpu',weights_only=True)['state_dict']
  model=mod.Model(kind).to(device).eval();model.load_state_dict(state)
  mr={'status':'running','initial_checkpoint_sha256':sha(ckpt),'baseline':{},'runs':{}}
  rec['models'][kind]=mr
  for edited in [False,True]:mr['baseline']['modified' if edited else 'clean']=metric(TY,predict(model,T,TCL,edited),TC)
  save()
  for lam in LAMBDAS:
   random.seed(SEED);np.random.seed(SEED);torch.manual_seed(SEED);torch.cuda.manual_seed_all(SEED)
   model=mod.Model(kind).to(device);model.load_state_dict(state)
   opt=torch.optim.Adam(model.parameters(),lr=.001)
   loader=DataLoader(TensorDataset(torch.from_numpy(X),torch.from_numpy(Y),torch.from_numpy(XC)),batch_size=256,shuffle=True,generator=torch.Generator().manual_seed(SEED))
   best=-1;stale=0;hist=[];start=time.time();path=OUT/(key+'_'+kind+'_lambda'+str(lam)+'.pt')
   for epoch in range(1,16):
    model.train();losses=[]
    for x,y,cl in loader:
     x=x.to(device);y=y.to(device);cl=cl.to(device);z=replace(x,cl);opt.zero_grad(set_to_none=True)
     p,recon=model(x);q,recon2=model(z);ce=.5*torch.nn.functional.cross_entropy(p,y)+.5*torch.nn.functional.cross_entropy(q,y);mask=y==1
     kl=torch.nn.functional.kl_div(q[mask].log_softmax(1),p[mask].detach().softmax(1),reduction='batchmean') if mask.any() else q.sum()*0
     loss=ce+lam*kl
     if recon is not None:loss=loss+.005*(torch.nn.functional.mse_loss(recon,x)+torch.nn.functional.mse_loss(recon2,z))
     loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),1);opt.step();losses.append([loss.item(),ce.item(),kl.item()])
    v0=metric(VY,predict(model,V,VCL,False),VC);v1=metric(VY,predict(model,V,VCL,True),VC);score=min(v0['macro_F1'],v1['macro_F1'])
    hist.append({'epoch':epoch,'loss_ce_kl':np.mean(losses,axis=0).tolist(),'clean_validation':v0,'modified_validation':v1,'selection_score':score})
    if score>best+1e-9:
     best=score;bestepoch=epoch;stale=0;torch.save({'state_dict':model.state_dict(),'model':kind,'lambda':lam,'epoch':epoch},path)
    else:stale+=1
    mr['runs'][str(lam)]={'history':hist,'best_epoch':bestepoch,'best_validation_score':best,'elapsed_seconds':time.time()-start};save()
    if epoch==1 or epoch==15:print(json.dumps({'dataset':key,'model':kind,'lambda':lam,'epoch':epoch,'score':score}),flush=True)
    if stale>=4:break
   print(json.dumps({'dataset':key,'model':kind,'lambda':lam,'status':'candidate_complete','best':best}),flush=True)
  best_b=max([v for v in LAMBDAS if v>0],key=lambda v:mr['runs'][str(v)]['best_validation_score'])
  mr['selected_B_lambda']=best_b;mr['selected_lambda_including_control']=max(LAMBDAS,key=lambda v:mr['runs'][str(v)]['best_validation_score'])
  for label,lam in [('control',0),('scheme_B',best_b)]:
   path=OUT/(key+'_'+kind+'_lambda'+str(lam)+'.pt');model.load_state_dict(torch.load(path,map_location=device,weights_only=True)['state_dict']);result={}
   for edited in [False,True]:
    case='modified' if edited else 'clean';prob=predict(model,T,TCL,edited);result[case]=metric(TY,prob,TC);scorecols[kind+'_'+label+'_'+case]=prob
    met=result[case];table.append({'dataset':key,'model':kind,'training':label,'test':case,'lambda':lam,'F1_percent':met['F1']*100,'FNR_percent':met['FNR']*100,'FPR_percent':met['FPR']*100,'FN':met['FN'],'FP':met['FP']})
   mr[label]=result
  mr['status']='complete';save();print(json.dumps({'dataset':key,'model':kind,'status':'complete','lambda':best_b,'modified':mr['scheme_B']['modified']}),flush=True)
  np.savez_compressed(OUT/(key+'_predictions.npz'),**scorecols)
  del model,opt,loader;torch.cuda.empty_cache()
 rec['status']='complete';save()
 del X,Y,C,V,VY,VC,T,TY,TC,tr,va,te,scorecols
 torch.cuda.empty_cache()
with (OUT/'metrics.csv').open('w',newline='') as f:
 w=csv.DictWriter(f,fieldnames=list(table[0]));w.writeheader();w.writerows(table)
R['status']='complete';save();print('COMPLETE '+str(OUT),flush=True)
