import os,sys,json,time,hashlib,csv,importlib.util
from pathlib import Path
import numpy as np,torch
from scipy.stats import ks_2samp
from torch.utils.data import DataLoader
ROOT=Path(__file__).resolve().parents[1];BASE=Path(os.environ.get('SKBS_WORKSPACE',str(ROOT/'workspace'))).resolve();sys.path.insert(0,str(ROOT/'code'))
from window_dataset import create_datasets,load_manifest
OUT=BASE/'experiments/stratks_beam_cnnlstm_20261203_top20';OUT.mkdir(exist_ok=False)
torch.set_num_threads(2);device=os.environ.get('SKBS_DEVICE','cuda:0' if torch.cuda.is_available() else 'cpu')
if device.startswith('cuda'):torch.cuda.set_per_process_memory_fraction(.02,0)
SEED=20261203;WIDTH=3;BUDGET=6;CAP=256
R={'status':'running','seed':SEED,'beam_width':WIDTH,'max_features':BUDGET,'development_cap_per_class':CAP,'threshold':.5,'ranking':'train last-flow model-input values, protocol-stratified per attack class; min20 per group; class protocol frequencies over supported strata','selection':'validation subset only; maximize FN, ties lower mean attack probability then index; best across <=k ties prefer smaller subset','replacement':'all 20 positions; pooled train-benign last-flow median; Init Bwd Win Byts uses TCP-benign median and only TCP positions','limitations':['existing validation was also used in original model selection','test was previously repeatedly examined; exploratory not fresh confirmatory test','imputed model-input feature KS, not raw valid-only KS','last-flow class may differ from earlier positions','overlapping windows correlated','no packet-level feasibility or function validation','beam has more queries than sequential greedy; not equal-budget superiority evidence','single development subsample and search seed'],'datasets':{}}
def save():
 p=OUT/'report.tmp';p.write_text(json.dumps(R,indent=2));p.replace(OUT/'report.json')
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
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
def metric(y,p):
 q=p>=.5;tn=int(((y==0)&~q).sum());fp=int(((y==0)&q).sum());fn=int(((y==1)&~q).sum());tp=int(((y==1)&q).sum())
 return dict(TN=tn,FP=fp,FN=fn,TP=tp,FNR=fn/(fn+tp) if fn+tp else None,FPR=fp/(fp+tn) if fp+tn else None,F1=2*tp/(2*tp+fp+fn) if 2*tp+fp+fn else 0)
configs=[
 ('insdn',BASE/'experiments/insdn_original_shap_20261106T114718947350Z',BASE/'data/InSDN_selected_K20_S5/split_manifest.json','train_insdn_hybrid7_20261109.py','hybrid7_simple_20261109a/cnn_lstm_best.pt',['DDoS','DoS','Probe','BFA']),
 ('aseados',BASE/'experiments/aseados_hybrid7_20261112a',BASE/'experiments/aseados_hybrid7_20261112a/prepared/split_manifest.json','train.py','models/cnn_lstm_best.pt',['DDoS','Dos','Prob','Bot'])
]
save()
for key,root,man,src,ckpt,classes in configs:
 spec=importlib.util.spec_from_file_location('net_'+key,root/src);mod=importlib.util.module_from_spec(spec);spec.loader.exec_module(mod)
 m=load_manifest(man);names=m['numeric_feature_names'];d=len(names);protonames=m['protocol_feature_names'];tcp=protonames.index('Protocol_6');winidx=names.index('Init Bwd Win Byts')
 train,val,test=create_datasets(man,sampled_validation=False)
 X,Y,C=load(train,m,'train');V,VY,VC=load(val,m,'validation')
 proto=np.argmax(X[:,-1,d:],axis=1);vproto=np.argmax(V[:,-1,d:],axis=1)
 med=np.median(X[Y==0,-1,:d],axis=0);tcpnormal=(Y==0)&(proto==tcp)
 assert tcpnormal.sum()>=20
 med[winidx]=np.median(X[tcpnormal,-1,winidx])
 model=mod.Model('cnn_lstm').to(device).eval();model.load_state_dict(torch.load(root/ckpt,map_location=device,weights_only=True)['state_dict'])
 rec={'features':names,'protocol_features':protonames,'median_z':dict(zip(names,map(float,med))),'manifest_sha256':sha(man),'checkpoint_sha256':sha(root/ckpt),'classes':{}}
 R['datasets'][key]=rec;testsets={}
 def replace(a,S):
  z=a.clone()
  for j in S:
   if j==winidx:
    mask=z[:,:,d+tcp]>.5;z[:,:,j][mask]=float(med[j])
   else:z[:,:,j]=float(med[j])
  return z
 def predict(A,S=()):
  ps=[]
  with torch.inference_mode():
   for i in range(0,len(A),512):
    a=torch.from_numpy(A[i:i+512]).to(device)
    ps.append(model(replace(a,S))[0].softmax(1)[:,1].cpu().numpy())
  return np.concatenate(ps)
 for c in classes:
  start=time.time();normal=Y==0;attack=C==c;rank=[]
  for j,name in enumerate(names):
   strata=[];pooled_normal=normal.copy();pooled_attack=attack.copy()
   if j==winidx:pooled_normal&=proto==tcp;pooled_attack&=proto==tcp
   pool=float(ks_2samp(X[pooled_normal,-1,j],X[pooled_attack,-1,j]).statistic) if pooled_normal.sum()>=20 and pooled_attack.sum()>=20 else None
   for s in range(len(protonames)):
    if j==winidx and s!=tcp:continue
    nm=normal&(proto==s);am=attack&(proto==s)
    if nm.sum()<20 or am.sum()<20:continue
    score=float(ks_2samp(X[nm,-1,j],X[am,-1,j]).statistic)
    strata.append({'protocol':protonames[s],'normal_n':int(nm.sum()),'attack_n':int(am.sum()),'D':score})
   n=sum(s['attack_n'] for s in strata);value=sum(s['D']*s['attack_n'] for s in strata)/n if n else None
   rank.append({'index':j,'feature':name,'pooled_D':pool,'stratified_D':value,'coverage':n/int(attack.sum()),'strata':strata})
  valid=[r['index'] for r in rank if r['stratified_D'] is not None]
  order=sorted(valid,key=lambda j:(-rank[j]['stratified_D'],j))[:20]
  pooled=sorted([r['index'] for r in rank if r['pooled_D'] is not None],key=lambda j:(-rank[j]['pooled_D'],j))[:20]
  ids=np.flatnonzero(VC==c);rng=np.random.default_rng(SEED);chosen=[]
  # Proportional sampling by last-flow protocol, with at least one per nonempty stratum.
  if len(ids)<=CAP:chosen=ids.tolist()
  else:
   for s in sorted(set(vproto[ids])):
    group=ids[vproto[ids]==s];n=max(1,int(round(CAP*len(group)/len(ids))));chosen.extend(rng.choice(group,min(n,len(group)),replace=False).tolist())
  chosen=np.array(sorted(chosen),dtype=np.int64);A=V[chosen];assert len(A)>0
  np.save(OUT/(key+'_'+c+'_development_indices.npy'),chosen)
  cache={};queries=[];phase='baseline';counts={}
  def evaluate(S):
   S=tuple(sorted(S))
   if S not in cache:
    p=predict(A,S);cache[S]=(int((p<.5).sum()),float(p.mean()))
    queries.append({'features':[names[j] for j in S],'size':len(S),'FN':cache[S][0],'mean_attack_probability':cache[S][1],'first_phase':phase})
    counts[phase]=counts.get(phase,0)+len(A)
   return cache[S]
  evaluate(())
  def sortkey(S):
   fn,mean=evaluate(S);return (-fn,mean,len(S),S)
  def greedy(order,label):
   nonlocal_dummy=None
   S=();trajectory=[{'features':[],'dev_FN':evaluate(())[0]}];bybudget=[]
   for j in order:
    candidate=tuple(sorted(S+(j,)))
    if evaluate(candidate)[0]>evaluate(S)[0]:S=candidate
    trajectory.append({'tested_feature':names[j],'features':[names[i] for i in S],'dev_FN':evaluate(S)[0]})
    if len(S)==BUDGET:break
   for k in range(1,BUDGET+1):
    states=[tuple(sorted(names.index(n) for n in row['features'])) for row in trajectory if len(row['features'])<=k]
    best=min(set(states),key=lambda s:(-evaluate(s)[0],len(s),evaluate(s)[1],s))
    bybudget.append(best)
   return bybudget,trajectory
  phase='pooled_greedy';pstates,ptrace=greedy(pooled,phase)
  phase='stratified_greedy';sstates,strace=greedy(order,phase)
  phase='stratified_beam';beam=[()];allstates={()};bstates=[];layers=[]
  for k in range(1,BUDGET+1):
   candidates={tuple(sorted(S+(j,))) for S in beam for j in order if j not in S}
   if not candidates:bstates.append(bstates[-1] if bstates else ());continue
   for S in sorted(candidates):evaluate(S)
   beam=sorted(candidates,key=sortkey)[:WIDTH];allstates.update(candidates)
   best=min(allstates,key=lambda s:(-evaluate(s)[0],len(s),evaluate(s)[1],s));bstates.append(best)
   layers.append({'depth':k,'candidate_count':len(candidates),'beam':[[names[j] for j in s] for s in beam],'best_upto_budget':[names[j] for j in best],'dev_FN':evaluate(best)[0]})
   print(json.dumps({'dataset':key,'class':c,'depth':k,'dev_n':len(A),'dev_FN':evaluate(best)[0],'best_features':[names[j] for j in best]}),flush=True)
  cr={'ranking':rank,'candidate_limit':20,'stratified_candidates':[names[j] for j in order],'pooled_candidates':[names[j] for j in pooled],'development_n':len(A),'validation_class_n':len(ids),'baseline_development_FN':evaluate(())[0],'selection_traces':{'pooled':ptrace,'stratified':strace,'beam':layers},'unique_subsets':len(cache),'unique_window_predictions_by_first_phase':counts,'search_seconds':time.time()-start,'selected_by_budget':{}}
  for method,states in [('pooled_greedy',pstates),('stratified_greedy',sstates),('stratified_beam',bstates)]:
   cr['selected_by_budget'][method]=[{'budget':k,'features':[names[j] for j in S],'development_FN':evaluate(S)[0]} for k,S in enumerate(states,1)]
  rec['classes'][c]=cr;testsets[c]={'pooled_greedy':pstates,'stratified_greedy':sstates,'stratified_beam':bstates}
  with (OUT/(key+'_'+c+'_search_queries.json')).open('w') as f:json.dump(queries,f,indent=2)
  save()
 # All class-specific subsets frozen before test data are loaded.
 T,TY,TC=load(test,m,'test');base=predict(T);normalp=base[TY==0]
 rec['baseline_test']=metric(TY,base);rec['test_counts']={str(c):int((TC==c).sum()) for c in set(TC)}
 scores={'baseline':base}
 for method in ['pooled_greedy','stratified_greedy','stratified_beam']:
  rec[method]=[]
  for k in range(1,BUDGET+1):
   p=base.copy();byclass={}
   for c in classes:
    mask=TC==c;S=testsets[c][method][k-1];pc=predict(T[mask],S);p[mask]=pc
    orig=base[mask];eligible=orig>=.5
    byclass[c]={'n':int(mask.sum()),'baseline_FN':int((orig<.5).sum()),'after_FN':int((pc<.5).sum()),'FNR':float((pc<.5).mean()),'conditional_evasion':float(((pc<.5)&eligible).sum()/eligible.sum()) if eligible.any() else None,'features':[names[j] for j in S]}
   target=(TY==0)|np.isin(TC,classes)
   rec[method].append({'budget':k,'four_class_and_normal_metrics':metric(TY[target],p[target]),'all_test_metrics':metric(TY,p),'by_class':byclass})
   scores[method+'_k'+str(k)]=p
 with (OUT/(key+'_test_predictions.csv')).open('w',newline='') as f:
  w=csv.writer(f);w.writerow(['label','class']+list(scores))
  for i in range(len(T)):w.writerow([int(TY[i]),str(TC[i])]+[float(a[i]) for a in scores.values()])
 rec['status']='complete';save()
 del X,Y,C,V,VY,VC,T,TY,TC,train,val,test,model
 torch.cuda.empty_cache()
R['status']='complete';save();print('COMPLETE '+str(OUT),flush=True)
