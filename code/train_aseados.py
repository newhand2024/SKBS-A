#!/usr/bin/env python3
"""Seven simplified research-inspired baselines, same fixed InSDN split."""
import os,argparse,hashlib,json,random,sys,time
from pathlib import Path
import numpy as np,torch
from torch import nn
from torch.utils.data import DataLoader
CODE=Path(__file__).resolve().parent;P=Path(os.environ.get('SKBS_WORKSPACE',str(CODE.parent/'workspace'))).resolve();sys.path.insert(0,str(CODE))
from window_dataset import create_datasets
from resnet_mamba import MambaResidualBlock
MAN=P/'experiments/aseados_hybrid7_20261112a/prepared/split_manifest.json'
PAPERS={'cnn_lstm':'https://ieeexplore.ieee.org/document/9889698/','cnn_gru':'https://link.springer.com/article/10.1007/s40747-023-01313-y','cnn_bilstm':'https://pmc.ncbi.nlm.nih.gov/articles/PMC11902464/','cnn_transformer':'https://ieeexplore.ieee.org/document/10434006/','gru_attention':'https://link.springer.com/article/10.1007/s40747-024-01577-y','ae_lstm':'https://ieeexplore.ieee.org/abstract/document/10101759','cnn_mamba':'https://www.mdpi.com/2079-9292/15/10/2096'}
class Model(nn.Module):
 def __init__(self,kind):
  super().__init__();self.kind=kind;self.conv=nn.Conv1d(43,32,3,padding=1) if kind.startswith('cnn_') else None;self.proj=nn.Linear(43,32) if not self.conv else None
  if kind in ('cnn_lstm','cnn_gru','cnn_bilstm','gru_attention','ae_lstm'):
   cls=nn.GRU if kind in ('cnn_gru','gru_attention') else nn.LSTM;bi=kind=='cnn_bilstm';self.seq=cls(32,32,batch_first=True,bidirectional=bi);d=64 if bi else 32
  elif kind=='cnn_transformer':
   self.pos=nn.Parameter(torch.zeros(1,20,32));self.seq=nn.TransformerEncoder(nn.TransformerEncoderLayer(32,4,dim_feedforward=64,dropout=.1,batch_first=True),num_layers=1);d=32
  else:self.seq=MambaResidualBlock(32,8,4,2,.1);d=32
  self.att=nn.Linear(d,1) if kind=='gru_attention' else None;self.decoder=nn.Linear(32,43) if kind=='ae_lstm' else None;self.head=nn.Linear(d*2,2)
 def forward(self,x):
  z=torch.relu(self.conv(x.transpose(1,2)).transpose(1,2)) if self.conv is not None else torch.relu(self.proj(x));reconstruction=self.decoder(z) if self.decoder is not None else None
  if self.kind=='cnn_transformer':h=self.seq(z+self.pos)
  elif self.kind=='cnn_mamba':h=self.seq(z)
  else:h=self.seq(z)[0]
  pooled=(torch.softmax(self.att(h),dim=1)*h).sum(1) if self.att is not None else h.mean(1)
  return self.head(torch.cat([h[:,-1],pooled],dim=-1)),reconstruction
def metrics(model,loader,device):
 model.eval();cm=np.zeros((2,2),dtype=np.int64)
 with torch.no_grad():
  for x,y in loader:
   pred=model(x.to(device))[0].argmax(1).cpu().numpy();truth=y.numpy()
   for i in (0,1):
    for j in (0,1):cm[i,j]+=int(np.sum((truth==i)&(pred==j)))
 tn,fp,fn,tp=map(int,(cm[0,0],cm[0,1],cm[1,0],cm[1,1]));pr=tp/(tp+fp) if tp+fp else None;rc=tp/(tp+fn) if tp+fn else None;f1=2*tp/(2*tp+fp+fn) if 2*tp+fp+fn else None;nf1=2*tn/(2*tn+fp+fn) if 2*tn+fp+fn else None
 return {'samples':int(cm.sum()),'accuracy':(tp+tn)/int(cm.sum()),'precision_attack':pr,'recall_attack':rc,'f1_attack':f1,'macro_f1':(f1+nf1)/2,'confusion':{'TN':tn,'FP':fp,'FN':fn,'TP':tp},'threshold':.5}
def main():
 ap=argparse.ArgumentParser();ap.add_argument('--out',type=Path,required=True);ap.add_argument('--epochs',type=int,default=3);a=ap.parse_args();seed=20261109;torch.set_num_threads(2)
 if not torch.cuda.is_available() or torch.cuda.mem_get_info()[0]<1536*1024**2:raise RuntimeError('insufficient GPU memory')
 torch.cuda.set_per_process_memory_fraction(.025,0);device=torch.device('cuda');tr,val,test=create_datasets(MAN,sampled_validation=False);a.out.mkdir(parents=True,exist_ok=False);summary={'status':'training','seed':seed,'epochs_max':a.epochs,'data':{'manifest':str(MAN),'train':len(tr),'validation':len(val),'test':len(test),'window':20,'stride':5},'selection':'best validation attack F1 at fixed threshold 0.5; test only after best model selected','papers':PAPERS,'models':{},'limitations':['simplified research-inspired models, not paper reproductions','AE-LSTM uses jointly trained reconstruction regularizer, not original two-stage implementation','existing dataset split may be vulnerable to source/protocol shortcuts or overlapping temporal windows; inspect split construction before interpretation','binary non-Normal is not exclusively DDoS','feature sequences and timing semantics depend on dataset preparation']}
 def save():
  p=a.out/'summary.tmp';p.write_text(json.dumps(summary,indent=2));p.replace(a.out/'summary.json')
 save()
 for kind in PAPERS:
  random.seed(seed);np.random.seed(seed);torch.manual_seed(seed);torch.cuda.manual_seed_all(seed);model=Model(kind).to(device);params=sum(p.numel() for p in model.parameters());opt=torch.optim.Adam(model.parameters(),lr=.001);criterion=nn.CrossEntropyLoss();train=DataLoader(tr,batch_size=256,shuffle=True,num_workers=0,generator=torch.Generator().manual_seed(seed));vl=DataLoader(val,batch_size=512,shuffle=False,num_workers=0);tl=DataLoader(test,batch_size=512,shuffle=False,num_workers=0);path=a.out/(kind+'_best.pt');hist=[];best=-1;start=time.time()
  for epoch in range(1,a.epochs+1):
   model.train();ls=[]
   for x,y in train:
    x=x.to(device);y=y.to(device);opt.zero_grad(set_to_none=True);logits,recon=model(x);loss=criterion(logits,y)
    if recon is not None:loss=loss+.01*nn.functional.mse_loss(recon,x)
    loss.backward();nn.utils.clip_grad_norm_(model.parameters(),1);opt.step();ls.append(loss.item())
   v=metrics(model,vl,device);h={'epoch':epoch,'mean_loss':float(np.mean(ls)),'validation':v};hist.append(h);print(json.dumps({'model':kind,**h}),flush=True)
   if v['f1_attack']>best:best=v['f1_attack'];bestepoch=epoch;torch.save({'model':kind,'state_dict':model.state_dict(),'epoch':epoch},path)
   summary['models'][kind]={'status':'training','history':hist,'best_epoch':bestepoch,'parameters':params};save()
  model.load_state_dict(torch.load(path,map_location=device,weights_only=True)['state_dict']);testm=metrics(model,tl,device);summary['models'][kind]={'status':'complete','history':hist,'best_epoch':bestepoch,'parameters':params,'test':testm,'checkpoint_sha256':hashlib.sha256(path.read_bytes()).hexdigest(),'elapsed_seconds':time.time()-start};save();print(json.dumps({'model':kind,'status':'complete','test':testm}),flush=True);del model,opt,train,vl,tl;torch.cuda.empty_cache()
 summary['status']='complete';save();print(json.dumps({'status':'complete','output':str(a.out)}),flush=True)
if __name__=='__main__':main()
