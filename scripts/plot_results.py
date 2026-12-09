"""Recreate English FNR data charts directly from released result reports.

These are fresh renderings of the same data, not pixel-identical publication assets.
"""
import json
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
ROOT=Path(__file__).resolve().parents[1];OUT=ROOT/'generated_figures';OUT.mkdir(exist_ok=True)
attack=json.loads((ROOT/'results/attack/report.json').read_text())
transfer=json.loads((ROOT/'results/transfer/report.json').read_text())
defense=json.loads((ROOT/'results/defense/report.json').read_text())
plt.rcParams.update({'font.family':'serif','font.size':9,'svg.fonttype':'path'})
def save(fig,name):
 for ext in ['pdf','svg','png']:fig.savefig(OUT/f'{name}.{ext}',dpi=300,bbox_inches='tight')
 plt.close(fig)
fig,ax=plt.subplots(figsize=(4,3.1))
for ds,label,style in [('insdn','InSDN','o-'),('aseados','ASEADOS-SDN-IoT','s--')]:
 y=[row['four_class_and_normal_metrics']['FNR']*100 for row in attack['datasets'][ds]['stratified_beam']]
 ax.plot(range(1,7),y,style,label=label)
ax.set(xlabel='Maximum number of perturbed features',ylabel='FNR/%',ylim=(0,70));ax.tick_params(direction='in');ax.legend();save(fig,'Figure_3')
kinds=['cnn_gru','cnn_bilstm','cnn_transformer','gru_attention','ae_lstm','cnn_mamba']
names=['CNN-GRU','CNN-BiLSTM','CNN-Transformer','GRU-Attention','AE-LSTM','CNN-Mamba']
for ds,fig_att,fig_def in [('insdn',4,6),('aseados',5,7)]:
 for defended,num in [(False,fig_att),(True,fig_def)]:
  models=transfer['datasets'][ds]['models'];x=np.arange(6)
  before=[models[k]['modified' if defended else 'clean']['FNR']*100 for k in kinds]
  after=[defense['datasets'][ds]['models'][k]['scheme_B']['modified']['FNR']*100 if defended else models[k]['modified']['FNR']*100 for k in kinds]
  fig,ax=plt.subplots(figsize=(4,3.8));ax.bar(x-.2,before,.4,color='#ddd',edgecolor='black',label='Undefended' if defended else 'Unperturbed');ax.bar(x+.2,after,.4,color='#666',edgecolor='black',label='Defended' if defended else 'Perturbed')
  ax.set_yscale('log');ax.set_ylim(.01,150);ax.set_ylabel('FNR/% (log scale)');ax.set_xlabel('Detection model');ax.set_xticks(x,names,rotation=55,ha='right');ax.legend(loc='upper center',bbox_to_anchor=(.5,1.18),ncol=2);save(fig,f'Figure_{num}')
