"""Produce and verify the figures and result tables from completed trials."""
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sklearn.metrics import roc_curve, roc_auc_score, confusion_matrix, accuracy_score, precision_score, recall_score, f1_score
from hw8 import METHODS, METRICS, load_data
ROOT=Path(__file__).resolve().parent; OUT=ROOT/'results'; FIG=OUT/'figures'; FIG.mkdir(exist_ok=True)
plt.rcParams.update({'font.size':11,'axes.spines.top':False,'axes.spines.right':False,'figure.dpi':140})
q1=pd.read_csv(OUT/'q1_metrics.csv'); pred=pd.read_csv(OUT/'q1_run1_predictions.csv'); q2=pd.read_csv(OUT/'q2_errors.csv'); diag=pd.read_csv(OUT/'q1_diagnostics.csv')
assert len(q1)==240 and not q1.duplicated(['run','method','split']).any() and (q1.groupby(['method','split']).size()==30).all()
assert len(q2)==9000 and not q2.duplicated(['run','method','pool_size']).any() and (q2.groupby(['method','pool_size']).size()==50).all()
assert set(q2.pool_size)==set(range(10,901,10)) and set(q1.run)==set(range(1,31)) and set(q2.run)==set(range(1,51))
assert np.isfinite(q1[METRICS]).all().all() and q1[METRICS].ge(0).all().all() and q1[METRICS].le(1).all().all()
assert q2.test_error.between(0,1).all() and (diag.pseudo_added==228).all()
assert np.allclose(q2.test_error*472,np.round(q2.test_error*472))
paired=q2.pivot(index=['run','pool_size'],columns='method',values='test_error')
assert np.allclose(paired.loc[(slice(None),10),'Active'],paired.loc[(slice(None),10),'Passive'])
assert np.allclose(paired.loc[(slice(None),900),'Active'],paired.loc[(slice(None),900),'Passive'])
means=q1.groupby(['method','split'])[METRICS].mean().reindex(pd.MultiIndex.from_product([METHODS,['train','test']],names=['method','split']))
means.to_csv(OUT/'q1_average_metrics.csv')
cmrows=[]
for idx,method in enumerate(METHODS,1):
    fig,ax=plt.subplots(figsize=(6.4,3.45),layout='constrained')
    for split,style in [('train','-'),('test','--')]:
        d=pred[(pred.method==method)&(pred.split==split)]; n=456 if split=='train' else 113; assert len(d)==n
        t=d.truth.to_numpy(int); p=d.prediction.astype(int).to_numpy(); s=d.score.to_numpy()
        actual=np.array([accuracy_score(t,p),precision_score(t,p,zero_division=0),recall_score(t,p,zero_division=0),f1_score(t,p,zero_division=0),roc_auc_score(t,s)])
        expected=q1[(q1.run==1)&(q1.method==method)&(q1.split==split)][METRICS].iloc[0].to_numpy(float)
        assert np.allclose(actual,expected)
        tn,fp,fn,tp=confusion_matrix(t,p,labels=[0,1]).ravel(); cmrows.append([method,split,tn,fp,fn,tp])
        fpr,tpr,_=roc_curve(t,s); ax.plot(fpr,tpr,style,lw=1.9,label=f'{split.capitalize()} (AUC = {actual[-1]:.4f})')
    ax.plot([0,1],[0,1],':',color='0.55',label='Chance'); ax.set(xlabel='False positive rate',ylabel='True positive rate',xlim=(0,1),ylim=(0,1.015),title=f'{method}: ROC curves (run 1)'); ax.legend(loc='lower right',fontsize=9,frameon=False); ax.grid(alpha=.15)
    fig.savefig(FIG/f'roc_{idx}.png',dpi=190); plt.close(fig)
cm=pd.DataFrame(cmrows,columns=['method','split','TN','FP','FN','TP']); cm.to_csv(OUT/'q1_run1_confusion.csv',index=False)
curve=q2.groupby(['pool_size','method']).test_error.agg(['mean','std','count']).reset_index(); curve.to_csv(OUT/'q2_learning_curve.csv',index=False)
wide=curve.pivot(index='pool_size',columns='method',values='mean'); fig,ax=plt.subplots(figsize=(7.0,3.75),layout='constrained')
for mode,style in [('Passive','--'),('Active','-')]: ax.plot(wide.index,wide[mode]*100,style,lw=1.8,label=mode+' learning')
ax.set(xlabel='Number of labeled training instances',ylabel='Mean test error (%)',title='Active vs. passive learning (50 trials)',xlim=(10,900)); ax.legend(frameon=False); ax.grid(alpha=.2); fig.savefig(FIG/'q2_learning_curve.png',dpi=190); plt.close(fig)
print(means.round(4)); print(wide.loc[[10,20,50,100,200,400,600,900]].round(5)); print('Verified 240 metric rows, 9,000 errors, 8 confusion matrices and 8 ROC curves.');
