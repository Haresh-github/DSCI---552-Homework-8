"""DSCI 552 Homework 8: full reproducible Monte Carlo experiments."""
import os
for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'): os.environ[k]='1'
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.special import softmax
from sklearn import config_context
from sklearn.cluster import KMeans, SpectralClustering
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler, MinMaxScaler
from sklearn.svm import LinearSVC
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score
from joblib import Parallel, delayed
ROOT=Path(__file__).resolve().parent
DATA,OUT=ROOT/'data',ROOT/'results'
C1=[.001,.01,.03,.1,.3,1,3,10,30]; C2=[.001,.01,.1,1,10]
METHODS=['Supervised SVM','Self-training SVM','K-means','Spectral clustering']
METRICS=['accuracy','precision','recall','f1','auc']
def load_data():
    d=pd.read_csv(DATA/'wdbc.data',header=None); b=pd.read_csv(DATA/'data_banknote_authentication.txt',header=None)
    assert d.shape==(569,32) and b.shape==(1372,5) and d[0].is_unique
    assert not d.isna().any().any() and not b.isna().any().any()
    assert d[1].value_counts().to_dict()=={'B':357,'M':212} and b[4].value_counts().to_dict()=={0:762,1:610}
    return d.iloc[:,2:].to_numpy(float),(d[1]=='M').to_numpy(int),b.iloc[:,:4].to_numpy(float),b[4].to_numpy(int)
def fit_svm(x,y,c):
    """L1 linear squared-hinge SVM; use the same convex objective if LIBLINEAR stalls."""
    import warnings
    from sklearn.exceptions import ConvergenceWarning
    from scipy.optimize import minimize
    m=LinearSVC(penalty='l1',dual=False,loss='squared_hinge',C=float(c),tol=1e-3,max_iter=2000,random_state=42)
    with config_context(skip_parameter_validation=True):
        with warnings.catch_warnings():
            warnings.simplefilter('ignore',ConvergenceWarning)
            m.fit(x,y)
    if m.n_iter_ >= m.max_iter:
        # LIBLINEAR regularizes the synthetic intercept feature too (intercept_scaling=1).
        z=np.column_stack((x,np.ones(len(x))))*(2*y-1)[:,None]
        n=z.shape[1]; w=np.r_[m.coef_[0],m.intercept_[0]]
        def objective(v):
            w=v[:n]-v[n:]; r=np.maximum(0,1-z@w)
            g=-2*(z.T@r)
            return (v.sum()/c+r@r)/len(y), np.r_[1/c+g,1/c-g]/len(y)
        sol=minimize(objective,np.r_[np.maximum(w,0),np.maximum(-w,0)],jac=True,method='L-BFGS-B',bounds=[(0,None)]*(2*n),options={'maxiter':1500,'ftol':1e-9,'gtol':1e-5})
        if not sol.success:
            sol=minimize(objective,sol.x,jac=True,method='SLSQP',bounds=[(0,None)]*(2*n),options={'maxiter':1000,'ftol':1e-9})
        if not sol.success: raise RuntimeError(f'Convex fallback failed: {sol.message}')
        w=sol.x[:n]-sol.x[n:]; m.coef_=w[:-1][None,:]; m.intercept_=w[-1:]
    return m
def margin(m,x): return x@m.coef_[0]+m.intercept_[0]
def tune(x,y,grid,seed):
    """Five-fold stratified CV, training-fold-only scaling, accuracy criterion."""
    assert np.bincount(y,minlength=2).min()>=5
    scores=np.zeros(len(grid))
    for tr,va in StratifiedKFold(5,shuffle=True,random_state=seed).split(x,y):
        sc=StandardScaler().fit(x[tr]); a,b=sc.transform(x[tr]),sc.transform(x[va])
        for j,c in enumerate(grid): scores[j]+=np.mean((margin(fit_svm(a,y[tr],c),b)>0)==y[va])
    c=grid[np.argmax(scores)]; sc=StandardScaler().fit(x)
    return sc,fit_svm(sc.transform(x),y,c),c

def q1_run(i,x,y):
    rng=np.random.default_rng(1000+i)
    te=np.sort(np.concatenate([rng.choice(np.flatnonzero(y==k),round(.2*sum(y==k)),replace=False) for k in (0,1)])); tr=np.setdiff1d(np.arange(len(y)),te)
    a,b,ya,yb=x[tr],x[te],y[tr],y[te]
    assert len(tr)==456 and len(te)==113
    rows=[]; preds=[]; diag={'run':i+1}
    def record(name,p1,s1,p2,s2):
        for split,t,p,s in [('train',ya,p1,s1),('test',yb,p2,s2)]:
            rows.append([i+1,name,split,accuracy_score(t,p),precision_score(t,p,zero_division=0),recall_score(t,p,zero_division=0),f1_score(t,p,zero_division=0),roc_auc_score(t,s)])
            if i==0: preds.append(pd.DataFrame({'method':name,'split':split,'truth':t,'prediction':p,'score':s}))
    # Supervised learning
    sc,m,c=tune(a,ya,C1,1000+i); diag['supervised_C']=c
    s1,s2=margin(m,sc.transform(a)),margin(m,sc.transform(b)); record(METHODS[0],s1>0,s1,s2>0,s2)
    # Self-training: keep the initial scaling and CV-selected C fixed.
    pool=np.sort(np.concatenate([rng.choice(np.flatnonzero(ya==k),sum(ya==k)//2,replace=False) for k in (0,1)]))
    unused=np.setdiff1d(np.arange(len(a)),pool); known=ya[pool].copy(); initial=len(pool)
    sc,m,c=tune(a[pool],known,C1,2000+i); diag['self_C']=c; za,zb=sc.transform(a),sc.transform(b)
    while len(unused):
        s=margin(m,za[unused]); j=np.argmax(abs(s)); pool=np.append(pool,unused[j]); known=np.append(known,int(s[j]>0)); unused=np.delete(unused,j)
        m=fit_svm(za[pool],known,c)
    assert initial==228 and len(np.unique(pool))==456
    diag['pseudo_added']=len(pool)-initial
    s1,s2=margin(m,za),margin(m,zb); record(METHODS[1],s1>0,s1,s2>0,s2)
    # K-means: random restarts, min-max scaling, training-only majority votes.
    sc=MinMaxScaler().fit(a); za,zb=sc.transform(a),sc.transform(b)
    km=KMeans(n_clusters=2,init='random',n_init=30,random_state=3000+i).fit(za)
    d1,d2=km.transform(za),km.transform(zb)
    votes=np.array([ya[np.argsort(d1[:,j],kind='stable')[:30]].mean() for j in range(2)]); labels=(votes>.5).astype(int)
    record(METHODS[2],labels[km.labels_],softmax(-d1,axis=1)@labels,labels[km.predict(zb)],softmax(-d2,axis=1)@labels)
    diag.update(kmeans_inertia=km.inertia_,kmeans_vote0=votes[0],kmeans_vote1=votes[1])
    # Spectral clustering: joint transductive fit for test, no test labels used.
    def spec(z):
        cl=SpectralClustering(n_clusters=2,affinity='rbf',gamma=1.,n_init=30,random_state=4000+i).fit_predict(z)
        votes=np.array([ya[cl[:len(a)]==j].mean() if np.any(cl[:len(a)]==j) else .5 for j in range(2)])
        return votes[cl]>.5,votes[cl],np.bincount(cl,minlength=2),votes
    p1,s1,counts,v1=spec(za); p2,s2,jcounts,v2=spec(np.vstack([za,zb]))
    record(METHODS[3],p1,s1,p2[len(a):],s2[len(a):])
    diag.update(spectral_train_cluster0=counts[0],spectral_joint_cluster0=jcounts[0],spectral_train_vote0=v1[0],spectral_train_vote1=v1[1],spectral_joint_vote0=v2[0],spectral_joint_vote1=v2[1])
    return rows,preds,diag

def q2_run(i,x,y,xt,yt):
    rng=np.random.default_rng(5000+i)
    initial=np.sort(np.concatenate([rng.choice(np.flatnonzero(y==k),5,replace=False) for k in (0,1)]))
    rest=np.setdiff1d(np.arange(len(y)),initial); order=rng.permutation(rest); rows=[]
    for mode in ('Passive','Active'):
        pool=initial.copy(); unused=rest.copy()
        for step in range(90):
            pool=np.sort(pool)
            assert len(pool)==10*(step+1) and len(np.unique(pool))==len(pool) and len(unused)+len(pool)==900 and not np.intersect1d(pool,unused).size
            sc,m,c=tune(x[pool],y[pool],C2,6000+i)
            rows.append([i+1,mode,len(pool),np.mean((margin(m,sc.transform(xt))>0)!=yt),c])
            if step==89: break
            if mode=='Passive': add=order[step*10:(step+1)*10]
            else: add=unused[np.lexsort((rng.random(len(unused)),abs(margin(m,sc.transform(x[unused])))))[:10]]
            pool=np.concatenate([pool,add]); unused=np.setdiff1d(unused,add)
    pd.DataFrame(rows,columns=['run','method','pool_size','test_error','C']).to_csv(OUT/f'q2_trial_{i+1:02d}.csv',index=False)
    return rows

def run_all(jobs=4):
    OUT.mkdir(exist_ok=True); x,y,b,by=load_data()
    q1=Parallel(n_jobs=jobs,verbose=5)(delayed(q1_run)(i,x,y) for i in range(30))
    pd.DataFrame([r for m,_,_ in q1 for r in m],columns=['run','method','split',*METRICS]).to_csv(OUT/'q1_metrics.csv',index=False)
    pd.concat(q1[0][1],ignore_index=True).to_csv(OUT/'q1_run1_predictions.csv',index=False)
    pd.DataFrame([d for _,_,d in q1]).to_csv(OUT/'q1_diagnostics.csv',index=False)
    print('Q1 completed',flush=True)
    rng=np.random.default_rng(2026); te=np.sort(rng.choice(len(b),472,replace=False)); tr=np.setdiff1d(np.arange(len(b)),te)
    np.savez(OUT/'q2_split.npz',train=tr,test=te)
    q2=Parallel(n_jobs=jobs,verbose=5)(delayed(q2_run)(i,b[tr],by[tr],b[te],by[te]) for i in range(50))
    pd.DataFrame([r for group in q2 for r in group],columns=['run','method','pool_size','test_error','C']).to_csv(OUT/'q2_errors.csv',index=False)
    print('Q2 completed',flush=True)
if __name__=='__main__': run_all()
