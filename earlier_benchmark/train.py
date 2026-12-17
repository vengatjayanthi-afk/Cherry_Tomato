import numpy as np,pandas as pd,time,os,pickle
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.metrics import accuracy_score,f1_score,log_loss
from scipy.sparse.csgraph import connected_components
from scipy.stats import t
d=pd.read_csv('inventory.csv')
labels=['healthy','Early_blight','Leaf_Mold','Septoria_leaf_spot','Tomato_Yellow_Leaf_Curl_Virus']
d=d[d.label.isin(labels)].copy();x=np.load('X.npy')[d.index];y=np.array([labels.index(k) for k in d.label]);h=d.dhash.to_numpy('uint64')
n,g=connected_components(np.bitwise_count(h[:,None]^h[None,:])<=4,directed=False)
d['group']=g;print('groups',n,'cross label',sum(d.groupby('group').label.nunique()>1))
sp=np.full(len(y),'train')
for i,(_,v) in enumerate(StratifiedGroupKFold(7,shuffle=True,random_state=42).split(x,y,g)):
 if i<2:sp[v]=['test','valid'][i]
d['split']=sp;d['y']=y;d.to_csv('split.csv',index=False);print(pd.crosstab(d.label,sp));print(d.groupby('split').group.nunique())
tr=sp=='train';te=sp=='test';va=sp=='valid'
rows=[];pred={}
for name,sl in [('Dimensions',None),('Colour',slice(0,96)),('Texture',slice(96,None)),('Combined',slice(None))]:
 a=d[['width','height']].to_numpy('float32') if sl is None else x[:,sl].astype('float32')
 for seed in [42,123,2024,2025,2026]:
  m=ExtraTreesClassifier(n_estimators=200,random_state=seed,class_weight='balanced',n_jobs=1)
  tic=time.perf_counter();m.fit(a[tr],y[tr]);tfit=time.perf_counter()-tic
  p=m.predict_proba(a[te]);pred[name+str(seed)]=p;pr=p.argmax(1)
  rows.append([name,seed,tfit,len(pickle.dumps(m))/1e6,accuracy_score(y[va],m.predict(a[va])),accuracy_score(y[te],pr),f1_score(y[te],pr,average='macro'),log_loss(y[te],p)])
  if name=='Combined' and seed==42:
   b=[]
   for size in [1,2,4,8,16,32]:
    z=a[te][:size];m.predict_proba(z);ts=[]
    for _ in range(40):
     tic=time.perf_counter();m.predict_proba(z);ts.append(1000*(time.perf_counter()-tic))
    b.append([size,np.median(ts),np.percentile(ts,95),1000*size/np.mean(ts)])
   pd.DataFrame(b,columns=['batch','median_ms','p95_ms','items_s']).to_csv('batch.csv',index=False)
r=pd.DataFrame(rows,columns=['model','seed','seconds','MB','val','acc','f1','loss']);r.to_csv('runs.csv',index=False);np.savez('pred.npz',**pred);print(r.round(4).to_string(index=False))
