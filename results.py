import numpy as np,pandas as pd,matplotlib.pyplot as plt
from sklearn.metrics import accuracy_score,f1_score,confusion_matrix,cohen_kappa_score,precision_recall_fscore_support
from scipy.stats import binomtest
seeds=[42,123,2024,2025,2026]
nav='#16344e';teal='#00796E';orange='#b45224'
plt.rcParams.update({'font.family':'DejaVu Serif','font.size':10,'axes.spines.top':False,'axes.spines.right':False})
def save(i):
 plt.tight_layout();plt.savefig('plot%d.png'%i,bbox_inches='tight',dpi=220);plt.close()
def ci(g,a):
 r=pd.DataFrame({'g':g,'a':a,'n':1}).groupby('g').sum().values
 z=r[np.random.default_rng(42).integers(0,len(r),(10000,len(r)))].sum(1)
 return np.percentile(z[:,0]/z[:,1],[2.5,97.5])
def stats(k):
 d=pd.read_csv(k+'.csv');te=d[d.split=='test'];y=te.y.values;g=te.group.values
 arr=[];runs=[];curves=[]
 for seed in seeds:
  z=np.load(k+str(seed)+'.npz');p=z['p'];b=p.argmax(1);arr.append(p);curves.append(z['log'][:,2])
  runs.append([seed,int(z['epoch']),float(z['seconds']),float(z['val']),accuracy_score(y,b),f1_score(y,b,average='macro'),abs(y-b).mean(),cohen_kappa_score(y,b,weights='quadratic')])
 df=pd.DataFrame(runs,columns=['seed','epoch','sec','val','acc','f1','mae','qwk'])
 if k=='split':df=df.drop(columns=['mae','qwk'])
 df.to_csv(k+'_metrics.csv',index=False);print(k,df.round(4).to_string(index=False),df.mean().round(5).to_dict(),df.std().round(5).to_dict())
 p=np.mean(arr,0);b=p.argmax(1);hit=(y==b).astype(int);cm=confusion_matrix(y,b)
 print('ensemble',sum(hit),ci(g,hit),cm,'conf',p.max(1).mean(),f1_score(y,b,average='macro'))
 res=te.copy();res['pred']=b
 for i in range(p.shape[1]):res['prob'+str(i)]=p[:,i]
 res.to_csv(k+'_test.csv',index=False)
 if k=='split':
  a=np.load('linear.npy').argmax(1);h=(a==y).astype(int);delta=hit-h
  sd=pd.Series(delta).groupby(g).sum();print('linear',sum(h),f1_score(y,a,average='macro'),ci(g,delta),sum(sd>0),sum(sd<0),binomtest(sum(sd>0),sum(sd!=0)).pvalue)
  print(np.array(precision_recall_fscore_support(y,b)).round(4))
 else:print('ordinal',abs(b-y).mean(),abs(y-p@np.arange(3)).mean(),cohen_kappa_score(y,b,weights='quadratic'))
 return np.array(curves),cm
def make():
 c,m=stats('split');s,n=stats('severity')
 fig,axes=plt.subplots(1,2,figsize=(7.6,2.8))
 for a,cur,name in zip(axes,[c,s],['Disease classification','Ordinal grading']):
  a.plot(range(1,9),cur.T,color='#adc4cc',lw=1);a.plot(range(1,9),cur.mean(0),color=teal,lw=2);a.set(title=name,xlabel='Epoch',xticks=range(1,9))
 axes[0].set_ylabel('Validation macro-F1');save(4)
 for i,cm,labs in [(5,m,['Healthy','Early blight','Leaf mold','Septoria','Yellow curl']),(6,n,['Initial','Intermediate','Advanced'])]:
  fig,a=plt.subplots(figsize=(7.2,2.9 if i==5 else 2.2));a.imshow(cm,cmap='Blues',aspect='auto',vmin=0)
  for u,v in np.ndindex(cm.shape):a.text(v,u,str(cm[u,v]),ha='center',va='center',color='white' if cm[u,v]>cm.max()*.55 else nav)
  a.set_xticks(range(len(labs)),labs,fontsize=9);a.set_yticks(range(len(labs)),labs);a.set(xlabel='Predicted',ylabel='Source label');save(i)
 v=pd.read_csv('delete.csv');a=v.original-v.ranked;b=v.original-v.random;print('delete',v.mean(),a.mean(),b.mean(),ci(pd.read_csv('split_test.csv').group.values,(a-b).values))
 print('zero cams',sum(np.load('cam.npy').max(1)==0))
 print('point',pd.read_csv('point.csv').mean(numeric_only=True),np.bincount(np.load('external.npy').argmax(1),minlength=5))
 t=np.loadtxt('pipeline.txt');print('timing',np.percentile(t,[50,95]),1000/t.mean())
 fig,ax=plt.subplots(figsize=(7,2.6));ax.scatter(b,a,s=15,alpha=.6,c=teal);ax.plot([-.5,1],[-.5,1],'--',color='grey');ax.set(xlabel='Probability drop after random deletion',ylabel='Grad-CAM deletion drop');save(7)
if __name__=='__main__':make()
