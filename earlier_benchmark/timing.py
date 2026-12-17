from features import *
import pandas as pd,zipfile,time,matplotlib.pyplot as plt
from sklearn.ensemble import ExtraTreesClassifier
d=pd.read_csv('split.csv');full=pd.read_csv('inventory.csv');x=np.load('X.npy')[full.path.isin(d.path),:96].astype('float32');tr=d.split=='train';m=ExtraTreesClassifier(n_estimators=200,class_weight='balanced',random_state=42,n_jobs=1).fit(x[tr],d.y[tr])
z=zipfile.ZipFile('TomatoDataset.zip')
def run(paths):
 t=time.perf_counter();a=[]
 for i in paths:
  im=Image.open(io.BytesIO(z.read(i))).convert('RGB').resize((96,96)).convert('HSV')
  a.append(np.concatenate([np.bincount(q.ravel()//8,minlength=32) for q in np.asarray(im).transpose(2,0,1)])/9216)
 m.predict_proba(np.asarray(a,dtype='float32'))
 return time.perf_counter()-t
paths=d[~tr & (d.split=='test')].path
run(paths.iloc[:3]);out=[]
for k in [1,2,3]:
 p=paths.sample(frac=1,random_state=k)
 for n in [16,32,64,152]:
  dt=run(p.iloc[:n]);out.append([k,n,dt,n/dt])
df=pd.DataFrame(out,columns=['repeat','images','seconds','rate']);df.to_csv('time.csv',index=False);print(df.groupby('images').median())
plt.rcParams.update({'font.family':'DejaVu Serif','axes.spines.top':False,'axes.spines.right':False})
fig,ax=plt.subplots(figsize=(7.4,2.55))
for k,b in df.groupby('repeat'):ax.plot(b.images,b.seconds,'o-',label='Run '+str(k))
ax.set(xticks=[16,32,64,152],xlabel='Images read from archive',ylabel='Elapsed time (s)');ax.legend(frameon=False);fig.tight_layout();plt.savefig('fig6.png',dpi=240)
