import zipfile,collections,pandas as pd,numpy as np,io,hashlib
from PIL import Image
from scipy.sparse.csgraph import connected_components
from sklearn.model_selection import StratifiedGroupKFold
a=zipfile.ZipFile('prog.zip')
rec=[]
for s in sorted(a.namelist()):
 if '/dataset_Final/' not in s or '/labels/' not in s or not s.endswith('.txt'):continue
 ann=[list(map(float,v.split())) for v in a.read(s).decode().splitlines() if v.strip()]
 labs=set(int(v[0]) for v in ann)
 if len(labs)!=1 or max(labs)>2:continue
 key=s.split('/')[-1].split('.rf.')[0];path=s.replace('/labels/','/images/')[:-4]+'.jpg'
 rec.append([path,key,next(iter(labs)),len(ann)])
d=pd.DataFrame(rec,columns=['path','parent','y','boxes'])
print(pd.crosstab(d.y,d.path.str.split('/').str[2]),len(d),d.parent.nunique(),flush=True)
d=d[d.groupby('parent').y.transform('nunique')==1].drop_duplicates('parent')
print(d.y.value_counts(),flush=True)
d=d.groupby('y').sample(n=min(150,d.y.value_counts().min()),random_state=42).sort_values('path').reset_index(drop=True)
def dh(s):
 im=Image.open(io.BytesIO(a.read(s))).convert('L');x=np.asarray(im.resize((9,8)))
 return int.from_bytes(np.packbits(x[:,1:]>x[:,:-1]).tobytes(),'big')
h=np.array([dh(s) for s in d.path],dtype='uint64')
_,g=connected_components(np.bitwise_count(h[:,None]^h[None,:])<=4,directed=False)
d['group']=g;d['split']='train'
for i,(_,v) in enumerate(StratifiedGroupKFold(5,shuffle=True,random_state=42).split(d,d.y,g)):
 if i<2:d.loc[v,'split']=['test','valid'][i]
print(pd.crosstab(d.y,d.split),len(set(g)));d.to_csv('severity.csv',index=False)
