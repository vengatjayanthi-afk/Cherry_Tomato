from features import *
from multiprocessing import Pool
import zipfile,pandas as pd
def init():
 global z
 z=zipfile.ZipFile('TomatoDataset.zip')
def get(i):
 b=z.read(i);im=Image.open(io.BytesIO(b));h,x,sha=features(b)
 return [i,i.split('___')[1].split('/')[0],im.width,im.height,sha,h],x
if __name__=='__main__':
 names=sorted(i for i in zipfile.ZipFile('TomatoDataset.zip').namelist() if i.lower().endswith('.jpg'))
 with Pool(6,initializer=init) as pool:r=list(pool.imap(get,names,4))
 d=pd.DataFrame([a for a,b in r],columns=['path','label','width','height','pixels_sha256','dhash']);d.to_csv('inventory.csv',index=False);np.save('X.npy',np.stack([b for a,b in r]));print(pd.crosstab(d.label,d.width==256));print(d.pixels_sha256.nunique())
