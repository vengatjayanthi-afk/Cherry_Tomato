import pandas as pd,numpy as np, matplotlib.pyplot as plt,sklearn, scipy,PIL,matplotlib,sys
from sklearn.metrics import confusion_matrix,precision_recall_fscore_support
from scipy.stats import t,binomtest
from matplotlib.colors import LinearSegmentedColormap
plt.rcParams.update({'font.family':'DejaVu Serif','font.size':10,'axes.spines.top':False,'axes.spines.right':False})
navy='#16344E';sea='#00796E';rust='#B04D24'
def save(n):
 plt.tight_layout();plt.savefig('fig%d.png'%n,dpi=240,bbox_inches='tight');plt.close()
d=pd.read_csv('split.csv');te=d[d.split=='test'].copy();y=te.y.to_numpy();q=pd.read_csv('runs.csv');p=np.load('pred.npz');s=pd.read_csv('sensor.zip');s['date']=s.createdAt.str[:10]
print(q.groupby('model').agg({'acc':['mean','std'],'f1':['mean','std'],'val':'mean','seconds':'mean','loss':'mean'}).round(5))
n=['Healthy','Early blight','Leaf mold','Septoria','Yellow curl']
w=pd.crosstab(d.y,pd.cut(d.width,[0,256,779,780,1040,10000],labels=['≤256','257–779','780','781–1040','>1040']),normalize='index')*100
a=w.plot.barh(stacked=True,color=[navy,'#7095AD',sea,'#C08238','#E6C189'],figsize=(7.6,2.55),width=.76);a.set_yticklabels(n);a.set_ylabel('');a.set_xlim(0,100);a.set_xlabel('Share within each class (%)');a.legend(ncol=5,loc='lower center',bbox_to_anchor=(.44,1),frameon=False,fontsize=9);save(2)
z=s.groupby('date').size();fig,ax=plt.subplots(figsize=(7.6,2.6));ax.bar(range(len(z)),z,color=[sea]*13+[rust]);ax.set_xticks(range(len(z)),[i[5:] for i in z.index],rotation=40);ax.set_ylabel('Records');ax.set_xlabel('Observed dates in 2024 (MM-DD, UTC+07)');save(3)
pred={}
for m in q.model.unique():
 pr=np.mean([p[m+str(i)] for i in q.seed.unique()],axis=0)
 pred[m]=pr.argmax(1);te[m]=pred[m];te[m+'_confidence']=pr.max(1)
te.to_csv('test_predictions.csv',index=False)
pr=pred['Colour'];cm=confusion_matrix(y,pr);print(cm);pc=precision_recall_fscore_support(y,pr,zero_division=0);print(pc)
fig,ax=plt.subplots(figsize=(7.3,3.2));ax.imshow(cm,aspect='auto',cmap=LinearSegmentedColormap.from_list('cm',['#eff6f6',navy]))
for i,j in np.ndindex(cm.shape):ax.text(j,i,str(cm[i,j]),color='white' if cm[i,j]>cm.max()/2 else navy,ha='center',va='center')
ax.set_xticks(range(5),n,fontsize=9);ax.set_yticks(range(5),n);ax.set_xlabel('Predicted class');ax.set_ylabel('Folder label');save(4)
u=te.Colour_confidence.to_numpy();b=pd.DataFrame({'conf':u,'hit':pr==y}).groupby(pd.cut(u,np.linspace(0,1,6),include_lowest=True),observed=True).agg({'conf':'mean','hit':['mean','size']});print(b,u.mean(),np.mean(pr==y));b.columns=['confidence','accuracy','count'];b.to_csv('calibration.csv')
fig,ax=plt.subplots(figsize=(7.5,2.9));ax.plot([.2,1],[.2,1],'--',color='grey');ax.plot(b.confidence,b.accuracy,'o-',color=sea);ax.set(xlabel='Mean top-class probability',ylabel='Observed accuracy',ylim=(0,1.12),xlim=(.18,1.02))
for _,v in b.iterrows():ax.annotate('n = '+str(int(v['count'])),(v.confidence,v.accuracy),xytext=(0,6),textcoords='offset points',ha='center')
save(5)
a=(pr==y).astype(int);c=(pred['Combined']==y).astype(int)
group=pd.DataFrame({'a':a,'c':c,'n':1,'id':te.group.values}).groupby('id').sum().values
r=group[np.random.default_rng(42).integers(0,len(group),(10000,len(group)))].sum(1)
print('CIs',np.percentile(np.c_[r[:,0],r[:,0]-r[:,1]]/r[:,2,None],[2.5,97.5],axis=0));print('wins',sum(a>c),sum(a<c))
diff=group[:,0]-group[:,1];print('sign',binomtest(sum(diff>0),sum(diff!=0)).pvalue)
print('versions',sys.version,sklearn.__version__,PIL.__version__,np.__version__,pd.__version__)
