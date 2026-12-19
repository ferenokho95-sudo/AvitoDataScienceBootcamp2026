import time;t0=time.time()
import pickle,numpy as np,pandas as pd,scipy.sparse as sp,lightgbm as lgb
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.model_selection import GroupKFold
from cand import load
D=pickle.load(open('work/feats.pkl','rb'))
raw={n:load('data/'+n+'.csv') for n in ['train','val','test']}
def prep(n,off=0):
    d,F,C=D[n]; F=F.copy(); F['chat_id']=d.chat_id.values[F.di.values]; F['vertical']=d.vertical.values[F.di.values]; F['ctx']=C
    msgs=raw[n].msgs.values
    L=[];R=[]
    for di,mi,s,e in zip(F.di,F.mi,F.s,F.e):
        t=msgs[di][mi]['text']; L.append(t[max(0,s-14):s].lower()); R.append(t[e:e+14].lower())
    F['cl']=L;F['cr']=R
    # extra: seller reaction
    if 'target' in d: F['tgt']=d.target.values[F.di.values]; F['y']=(F.v==F.tgt).astype(int)
    F['di']=F.di+off
    return F
A=pd.concat([prep('train'),prep('val',100000)],ignore_index=True);T=prep('test',200000)
numc=[c for c in A.columns if c not in('di','v','s','e','chat_id','vertical','ctx','tgt','y','target','cl','cr')]
cv1=CountVectorizer(token_pattern=r'\S+',binary=True,min_df=8,lowercase=False,dtype=np.float32)
cvl=CountVectorizer(analyzer='char',ngram_range=(1,4),binary=True,min_df=15,dtype=np.float32)
cvr=CountVectorizer(analyzer='char',ngram_range=(1,4),binary=True,min_df=15,dtype=np.float32)
allA=pd.concat([A,T],ignore_index=True)
cv1.fit(allA.ctx);cvl.fit(allA.cl);cvr.fit(allA.cr)
def X(F): return sp.hstack([sp.csr_matrix(F[numc].values.astype(np.float32)),cv1.transform(F.ctx),cvl.transform(F.cl),cvr.transform(F.cr)]).tocsr()
print("vec",time.time()-t0,flush=True)
XA=X(A);XT=X(T);print(XA.shape,flush=True)
prm=dict(objective='binary',learning_rate=0.05,num_leaves=31,min_data_in_leaf=20,feature_fraction=0.3,bagging_fraction=0.8,bagging_freq=1,lambda_l2=5,verbose=-1,num_threads=4)
oof=np.zeros(len(A));pt=np.zeros(len(T));its=[]
for k,(tri,tei) in enumerate(GroupKFold(5).split(A,A.y,A.chat_id)):
    dtr=lgb.Dataset(XA[tri],A.y.values[tri]);dv=lgb.Dataset(XA[tei],A.y.values[tei])
    m=lgb.train(prm,dtr,1500,valid_sets=[dv],callbacks=[lgb.early_stopping(60,verbose=False)])
    oof[tei]=m.predict(XA[tei],num_iteration=m.best_iteration);pt+=m.predict(XT,num_iteration=m.best_iteration)/5;print(k,m.best_iteration,flush=True)
A['p']=oof;T['p']=pt
keep=[c for c in A.columns if c not in('ctx','cl','cr')]
A[keep].to_pickle('work/oofB.pkl');T[[c for c in keep if c in T.columns]].to_pickle('work/testB.pkl')

pd.concat([pd.read_pickle('work/feats.pkl')[n][0] for n in ['train','val']],ignore_index=True).to_pickle('work/chats.pkl')
