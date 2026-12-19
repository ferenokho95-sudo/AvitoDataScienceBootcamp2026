import pandas as pd,numpy as np,json,csv
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.model_selection import GroupKFold
A=pd.read_pickle('work/oofB.pkl');T=pd.read_pickle('work/testB.pkl');ch=pd.read_pickle('work/chats.pkl')
def add(F):
    F=F.copy();g=F.groupby('chat_id').p
    F['pmax']=g.transform('max');F['prank']=g.rank(ascending=False,method='first');F['pdiff']=F.pmax-F.p;F['psum']=g.transform('sum')
    F['p2']=g.transform(lambda s:s.nlargest(2).iloc[-1] if len(s)>1 else 0)
    k=F.groupby(['chat_id','s','mi']).p;F['srank']=k.rank(ascending=False,method='first');F['smax']=k.transform('max');F['sn']=k.transform('size');F['sdiff']=F.smax-F.p
    k2=F.groupby(['chat_id','mi']).p;F['mmax']=k2.transform('max');F['msum']=k2.transform('sum')
    F['vmax']=F.groupby(['chat_id','x']).p.transform('max')
    return F
A=add(A);T=add(T)
base=[c for c in A.columns if c not in('di','v','s','e','chat_id','vertical','tgt','y','target','p3')]
def mk(s):return HistGradientBoostingClassifier(max_iter=250,learning_rate=0.05,max_leaf_nodes=15,min_samples_leaf=30,l2_regularization=2.0,random_state=s)
A['p3']=0.0
for tri,tei in GroupKFold(5).split(A,A.y,A.chat_id):
    A.loc[A.index[tei],'p3']=np.mean([mk(s).fit(A.iloc[tri][base],A.iloc[tri].y).predict_proba(A.iloc[tei][base])[:,1] for s in range(2)],0)
T['p3']=np.mean([mk(s).fit(A[base],A.y).predict_proba(T[base])[:,1] for s in range(2)],0)
V=['Goods','Transport','Realty','Services']
def run(col):
    i=A.groupby('chat_id')[col].idxmax();pr=A.loc[i,['chat_id','v',col]].set_index('chat_id')
    best={};res={}
    for v in V:
        c=ch[ch.vertical==v].set_index('chat_id');p=pr.reindex(c.index);Tn=(c.target!='NONE').sum();bs=(-1,0)
        for t in np.arange(0.05,0.9,0.025):
            o=np.where(p[col].fillna(0)>t,p['v'],'NONE');P=(o!='NONE').sum();C=((o!='NONE')&(o==c.target.values)).sum();f=2*C/(P+Tn)
            if f>bs[0]:bs=(f,t)
        res[v]=bs[0];best[v]=bs[1]
    return res,best
for col in ['p','p3']:
    r,b=run(col);print(col,r,np.mean(list(r.values())))
r1,b1=run('p');r3,b3=run('p3')
col,b=('p3',b3) if np.mean(list(r3.values()))>=np.mean(list(r1.values())) else ('p',b1)
test=pd.read_csv('data/test.csv',dtype=str,keep_default_na=False)
i=T.groupby('chat_id')[col].idxmax();pr=T.loc[i].set_index('chat_id')
out=[(c,pr.loc[c,'v'] if c in pr.index and pr.loc[c,col]>b[v] else 'NONE') for c,v in zip(test.chat_id,test.vertical)]
pd.DataFrame(out,columns=['chat_id','target_price']).to_csv('output/answer.csv',index=False,quoting=csv.QUOTE_MINIMAL)
print(col,b,len(out))
