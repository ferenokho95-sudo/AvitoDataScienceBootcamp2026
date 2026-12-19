import re,numpy as np,pandas as pd,pickle
from cand import spans,load
MULT=[(r'^(?:млн|мл|мил|м\b|лям|миллион)',1e6),(r'^(?:к|k|т|тр|тыс|тис|тыщ|кк)',1e3)]
def val(t):
    m=re.match(r'\d+(?:[.,]\d{3})+(?:[.,]\d+)?|\d+(?:[ \u00a0]\d{3})+(?:[.,]\d+)?|\d+(?:[.,]\d+)?',t)
    if not m: return np.nan,''
    n=m.group(0)
    try:
        if re.fullmatch(r'\d+(?:[.,]\d{3})+',n) : x=float(re.sub(r'[.,]','',n))
        else: x=float(re.sub(r'[ \u00a0]','',n).replace(',','.'))
    except Exception:
        try: x=float(re.sub(r'[^\d]','',n))
        except Exception: return np.nan,''
    rest=t[m.end():].strip().lower()
    mu=1
    for p,k in MULT:
        if re.match(p,rest): mu=k;break
    return x*mu,rest
tokre=re.compile(r'\w+|[^\w\s]',re.U)
def toks(s): return tokre.findall(s.lower())
def build(d):
    rows=[];ctx=[]
    for di,r in enumerate(d.itertuples()):
        msgs=r.msgs
        sellvals=[]
        for mi,m in enumerate(msgs):
            if m['side']:
                for v,_,_ in spans(m['text']):
                    x,_=val(v)
                    if x==x: sellvals.append((x,mi))
        sv=[x for x,_ in sellvals]
        nb=sum(1 for m in msgs if not m['side'])
        bi=-1
        buyer_all=[]
        for mi,m in enumerate(msgs):
            if m['side']: continue
            bi+=1
            sp=spans(m['text'])
            for v,s,e in sp:
                x,_=val(v); buyer_all.append(x)
        bvals=[x for x in buyer_all if x==x]
        bi=-1
        lastprice_msg=-1
        for mi,m in enumerate(msgs):
            if m['side']: continue
            bi+=1
            t=m['text']
            sp=spans(t)
            prevsell=''
            for k in range(mi-1,-1,-1):
                if msgs[k]['side']: prevsell=msgs[k]['text'];break
            nextsell=''
            for k in range(mi+1,len(msgs)):
                if msgs[k]['side']: nextsell=msgs[k]['text'];break
            nextbuy=''
            for k in range(mi+1,len(msgs)):
                if not msgs[k]['side']: nextbuy=msgs[k]['text'];break
            ends={}
            for v,s,e in sp: ends.setdefault(s,[]).append(e)
            for v,s,e in sp:
                x,rest=val(v)
                L=toks(t[max(0,s-60):s])[-6:]; R=toks(t[e:e+60])[:5]
                f=[]
                for i,w in enumerate(reversed(L)): f.append(f'L{i+1}_{w}'); f.append(f'LB_{w}')
                for i,w in enumerate(R): f.append(f'R{i+1}_{w}'); f.append(f'RB_{w}')
                if L: f.append('L12_'+'_'.join(L[-2:]))
                if R: f.append('R12_'+'_'.join(R[:2]))
                for w in set(toks(t)): f.append('M_'+w)
                for w in set(toks(prevsell)[:25]): f.append('PS_'+w)
                for w in set(toks(nextsell)[:25]): f.append('NS_'+w)
                for w in set(toks(nextbuy)[:15]): f.append('NB_'+w)
                f.append('V_'+r.vertical)
                f.append('SUF_'+re.sub(r'[\d\s.,\u00a0]','',v.lower())[:6])
                f.append('LEFTCH_'+(t[s-1] if s>0 else '^'))
                f.append('RIGHTCH_'+(t[e] if e<len(t) else '$'))
                f.append('TXTSHAPE_'+re.sub(r'\d','9',v)[:12])
                has_longer=int(any(ee>e for ee in ends.get(s,[])))
                has_shorter=int(any(s2==s and ee<e for s2,ee in [(s2,ee) for s2,l in ends.items() for ee in l]))
                ratio_max=x/max(sv) if sv and x==x and max(sv)>0 else np.nan
                ratio_min=x/min(sv) if sv and x==x and min(sv)>0 else np.nan
                eqsell=int(x==x and x in sv)
                prevsv=[a for a,mj in sellvals if mj<mi]
                ratio_prev=x/prevsv[-1] if prevsv and x==x and prevsv[-1]>0 else np.nan
                nv=sum(1 for z in bvals if z==z)
                rank=sum(1 for z in bvals if z>x) if x==x else -1
                rows.append(dict(di=di,v=v,s=s,e=e,mi=mi,bi=bi,nb=nb,nm=len(msgs),rbi=nb-1-bi,
                    x=x,lx=np.log10(x+1) if x==x else np.nan,L=len(v),mlen=len(t),relpos=s/max(1,len(t)),
                    hasl=has_longer,hass=has_shorter,ratio_max=ratio_max,ratio_min=ratio_min,ratio_prev=ratio_prev,
                    eqsell=eqsell,nsell=len(sv),nbc=len(bvals),rank=rank,ismax=int(rank==0),
                    isword=int(not re.search(r'\d',v)),hasdig=int(bool(re.search(r'\d',v))),
                    suf=int(bool(rest)),prevsell_has=int(bool(prevsell)),
                    firstmsg=int(mi==0),vert=['Goods','Transport','Realty','Services'].index(r.vertical),
                    nsp_msg=len(set(s_ for _,s_,_ in sp)),qmark=int('?' in t),
                    **({'target':r.target} if hasattr(r,'target') else {})))
                ctx.append(' '.join(f))
    return pd.DataFrame(rows),ctx
if __name__=='__main__':
    out={}
    for n in ['train','val','test']:
        d=load('data/'+n+'.csv'); F,C=build(d); out[n]=(d[['chat_id','vertical']+(['target'] if 'target' in d else [])],F,C); print(n,len(F),flush=True)
    pickle.dump(out,open('work/feats.pkl','wb'))
