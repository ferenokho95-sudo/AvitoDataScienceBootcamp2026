import re,json,pandas as pd
NUMRE=re.compile(r'\d+(?:[.,]\d{3})+(?:[.,]\d+)?|\d+(?:[ \u00a0]\d{3})+(?:[.,]\d+)?|\d+(?:[.,]\d+)?')
SUFV=re.compile(r'^(?:тысяч\w*|тыщ\w*|тыс\w*\.?|т\.?|т\.?р\.?|тр\.?|тис\w*\.?|к|k|кк|м|м\.|мл\.?|мл\w*\.?|мил\w*\.?|млн\.?|миллион\w*|лям\w*|ляма|руб\w*\.?|р\.?|рэ|р\.|₽|rub|usd|eur|\$|€|рублей|тысячи|тысяча|евро|долл\w*\.?|баксов|нал\w*|в|мес\w*\.?|месяц|сутки|сут\.?|день|час|за|чел\w*|штуку|шт\.?|кв\.?|м2|м²|т|сотен|сотня|сто)$',re.I)
SUFEND=re.compile(r'^(?:тысяч\w*|тыщ\w*|тыс\w*\.?|т\.?|т\.?р\.?|тр\.?|тис\w*\.?|к|k|кк|м|мл\.?|мл\w*\.?|мил\w*\.?|млн\.?|миллион\w*|лям\w*|руб\w*\.?|р\.?|рэ|₽|rub|usd|eur|\$|€|рублей|тысячи|тысяча|евро|долл\w*\.?|баксов|мес\w*\.?|месяц|сутки|день|час|чел\w*|штуку|шт\.?|сотен|сотня|сто)$',re.I)
WN=set('ноль один одна одну два две три четыре пять шесть семь восемь девять десять одиннадцать двенадцать тринадцать четырнадцать пятнадцать шестнадцать семнадцать восемнадцать девятнадцать двадцать тридцать сорок пятьдесят шестьдесят семьдесят восемьдесят девяносто сто двести триста четыреста пятьсот шестьсот семьсот восемьсот девятьсот тысяча тысячу тысячи тысяч сотня сотен сотни миллион миллиона миллионов лям ляма лямов полтора полторы пол штука штуку штуки косарь косаря косарей рублей рубля рубль руб рублей р'.split())
tokre=re.compile(r'\S+')
def clean_end(s):
    return s.rstrip(' ,;:!?)(')
def spans(t):
    out=set()
    for m in NUMRE.finditer(t):
        s,e=m.span()
        out.add((t[s:e],s,e))
        # glued suffix like 15т, 500тр
        g=re.match(r'[A-Za-zА-Яа-я₽$€\.]{1,12}',t[e:])
        if g and re.match(r'^(?:к|т|тр|тыс\w*|тыщ\w*|тис\w*|млн|мл|м|мил\w*|k)[₽$€]',g.group(0),re.I):
            for k in range(1,len(g.group(0))+1): out.add((t[s:e+k],s,e+k))
        pos=e
        if g and SUFV.match(g.group(0).strip('.,') ) or (g and SUFV.match(g.group(0))):
            ge=e+len(g.group(0))
            for k in range(len(g.group(0)),0,-1):
                x=t[s:e+k]
                if SUFEND.match(g.group(0)[:k].strip()) or SUFEND.match(g.group(0)[:k]): out.add((clean_end(x) if not x.endswith('.') else x,s,e+k))
            pos=ge
        # following tokens separated by space
        cur=pos
        for _ in range(3):
            mm=re.match(r'\s{1,2}(\S+)',t[cur:])
            if not mm: break
            tok=mm.group(1)
            if not SUFV.match(tok.strip(',;:!?)(')) and not SUFV.match(tok.strip(',;:!?)(.')): break
            nxt=cur+mm.end()
            tk=tok.strip(',;:!?)(')
            if not SUFV.match(tk) and SUFV.match(tk.rstrip('.')): tk=tk.rstrip('.')
            if SUFEND.match(tk):
                end=cur+mm.start(1)+len(tk) if tok!=tk else nxt
                out.add((t[s:end],s,end))
                tk2=tk.rstrip('.')
                if tk2!=tk: out.add((t[s:end-1],s,end-1))
            cur=nxt
    # word numbers
    toks=[(m.group(0),m.start(),m.end()) for m in tokre.finditer(t)]
    i=0
    while i<len(toks):
        w=toks[i][0].lower().strip('.,;:!?()"')
        if w in WN and w not in('р','рублей','руб','рубля','рубль','в'):
            j=i
            while j+1<len(toks) and toks[j+1][0].lower().strip('.,;:!?()"') in WN: j+=1
            for k in range(i,j+1):
                for l in range(k,j+1):
                    s=toks[k][1];e=toks[l][2]
                    x=t[s:e]; x2=x.rstrip('.,;:!?()"')
                    out.add((x2,s,s+len(x2)))
            i=j+1
        else: i+=1
    return [(v,s,e) for v,s,e in out if v and re.search(r'\d|[а-яА-Я]',v)]
def load(f):
    d=pd.read_csv(f,dtype=str,keep_default_na=False)
    d['msgs']=d.payload.map(json.loads)
    return d
if __name__=='__main__':
    tr=load('data/train.csv')
    hit=hitb=tot=0;miss=[]
    for _,r in tr[tr.target!='NONE'].iterrows():
        tot+=1
        cb={v for m in r.msgs if not m['side'] for v,_,_ in spans(m['text'])}
        ca={v for m in r.msgs for v,_,_ in spans(m['text'])}
        if r.target in cb: hit+=1
        if r.target in ca: hitb+=1
        if r.target not in ca: miss.append((r.vertical,r.target,[m['text'][:100] for m in r.msgs if not m['side']][:4]))
    print(hit,hitb,tot,hit/tot,hitb/tot)
    import random;random.seed(0)
    for x in random.sample(miss,40):print(x)
