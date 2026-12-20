"""Public archives only. Keep prices and both official OI series separate."""
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import io,zipfile,csv,sys,time,threading,requests
import numpy as np,pandas as pd
DAY=86400000
STEP=900000
out=Path('data')
thread=threading.local()
def grab(job):
    sym,kind,date=job
    path={'oi':f'daily/metrics/{sym}/{sym}-metrics-{date}',
          'fund':f'monthly/fundingRate/{sym}/{sym}-fundingRate-{date}'}.get(kind,
          f'monthly/{kind}/{sym}/15m/{sym}-15m-{date}')
    if len(date)==10:path=path.replace('monthly/','daily/')
    if not hasattr(thread,'s'):thread.s=requests.Session()
    for trial in range(3):
        try:
            req=thread.s.get('https://data.binance.vision/data/futures/um/'+path+'.zip',timeout=25)
            if req.status_code==404:return job,None,'404'
            req.raise_for_status()
            z=zipfile.ZipFile(io.BytesIO(req.content))
            raw=z.read(z.namelist()[0])
            if kind=='oi':
                rows=csv.DictReader(io.StringIO(raw.decode('utf-8-sig')))
                records=[(x['create_time'],x['sum_open_interest'],x['sum_open_interest_value']) for x in rows]
                return job,records,'ok'
            x=pd.read_csv(io.BytesIO(raw),header=None,dtype=str,usecols=([0,1,2] if kind=='fund' else [0,1] if kind=='markPriceKlines' else [0,1,2,3,4,5,7]))
            if not x.iloc[0,0].isdigit():x=x.iloc[1:]
            x.columns={'fund':['ts','hours','rate'],'markPriceKlines':['ts','mark'],'klines':['ts','o','h','l','c','v','quote']}[kind]
            return job,x.apply(pd.to_numeric,errors='raise').set_index('ts').sort_index(),'ok'
        except Exception as e:
            err=type(e).__name__
            time.sleep(2**trial)
    return job,None,err

import xml.etree.ElementTree as ET
out.mkdir(exist_ok=True)

def universe():
    marker=''
    names=set()
    while True:
        r=requests.get('https://s3-ap-northeast-1.amazonaws.com/data.binance.vision/',params={'prefix':'data/futures/um/daily/klines/','delimiter':'/','marker':marker},timeout=60)
        r.raise_for_status()
        root=ET.fromstring(r.content)
        names.update(e.text.split('/')[-2] for e in root.findall('.//{*}CommonPrefixes/{*}Prefix'))
        if root.findtext('{*}IsTruncated')!='true':break
        marker=root.findtext('{*}NextMarker')
        assert marker
    return sorted(s for s in names if s.endswith('USDT') and s.isalnum())


shard=int(sys.argv[1])
symbols=universe()[shard::12]
periods=list(pd.date_range('2024-12-01','2026-11-01',freq='MS').strftime('%Y-%m'))+[f'2026-12-{i:02}' for i in range(1,20)]
rows=[];logs=[]
with ThreadPoolExecutor(8) as pool:
 for s in symbols:
    def read(kind,dates):
        parts=[]
        for job,a,status in pool.map(grab,[(s,kind,d) for d in dates]):
            logs.append((*job,status))
            if a is not None:
                if kind=='oi':parts.extend(a)
                else:parts.append(a)
        if kind=='oi':return parts
        return pd.concat(parts).sort_index() if parts else pd.DataFrame()
    k=read('klines',periods)
    if len(k)<120:continue
    k=k[~k.index.duplicated()].reindex(np.arange(k.index.min(),k.index.max()+STEP,STEP))
    c=k.c.where(k.c>0)
    def ema(x,n):return x.ewm(span=n,min_periods=n,adjust=False).mean()
    mac=ema(c,12)-ema(c,26)
    hist=mac-ema(mac,9)
    idx=pd.Series(np.arange(len(c)),index=c.index)
    cross=idx.where((hist>0)&(hist.shift()<=0)).ffill()
    zero=idx.where((mac>0)&(mac.shift()<=0)).ffill()
    r=c.pct_change(fill_method=None)
    fast=r.rolling(16).std()
    slow=r.shift(16).rolling(96).std()
    accel=fast>slow
    expand=idx.where(accel&~accel.shift(fill_value=False)&slow.shift().notna()).ffill()
    turnover=k.quote.rolling(96).sum()
    rv=k.v/k.v.shift().rolling(20).mean().replace(0,np.nan)
    sigma=r.shift().rolling(96).std()
    blocks=[]
    for n in [20,50,96,672]:
        hits=np.flatnonzero((c>k.h.shift().rolling(n).max())&(idx>=114)&(k.index+STEP>=1735689600000))
        chosen=[];free=0
        for i in hits:
            if i>=free:chosen.append(i);free=i+96
        if not chosen:continue
        t=np.array(chosen)
        z=pd.DataFrame(dict(symbol=s,n=n,ts=k.index[t]+STEP,raw=len(hits),usd=turnover.values[t],rv=rv.values[t],sigma=sigma.values[t],positive=(mac.values[t]>0)&(hist.values[t]>0),accel=accel.values[t-1],lag=t-cross.values[t],zero=t-zero.values[t],prior=c.values[t]/c.values[t-4]-1))
        z['above']=[mac.iloc[int(j)]>0 if np.isfinite(j) else None for j in cross.values[t]]
        z['anchor']=[k.index[int(e)]+STEP if np.isfinite(j) and 1<=i-j<=8 and np.isfinite(e:=expand.iloc[int(j)-1]) and i-e<=16 else np.nan for i,j in zip(t,cross.values[t])]
        for h in [1,7,30,90]:
            m=96*h
            if m>=len(c):continue
            hi=k.h[::-1].rolling(m).max()[::-1].shift(-1)/k.o.shift(-1)-1
            lo=k.l[::-1].rolling(m).min()[::-1].shift(-1)/k.o.shift(-1)-1
            valid=(k.o.shift(-1)>0)&(hi.notna())&lo.notna()&(c.shift(-m).notna())
            z['hi'+str(h)]=hi.where(valid).values[t]
            if h==1:
                z['lo']=lo.where(valid).values[t]
                z['open']=k.o.shift(-1).where(valid).values[t]
                z['close']=c.shift(-m).where(valid).values[t]
                z['hours20']=[(np.argmax(k.h.values[i+1:i+97]>=k.o.values[i+1]*1.2)+1)/4 if hi.iloc[i]>=.2 else np.nan for i in t]
        blocks.append(z)
    if not blocks:continue
    z=pd.concat(blocks,ignore_index=True)
    a=z.anchor.dropna().astype('int64').values
    days=sorted(set(pd.to_datetime(np.r_[a-STEP,a-5*STEP],unit='ms',utc=True).strftime('%Y-%m-%d')))
    oi=read('oi',days)
    z['dq']=np.nan
    if oi:
        u=pd.DataFrame(oi,columns=['time','qty','val'])
        u['stamp']=pd.to_datetime(u.time,utc=True,format='mixed').astype('int64')//1000000
        u=u.sort_values('stamp')
        u['slot']=u.stamp//STEP*STEP
        q=u.drop_duplicates('slot',keep='last').set_index('slot').qty.astype(float)
        z['dq']=q.reindex(z.anchor-STEP).values/q.reindex(z.anchor-5*STEP).replace(0,np.nan).values-1
    months=sorted(set(pd.to_datetime(np.r_[z.ts,z.ts+2*DAY],unit='ms',utc=True).strftime('%Y-%m')))
    f=read('fund',[v for v in months if v<'2026-12'])
    mark=read('markPriceKlines',[v for v in months if v<'2026-12'])
    z['debit']=np.nan
    if len(f) and len(mark):
        st=f.index.values//60000*60000
        pay=f.rate.values*mark.mark.reindex(st).values
        for t in z.ts.unique():
            l,j=st.searchsorted([t,t+DAY],side='right')
            last=j if j and st[j-1]==t+DAY else j+1
            if l and j>l and last<=len(st) and (np.diff(np.r_[t,st[l:last]])<=f.hours.values[l:last]*3600000).all():
                z.loc[z.ts==t,'debit']=pay[l:j].sum()
    rows.append(z)
pd.concat(rows,ignore_index=True).to_parquet(out/f'sample{shard}.parquet')
pd.DataFrame(logs,columns=['symbol','kind','date','status']).to_csv(out/f'log{shard}.csv',index=False)
