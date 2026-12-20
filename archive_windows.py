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
dates=list(pd.date_range('2021-12-01','2026-11-01',freq='MS').strftime('%Y-%m'))+[f'2026-12-{d:02}' for d in range(1,21)]
frames=[];extra=[];logs=[];fund=[]
with ThreadPoolExecutor(10) as pool:
 for sym in symbols:
    pieces=[]
    jobs=[(sym,'klines',d) for d in dates]+[(sym,'oi',d) for d in dates[-3:]]+[(sym,'fund',d) for d in dates if len(d)==7 and d>='2026-06']
    for job,x,status in pool.map(grab,jobs):
        logs.append((*job,status))
        if x is None:continue
        if job[1]=='oi':extra.extend([(sym,*y) for y in x])
        elif job[1]=='fund':fund.append(x.reset_index().assign(symbol=sym))
        else:pieces.append(x)
    if not pieces or not any(len(p) for p in pieces):continue
    k=pd.concat(pieces).sort_index()
    k=k[~k.index.duplicated()].reindex(np.arange(k.index.min(),k.index.max()+STEP,STEP))
    if not len(k):continue
    m=(k.quote.rolling(96).sum()>1e7)&(k.v>2*k.v.shift().rolling(20).mean())
    t=k.index[m]
    f=pd.DataFrame(dict(symbol=sym,start=t+STEP,price=k.c.loc[t].values,price1=k.c.shift(4).loc[t].values))
    n=8640
    ok=k.v[::-1].rolling(n).min()[::-1].shift(-1)>0
    f['mult']=(k.h[::-1].rolling(n).max()[::-1].shift(-1)/k.o.shift(-1)).where(ok).loc[t].values
    f['daypeak']=k.h.shift().rolling(96).max().loc[t].values
    frames.append(f)
    k[k.index>=1797638400000-14*DAY].reset_index().to_parquet(out/(sym+'.parquet'))
pd.concat(frames,ignore_index=True).to_parquet(out/f'prices{shard}.parquet')
pd.DataFrame(extra,columns=['symbol','stamp','qty','value']).to_parquet(out/f'oi{shard}.parquet')
pd.concat(fund,ignore_index=True).to_parquet(out/f'fund{shard}.parquet')
pd.DataFrame(logs,columns=['symbol','kind','day','status']).to_csv(out/f'coverage{shard}.csv',index=False)
