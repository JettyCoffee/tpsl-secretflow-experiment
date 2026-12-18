"""Public classroom data; verify exact archive before parsing. No identifiers retained."""
import io, hashlib, zipfile, urllib.request
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder

SOURCES = {
 'bank': ('https://raw.githubusercontent.com/sharmaroshan/Churn-Modelling-Dataset/master/Churn_Modelling.csv','3996cd1fa372e0db0cd9c0ebac35bbd4e8e3c65fb942bb010c826e7b1eeef0a0'),
 'credit': ('https://archive.ics.uci.edu/static/public/144/statlog+german+credit+data.zip','e12d9d5def6845c0622634a1cd2ab87fa470668c4298f1ec52a4e403376a435b'),
 'bank_marketing': ('https://archive.ics.uci.edu/static/public/222/bank+marketing.zip','e0bf5f5de5b846e2f18e9d90606637267d46dfa260e0f17bb12e605db5efbeb4')}

def load(name, cache):
    url, digest = SOURCES[name]; cache=Path(cache); cache.mkdir(parents=True,exist_ok=True); f=cache/(name+'.raw')
    raw=f.read_bytes() if f.exists() else urllib.request.urlopen(url,timeout=90).read()
    if hashlib.sha256(raw).hexdigest()!=digest: raise ValueError(f'{name}: source changed, verify before using')
    if not f.exists(): f.write_bytes(raw)
    if name=='bank':
        df=pd.read_csv(io.BytesIO(raw)); y=df.pop('Exited').astype(int); df=df.drop(columns=['CustomerId','RowNumber','Surname'])
    elif name=='credit':
        df=pd.read_csv(io.BytesIO(zipfile.ZipFile(io.BytesIO(raw)).read('german.data')),sep=r'\s+',header=None); df.columns=[f'A{i+1}' for i in range(21)]; y=(df.pop('A21')==2).astype(int)
    else:
        inner=zipfile.ZipFile(io.BytesIO(raw)).read('bank.zip'); df=pd.read_csv(io.BytesIO(zipfile.ZipFile(io.BytesIO(inner)).read('bank-full.csv')),sep=';'); y=(df.pop('y')=='yes').astype(int); df=df.drop(columns=['duration']) # unknown before the call ends
    # Public, label-independent split. Keep identical across model seeds and budgets.
    ix=np.random.default_rng(1729).permutation(len(df)); k=int(.8*len(ix)); tr,te=ix[:k],ix[k:]; assert not np.intersect1d(tr,te).size
    num=df.select_dtypes(include='number').columns.tolist(); cat=[c for c in df if c not in num]
    pipe=ColumnTransformer([('scale',StandardScaler(),num),('onehot',OneHotEncoder(handle_unknown='ignore',sparse_output=False),cat)])
    X=pipe.fit_transform(df.iloc[tr]); Xte=pipe.transform(df.iloc[te]); yt=y.iloc[tr].to_numpy(); yv=y.iloc[te].to_numpy(); assert set(np.unique(yt))=={0,1} and np.isfinite(X).all()
    meta=dict(n=len(df),n_train=len(tr),n_test=len(te),positive_train=int(yt.sum()),positive_test=int(yv.sum()),original_inputs=len(df.columns),encoded_inputs=X.shape[1],features=list(df.columns),sha256=digest,url=url,split_seed=1729)
    return X,yt,Xte,yv,meta
