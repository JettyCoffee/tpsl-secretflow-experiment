"""TPSL-Laplace, two-party split MLP. Only hidden activations and protected cut gradients cross the split. No attack implementation."""
import argparse, json, platform, sys, time
from pathlib import Path
import numpy as np
from sklearn.metrics import roc_auc_score, average_precision_score, accuracy_score
import sklearn, pandas
from data import load,SOURCES

BATCH, EPOCHS, LR, WIDTH = 256,8,.08,16
SEEDS=[17,37,73]

def bottom_init(d,seed):
    return np.random.default_rng(seed).normal(0,1/np.sqrt(d),(d,WIDTH)),np.zeros(WIDTH)
def top_init(seed): return np.random.default_rng(seed+1).normal(0,1/np.sqrt(WIDTH),WIDTH),0.
def forward(x,ix,wb): return np.tanh(x[ix]@wb[0]+wb[1])
def grad_coeff(p,y,u): return (p-y) + u*(2*y-1) # (g_other - g_y) factors into 2y-1 for BCE

def top_step(h,ys,ix,vb,eps):
    v,b=vb; y=ys[ix]; p=1/(1+np.exp(-np.clip(h@v+b,-60,60))); n=len(y)
    if eps is None: a=c=p-y
    else:
        # Independent scalars per example AND per path. Private local randomness, never logged.
        rng=np.random.default_rng(); a=grad_coeff(p,y,rng.laplace(0,1/eps,n)); c=grad_coeff(p,y,rng.laplace(0,1/eps,n))
    return (v-LR*(h.T@c)/n,b-LR*c.mean()), a[:,None]*v[None,:]  # use old head for both derivatives

def bottom_step(x,ix,h,cut,wb):
    dz=cut*(1-h*h); w,b=wb; return w-LR*(x[ix].T@dz)/len(ix), b-LR*dz.mean(0)

def evaluate(h,y,vb):
    z=h@vb[0]+vb[1]; assert np.isfinite(z).all(); return dict(auc=float(roc_auc_score(y,z)),ap=float(average_precision_score(y,z)),accuracy=float(accuracy_score(y,z>=0)))

def identity(x): return x
class Local:
    def __call__(self,f,**kw):return f

def fit(X,y,T,t,seed,eps,sf):
    A,B=(sf.PYU('feature'),sf.PYU('label')) if sf else (Local(),Local()); move=lambda x,d: x.to(d) if sf else x
    xa=A(identity)(X); ya=B(identity)(y); xt=A(identity)(T); yt=B(identity)(t)
    left=A(bottom_init)(X.shape[1],seed); right=B(top_init)(seed); order=np.random.default_rng(seed+2)
    for ep in range(EPOCHS):
        ids=order.permutation(len(y))
        for i in range(0,len(y),BATCH):
            ix=ids[i:i+BATCH]; h=A(forward)(xa,ix,left)
            right, cut=B(top_step,num_returns=2)(move(h,B),ya,ix,right,eps)
            left=A(bottom_step)(xa,ix,h,move(cut,A),left)
    h=A(forward)(xt,np.arange(len(t)),left); m=B(evaluate)(move(h,B),yt,right); return sf.reveal(m) if sf else m

def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--backend',choices=['secretflow','numpy'],default='secretflow');ap.add_argument('--cache',type=Path,default=Path('.cache'));ap.add_argument('--out',required=True,type=Path); args=ap.parse_args();args.out.mkdir(parents=True,exist_ok=True)
    if (args.out/'runs.jsonl').exists(): raise SystemExit('Use a new output directory to avoid mixing independent runs.')
    sf=None
    if args.backend=='secretflow':
        import secretflow as sf
        sf.init(parties=['feature','label'],debug_mode=True)
    env=dict(backend=args.backend,secretflow=getattr(sf,'__version__',None),mode='single-process PYU DEBUG' if sf else 'NumPy reference only',python=sys.version.split()[0],numpy=np.__version__,sklearn=sklearn.__version__,pandas=pandas.__version__,platform=platform.platform(),epochs=EPOCHS,batch=BATCH,learning_rate=LR,hidden_width=WIDTH,seeds=SEEDS,noise='two fresh independent draws per record, label-side only; noise seed not published')
    put=lambda f,d:(args.out/f).write_text(json.dumps(d,ensure_ascii=False,indent=2));put('environment.json',env);print(env,flush=True); meta={}; rows=[]
    try:
        for name in SOURCES:
            X,y,T,t,meta[name]=load(name,args.cache);put('datasets.json',meta)
            for eps in [None,.1,1.,10.]:
                for s in SEEDS:
                    ts=time.monotonic();m=fit(X,y,T,t,s,eps,sf);row=dict(dataset=name,seed=s,epsilon_per_call=eps,transcript_upper_bound=None if eps is None else 2*EPOCHS*eps,**m,seconds=round(time.monotonic()-ts,3),backend=args.backend);rows.append(row)
                    with (args.out/'runs.jsonl').open('a') as f: f.write(json.dumps(row)+'\n')
                    print(row,flush=True)
        summary=[]
        for name in SOURCES:
            for eps in [None,.1,1.,10.]:
                vs=[x for x in rows if x['dataset']==name and x['epsilon_per_call']==eps]; assert len(vs)==len(SEEDS)
                summary.append(dict(dataset=name,epsilon_per_call=eps,**{m+'_'+fn:float(np.mean([r[m] for r in vs]) if fn=='mean' else np.std([r[m] for r in vs],ddof=1)) for m in ('auc','ap','accuracy') for fn in ('mean','sd')}))
        put('summary.json',summary)
    finally:
        if sf: sf.shutdown()
if __name__=='__main__': main()
