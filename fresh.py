"""Fresh independent test streams for the model and analytic controls.
Usage: python fresh.py alone reproduces the non-neural results (NumPy).
Pass --save to cache local arrays for the separate optional PyTorch replay.
"""
from direct import *

def scores(x):
    y=np.empty((len(x),J))
    moment=np.empty_like(y)
    d=np.empty_like(y)
    lower={q:np.empty_like(y) for q in (16,32,64)}
    for t in range(0,len(x),32):
        sl=slice(t,t+32)
        a=x[sl,None,:]*phase[:,:8]
        energy=(abs(x[sl])**2).sum(1)
        y[sl]=db((abs(waves(a,M))**2).max(2),energy)
        for q in lower:
            w=waves(a,q)
            power=abs(w)**2
            lower[q][sl]=db(power.max(2),energy)
            if q==32:
                g=power-energy[:,None,None]
                dw=waves(a*(2j*np.pi*np.arange(8)**2),q)
                d[sl]=8*(g**3*(dw*w.conj()).real).mean(2)
                moment[sl]=(g**4).mean(2)
    score=abs(d)/(np.median(abs(d),axis=1,keepdims=True)+1.e-12)
    cross=(d[:,:-1]<=0)&(d[:,1:]>=0)
    left=abs(d[:,:-1])<=abs(d[:,1:])
    bonus=np.zeros_like(d,bool)
    bonus[:,:-1]|=cross&left
    bonus[:,1:]|=cross&~left
    return y,score+.35*(~bonus),moment,lower

def metrics(seed,name,v,y):
    idx=order(v)[:,:8]
    z=col(y,idx).min(1)
    cost=z-y.min(1)
    return dict(seed=seed,method=name,hits=int((idx==y.argmin(1)[:,None]).any(1).sum()),
                regret=cost.mean(),tail=np.quantile(z.reshape(3,-1),.999,axis=1).mean(),
                worst=cost.max(),p999_regret=np.quantile(cost,.999))

def main():
    rows=[];certs=[]
    for seed in range(8192,8197):
        trial=1200000+seed
        x=draws(np.random.Generator(np.random.PCG64(trial)),5000)
        y,p,m,low=scores(x)
        if '--save' in sys.argv:
            np.savez('local_'+str(seed)+'.npz',x=x,y=y,p=p,m=m,ell=low[32])
        for name,v in [('derivative',p),('moment',m),*[(f'peak{q}',l) for q,l in low.items()]]:
            rows.append(metrics(trial,name,v,y))
        for q,ell in low.items():
            certs.append(dict(seed=trial,Q=q,**summary(test(ell,y,8),q)))
        print(trial,certs[-2],flush=True)
    write('fresh_analytic',rows)
    write('fresh_certificate',certs)
if __name__=='__main__':
    main()
