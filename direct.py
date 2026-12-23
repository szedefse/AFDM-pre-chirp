"""Standalone direct screening, adaptive verification and derivative baselines.
Use Python 3.11+, NumPy 2.3.5. This version has no external data dependency.
"""
import sys, csv
from pathlib import Path
import numpy as np

J,M,TOL=128,640,1.e-9
phase=np.exp(2j*np.pi*np.outer(np.arange(J)/256,np.arange(64)**2))
def write(name,rows):
    with open(name+'.csv','w',newline='') as out:
        w=csv.DictWriter(out,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

def draws(rng,n):
    size=(n,8)
    g=(rng.normal(size=size)+1j*rng.normal(size=size))/np.sqrt(2)
    def qam(a):
        z=2*rng.integers(a,size=size)-a+1+1j*(2*rng.integers(8,size=size)-7)
        return z/np.sqrt(np.mean(abs(z)**2))
    return np.vstack([g,qam(8),qam(16)])

def benchmark(seed):
    rng=np.random.Generator(np.random.PCG64(seed))
    draws(rng,10000)
    draws(rng,2000)
    return draws(rng,5000)

def waves(a,q,tones=None):
    if tones is not None:
        folded=np.zeros((*a.shape[:2],q),complex)
        for i,m in enumerate(tones):
            folded[:,:,m%q]+=a[:,:,i]
        a=folded
    else:
        assert a.shape[-1]<=q
    return np.fft.ifft(a,n=q,axis=-1,norm='forward')

def db(peak,energy):
    return 10*np.log10(peak/energy[:,None])

def order(score):
    return np.argsort(score,axis=1,kind='stable')

def col(x,idx):
    return np.take_along_axis(x,idx,axis=1)

def test(ell,y,k):
    assert np.all(ell<=y+TOL)
    idx=order(ell)
    best=y.min(1)
    verified=col(y,idx)
    lower=col(ell,idx)
    z=verified[:,:k].min(1)
    b=lower[:,k]
    cert=z+TOL<b
    hit=(idx[:,:k]==y.argmin(1)[:,None]).any(1)
    regret=z-best
    bound=np.maximum(0.,z-b)
    threshold=np.column_stack([lower[:,1:],np.full(len(y),np.inf)])
    stop=np.argmax(np.minimum.accumulate(verified,axis=1)+TOL<threshold,axis=1)+1
    assert np.array_equal(stop,(ell<=best[:,None]+TOL).sum(1))
    assert np.array_equal(cert,stop<=k)
    assert (regret[cert]<=TOL).all() and (regret<=bound+TOL).all()
    return np.column_stack([hit,cert,regret,bound,stop,z])

def summary(values,q):
    h,c,r,b,t,z=values.T
    return dict(n=len(h),hits=int(h.sum()),cert=int(c.sum()),optimal=int((r<=TOL).sum()),
                regret=r.mean(),maximum=r.max(),bound=b.mean(),mean_T=t.mean(),
                p99_T=int(np.quantile(t,.99,method='higher')),max_T=int(t.max()),
                mean_K8_checks=np.minimum(t,8).mean(),mean_outputs_exact=J*q+M*t.mean())

def valley(d,stride):
    # Grid adaptation of Algorithm 1, Cao and Shao, arXiv:2512.14424v1.
    # Test the left index of each fine pair, including coarse bracket endpoints.
    coarse=d[:,::stride]
    good=(coarse<=0)&(np.roll(coarse,-1,axis=1)>=0)
    bins=np.repeat(good,stride,axis=1)
    bins[:,::stride]|=np.roll(good,1,axis=1)
    chosen=bins&(d<=0)&(np.roll(d,-1,axis=1)>=0)
    if not chosen.any(1).all():
        raise ValueError("Empty screening list")
    return chosen

def main():
    rows=[]; baselines=[]; exceptions=[]
    for seed in range(8192,8197):
        x=benchmark(seed)
        y=np.empty((len(x),J))
        d=np.empty_like(y)
        mom=np.empty_like(y)
        lower={q:np.empty_like(y) for q in [16,32,64]}
        for offset in range(0,len(x),32):
            batch=slice(offset,offset+32)
            a=x[batch,None,:]*phase[:,:8]
            energy=(abs(x[batch])**2).sum(1)
            y[batch]=db((abs(waves(a,M))**2).max(2),energy)
            for q in lower:
                w=waves(a,q)
                power=abs(w)**2
                lower[q][batch]=db(power.max(2),energy)
                if q==32:
                    g=power-energy[:,None,None]
                    dw=waves(a*(2j*np.pi*np.arange(8)**2),q)
                    d[batch]=8*(g**3*(dw*w.conj()).real).mean(2)
                    mom[batch]=(g**4).mean(2)
        for q,ell in lower.items():
            out=test(ell,y,8)
            rows.append(dict(seed=seed,Q=q,**summary(out,q)))
            if q==32:
                idx=order(ell)
                for t in np.flatnonzero(out[:,1]==0):
                    exceptions.append(dict(seed=seed,row=t,mod=['Gaussian','64QAM','128QAM'][t//5000],
                        best=int(y[t].argmin()),rank1=int(np.where(idx[t]==y[t].argmin())[0][0])+1,
                        regret=out[t,2],bound=out[t,3],checks=int(out[t,4])))
        selected=np.zeros_like(d,dtype=bool)
        np.put_along_axis(selected,order(mom)[:,:8],True,axis=1)
        masks={'moment':selected}
        for s in [4,2,1]:
            masks['valley'+str(s)]=valley(d,s)
        score=abs(d)/(np.median(abs(d),axis=1,keepdims=True)+1.e-12)
        cross=(d<=0)&(np.roll(d,-1,axis=1)>=0)
        left=abs(d)<=np.roll(abs(d),-1,axis=1)
        bonus=(cross&left)|np.roll(cross&~left,1,axis=1)
        for tag in ['cyclic','interior']:
            if tag=='interior':
                cross[:,-1]=False
                bonus=(cross&left)|np.roll(cross&~left,1,axis=1)
            pick=order(score+.35*(~bonus))[:,:8]
            masks[tag]=np.zeros_like(d,dtype=bool)
            np.put_along_axis(masks[tag],pick,True,axis=1)
        masks['fixed0']=np.tile(np.arange(J)==0,(len(d),1))
        for method,mask in masks.items():
            z=np.where(mask,y,np.inf).min(1)
            count=mask.sum(1)
            baselines.append(dict(seed=seed,method=method,n=len(x),sumK=int(count.sum()),
                    Kmin=int(count.min()),Kmax=int(count.max()),over8=int((count>8).sum()),
                    hits=int(mask[np.arange(len(x)),y.argmin(1)].sum()),regret=(z-y.min(1)).mean(),
                    tail=np.quantile(z.reshape(3,-1),.999,axis=1).mean()))
        print(seed,rows[-2],flush=True)
    write('direct',rows)
    write('valleys',baselines)
    write('exceptions',exceptions)
if __name__=='__main__':
    main()
