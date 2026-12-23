"""Nested sampling with deterministic upper bounds. Run in a scratch directory.
Each missing coset uses an inverse FFT after a phase shift. The reference
is exhaustive and is computed separately for verification, never for pruning.
"""
from math import pi, cos, log10
import numpy as np
from direct import J, M, TOL, phase, waves, db, draws, benchmark, write
from geometry import getdata

levels=(16,32,64,128,640)

def delta(q,span):
    return -20*log10(cos(pi*span/(2*q))) if q>span else np.inf

def scan(x,tones,effective_span=None):
    """Return the chosen index, the minimum dB, survivor counts, and output counts."""
    span=int(np.ptp(tones)) if effective_span is None else effective_span
    n=len(x)
    energy=(abs(x)**2).sum(1)
    l=np.full((n,J),np.inf)
    keep=np.ones((n,J),bool)
    cost=np.zeros(n,dtype=int)
    counts=[]
    last=0
    for q in levels:
        if last:
            assert q%last==0
        i,j=np.nonzero(keep)
        a=x[i]*phase[j[:,None],tones[None,:]]
        peak=np.zeros(len(i))
        # New points in this refinement. q/last - 1 shifted sets of size last.
        width=last or q
        for t in (range(1,q//last) if last else [0]):
            shifted=a*np.exp(2j*np.pi*t*tones/q)
            waveform=waves(shifted[:,None,:],width,tones)[:,0,:]
            peak=np.maximum(peak,(abs(waveform)**2).max(1))
        with np.errstate(divide='ignore'):
            extra=10*np.log10(peak/energy[i])
        l[i,j]=np.maximum(l[i,j],extra) if last else extra
        cost+=(q-last)*keep.sum(1)
        if q<M:
            if q>span:
                ub=l.min(1)+delta(q,span)
                keep=l<=ub[:,None]+TOL
                l[~keep]=np.inf
            counts.append(keep.sum(1))
            assert keep.any(1).all()
        last=q
    return l.argmin(1),l.min(1),np.stack(counts,axis=1),cost

def stats(x,tones,name,seed,span=None):
    arr=[]
    for pos in range(0,len(x),16):
        u=x[pos:pos+16]
        j,z,count,cost=scan(u,tones,span)
        y=db((abs(waves(u[:,None,:]*phase[:,tones],M,tones))**2).max(2),(abs(u)**2).sum(1))
        error=abs(z-y.min(1))
        assert np.max(error)<TOL
        assert np.max(abs(y[np.arange(len(u)),j]-z))<TOL
        assert (cost<=J*M).all()
        np.testing.assert_array_equal(cost,J*16+count @ np.diff(levels))
        arr.append(np.column_stack([count,cost,error]))
    r=np.vstack(arr)
    cost=r[:,4]
    return dict(allocation=name,seed=seed,n=len(x),span=int(np.ptp(tones)) if span is None else span,
                **{f'after{q}':r[:,j].mean() for j,q in enumerate(levels[:-1])},
                outputs=cost.mean(),p99=int(np.quantile(cost,.99,method='higher')),maximum=int(cost.max()),
                max_error=r[:,5].max())

if __name__=='__main__':
    rows=[]
    sources={'low8':np.arange(8),'comb9_direct':9*np.arange(8),
             'comb9_mapped':9*np.arange(8),'sparse8':np.array([0,1,4,11,22,34,49,63]),
             'low32':np.arange(32),'all64':np.arange(64)}
    X=getdata()
    for name,tones in sources.items():
        # For s=9 every sampled grid is permuted. The canonical degree 7
        # therefore bounds the 640-point maximum even on the physical indices.
        span=7 if name=='comb9_mapped' else None
        rows.append(stats(X[:,:len(tones)],tones,name,710204,span))
        print(rows[-1],flush=True)
        write('nested',rows)
    for seed in range(8192,8197):
        for mode in ('archive','fresh'):
            number=seed if mode=='archive' else seed+1200000
            X=benchmark(number) if mode=='archive' else draws(np.random.default_rng(number),5000)
            rows.append(stats(X,np.arange(8),mode,number))
            print(rows[-1],flush=True)
            write('nested',rows)
