"""Allocation and equal-transform-output comparisons, independent 64-QAM.
No input data. Use Python and NumPy as for direct.py.
"""
from direct import *

def getdata():
    rng=np.random.Generator(np.random.PCG64(710204))
    size=(4096,64)
    X=(2*rng.integers(8,size=size)-7)+1j*(2*rng.integers(8,size=size)-7)
    return X/np.sqrt(42.)

def bench():
    X=getdata()
    out=[]; audits=[]
    supports={'low8':np.arange(8),'comb9':9*np.arange(8),
              'sparse8':np.array([0,1,4,11,22,34,49,63]),'low32':np.arange(32),
              'all64':np.arange(64)}
    eq=[(10,18),(20,16),(40,12),(80,4)]
    per=[(16,8),(32,8),(64,8),(128,8)]
    for name,tones in supports.items():
        x=X[:,:len(tones)]
        scores={q:np.empty((len(x),128)) for q in [M]+[q for q,k in eq+per]}
        for pos in range(0,len(x),32):
            sl=slice(pos,pos+32)
            a=x[sl,None,:]*phase[:,tones]
            energy=(abs(x[sl])**2).sum(1)
            wave=waves(a,M,tones)
            power=abs(wave)**2
            scores[M][sl]=db(power.max(2),energy)
            for q,k in eq+per:
                # Raw peaks are compared because folding can yield zero at a coarse grid.
                p=abs(waves(a,q,tones))**2
                np.testing.assert_allclose(p,power[:,:,::M//q],rtol=1.e-10,atol=2.e-9)
                with np.errstate(divide='ignore'):
                    scores[q][sl]=db(p.max(2),energy)
        if name=='low8':
            ref=scores
        if name=='comb9':
            for q,arr in scores.items():
                maxerr=np.max(abs(arr-ref[q][:,(81*np.arange(128))%128]))
                assert maxerr<1.e-8
                audits.append(dict(Q=q,max_db=maxerr))
        for q,k in eq+per:
            z=test(scores[q],scores[M],k)
            out.append(dict(allocation=name,Q=q,K=k,outputs=J*q+M*k,**summary(z,q)))
            if (q,k) in eq: assert J*q+M*k==12800
        write('geometry',out)
        print(name,[(v['Q'],v['cert'],v['optimal']) for v in out[-8:]],flush=True)
    write('permutation',audits)
if __name__=='__main__':
    bench()
