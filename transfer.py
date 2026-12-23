"""Finite-grid transfer identity on all 8-tone progressions, then optional
--lists for a check of archived shortlists and a CSM codebook on the original benchmark."""
from direct import *
from geometry import getdata
from math import gcd
def canonical(a,s,M=640,J=128):
    g=gcd(s,M)
    m=M//g
    b=J//gcd(s*s,J)
    j=np.arange(J)
    r=(s*s*j)%J
    assert m%2==0 and M%J==0
    return m,b,r
def main():
    x=getdata()[:32,:8]
    energy=(abs(x)**2).sum(1)
    ca=x[:,None,:]*phase[:,:8]
    rows=[]
    for s in range(1,10):
        m,b,r=canonical(0,s)
        canon=abs(waves(ca,m))**2
        expected=db(canon.max(2),energy)[:,r]
        q=32 if m%32==0 else 16
        coarse=db(canon[:,:,::m//q].max(2),energy)[:,r]
        for a in range(64-7*s):
            tones=a+s*np.arange(8)
            # Direct physical synthesis with the full 640 samples.
            full=abs(waves(x[:,None,:]*phase[:,tones],M,tones))**2
            y=db(full.max(2),energy)
            err=abs(expected-y).max()
            start=-5*a*np.arange(J)[:,None]
            ix=(start+np.arange(q)*int(m//q))%M
            physical=db(np.take_along_axis(full,ix[None,:,:],axis=2).max(2),energy)
            err_q=abs(physical-coarse).max()
            assert err<1.e-9 and err_q<1.e-9
            assert np.max(abs(y.min(1)-y[:,:b].min(1)))<1.e-9
            rows.append(dict(a=a,s=s,M_eff=m,J_eff=b,Q=q,n=len(x),full_error=err,coarse_error=err_q))
    assert len(rows)==261
    write('transfer',rows)
    print(len(rows),'progressions, max errors',max(t['full_error'] for t in rows),max(t['coarse_error'] for t in rows))
    if '--lists' in sys.argv:
        data=Path(__file__).resolve().parent
        out=[]
        for seed in range(8192,8197):
            y=np.load('archive_'+str(seed)+'.npz',allow_pickle=False)['y']
            cache=np.load(data/'reference'/f'seed_{seed}.npz',allow_pickle=False)
            orig=order(order(order(cache['neural_scores']))+cache['physics_rank'])[:,:8]
            _,_,r=canonical(0,9)
            r_inv=np.argsort(r)
            csm=np.tile(np.arange(0,16,2),(len(y),1))
            for name,u,indices in [('orig',y,orig),('comb_unmapped',y[:,r],orig),
                                   ('comb_mapped',y[:,r],r_inv[orig]),('CSM8',y,csm)]:
                z=col(u,indices).min(1)
                if name=='comb_mapped':
                    np.testing.assert_array_equal(z,col(y,orig).min(1))
                out.append(dict(seed=seed,method=name,hits=int((indices==u.argmin(1)[:,None]).any(1).sum()),
                        regret=(z-u.min(1)).mean(),tail=np.quantile(z.reshape(3,-1),.999,axis=1).mean()))
        write('transfer_lists',out)
if __name__=='__main__':
    main()
