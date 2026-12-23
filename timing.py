"""Compare end-to-end CPU implementations on the same 768 freshly drawn blocks.
One thread, no labels as inference inputs. Add --models to time neural and fused methods.
"""
import os
for key in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS']:
    os.environ[key]='1'
from direct import *
from time import perf_counter
from fresh import scores

def maximum(x,who,m=640):
    v=x[:,None,:]*phase[who,:8]
    peak=(abs(waves(v,m))**2).max(2)
    return db(peak,(abs(x)**2).sum(1))

def compute(x,name,model=None):
    if name=='full':
        return maximum(x,np.arange(J)).min(1)
    if name in ('neural','fusion'):
        # Blocks are interleaved by class before batching. Reconstruct class bits
        # outside the network from the known transmitter modulation schedule.
        k=np.arange(len(x))%3
        sort=np.argsort(k,kind='stable')
        feat=features(x[sort])[np.argsort(sort)]
        neural=evaluate(model,feat)[0]
        if name=='neural':
            return maximum(x,order(neural)[:,:8]).min(1)
    if name in ['derivative','fusion','moment']:
        a=x[:,None,:]*phase[:,:8]
        envelope=waves(a,32)
        g=abs(envelope)**2-(abs(x)**2).sum(1)[:,None,None]
        if name=='moment':
            v=(g**4).mean(2)
        else:
            dw=waves(a*deriv,32)
            d=8*(g**3*(dw*envelope.conj()).real).mean(2)
            v=abs(d)/(np.median(abs(d),axis=1,keepdims=True)+1.e-12)
            sign=(d[:,:-1]<=0)&(d[:,1:]>=0)
            left=abs(d[:,:-1])<=abs(d[:,1:])
            bonus=np.zeros_like(d,bool)
            bonus[:,:-1]|=sign&left
            bonus[:,1:]|=sign&~left
            v+=.35*(~bonus)
            if name=='fusion':
                v=rank(v)+rank(neural)
        return maximum(x,order(v)[:,:8]).min(1)
    q=int(name.split('_')[-1])
    low=maximum(x,np.arange(J),q)
    idx=order(low)
    if name.startswith('fixed'):
        z=maximum(x,idx[:,:8]).min(1)
        b=col(low,idx[:,8:9])[:,0]
        cert=z+TOL<b
        bound=np.maximum(0,z-b)
        return z
    # Progressive exact verification with compaction of unresolved blocks.
    z=np.full(len(x),np.inf)
    active=np.arange(len(x))
    for i in range(J):
        if not len(active):
            break
        current=idx[active,i]
        z[active]=np.minimum(z[active],maximum(x[active],current[:,None])[:,0])
        if i+1<J:
            active=active[z[active]+TOL>=low[active,idx[active,i+1]]]
    return z

deriv=2j*np.pi*np.arange(8)**2
if __name__=='__main__':
    model=None
    names=['derivative','moment','fixed_16','fixed_32','fixed_64','exact_16','exact_32','exact_64','full']
    if '--models' in sys.argv:
        from replay import weights,evaluate,features,rank,torch
        torch.set_num_threads(1)
        torch.set_num_interop_threads(1)
        model=weights(8192)
        names+=['neural','fusion']
        print('PyTorch',torch.__version__)
    print('NumPy',np.__version__)
    x=draws(np.random.default_rng(834021),256).reshape(3,256,8).transpose(1,0,2).reshape(-1,8)
    ref,p,m,low=scores(x)
    data=[]
    for rep in range(8):
        for name in np.roll(names,rep*3):
            start=perf_counter()
            z=np.concatenate([compute(x[i:i+48],name,model) for i in range(0,len(x),48)])
            ms=1000*(perf_counter()-start)/len(x)
            if name.startswith('exact') or name=='full':
                np.testing.assert_allclose(z,ref.min(1),rtol=0,atol=TOL)
            elif name.startswith('fixed') or name in ['moment','derivative']:
                v=p if name=='derivative' else m if name=='moment' else low[int(name.split('_')[-1])]
                np.testing.assert_allclose(z,col(ref,order(v)[:,:8]).min(1),rtol=0,atol=TOL)
            elif rep==0:
                raw=evaluate(model,features(x.reshape(256,3,8).transpose(1,0,2).reshape(-1,8)))[0]
                v=raw.reshape(3,256,J).transpose(1,0,2).reshape(-1,J)
                if name=='fusion':
                    v=rank(v)+rank(p)
                np.testing.assert_allclose(z,col(ref,order(v)[:,:8]).min(1),rtol=0,atol=TOL)
            if rep:
                data.append(dict(repeat=rep,method=name,ms_per_block=ms))
        print('round',rep,flush=True)
    write('timing',data)
    for method in names:
        values=[d['ms_per_block'] for d in data if d['method']==method]
        print(method,np.percentile(values,[25,50,75]))
