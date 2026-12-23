"""Recompute archived results from seeds, archived network scores and ranks.
Use python archive.py --save to retain intermediate arrays for transfer.py.
"""
from pathlib import Path
import sys,csv,numpy as np
from fresh import scores
from direct import draws
data=Path(__file__).resolve().parent
def sort(a):return np.argsort(a,axis=1,kind='stable')
def take(a,idx):return np.take_along_axis(a,idx,axis=1)
def unit(a):return (a-a.mean(1,keepdims=True))/np.maximum(a.std(1,keepdims=True),1.e-12)
def dump(name,data):
    with open(name+'.csv','w',newline='') as out:
        w=csv.DictWriter(out,fieldnames=data[0]);w.writeheader();w.writerows(data)
certificates=[]
outputs={}; runs=[]; check=[]; val=[]
for seed in range(8192,8197):
    rng=np.random.default_rng(seed)
    draws(rng,10000)
    valid=draws(rng,2000)
    x=draws(rng,5000)
    vgrid=scores(valid)[0].astype('float32')
    y,physics_scores,mom,levels=scores(x)
    if '--save' in sys.argv:
        np.savez('archive_'+str(seed)+'.npz',y=y)
    b=np.load(data/'reference'/f'seed_{seed}.npz',allow_pickle=False)
    p=b['physics_rank'].astype(float)
    n=sort(sort(b['neural_scores'])).astype(float)
    val.append([vgrid,b['val_neural'].astype('float32'),b['val_physics'].astype('float32')])
    f=(n+p)/2
    F=sort(f)
    N,P=sort(n),sort(p)
    Z=sort(unit(b['neural_scores'].astype(float))+unit(physics_scores.astype('float32').astype(float)))
    alt=sort(np.minimum(2*n,2*p+1))
    U=sort(np.random.default_rng(seed+100000).random(y.shape))
    G=sort(mom)
    E=np.tile(np.arange(0,128,16),(len(y),1))
    best=y.argmin(1)
    hits={}
    extra=[]
    for Q in (16,32,64):
        L=levels[Q]
        assert np.max(L-y)<1e-9
        order=sort(L)
        extra.append(('peak'+str(Q),order,8))
        assert np.allclose(take(L,order)[:,0],L.min(1))
        for k in (1,2,4,8):
            z=take(y,order[:,:k]).min(1)
            margin=z-take(L,order[:,k:k+1])[:,0]
            cert=margin < -1e-9
            r=z-y.min(1)
            assert (r[cert]<1e-9).all() and np.all(r<=np.maximum(margin,0)+1e-9)
            certificates.append(dict(seed=seed,Q=Q,K=k,cert=int(cert.sum()),hits=int((order[:,:k]==best[:,None]).any(1).sum()),tail=np.quantile(z.reshape(3,-1),.999,axis=1).mean(),regret=r.mean(),bound=np.maximum(margin,0).mean(),max_regret=r.max()))
    for method,idx,k in extra+[('fixed',E,8),('uniform',U,8),('moment',G,8),('neural',N,8),('derivative',P,8),('alternate',alt,8),('zscore',Z,8)]+[('fusion',F,k) for k in (1,2,4,8,16,32,64,128)]:
        sub=idx[:,:k]
        z=take(y,sub).min(1);hit=(sub==best[:,None]).any(1)
        if k==8:hits[method]=hit
        regret=z-y.min(1)
        tail=np.quantile(z.reshape(3,-1),.999,axis=1)
        gap=tail-np.quantile(y.min(1).reshape(3,-1),.999,axis=1)
        out=np.column_stack([z,hit,regret])
        outputs.setdefault((method,k),[]).append(out)
        for i,mod in enumerate(['Gaussian','64QAM','128QAM']):
            q=slice(5000*i,5000*i+5000)
            runs.append(dict(seed=seed,modulation=mod,method=method,k=k,tail=tail[i],gap=gap[i],hits=int(hit[q].sum()),regret=regret[q].mean()))
    H=hits['neural'];P0=hits['derivative'];B=hits['fusion']
    tie=take(f,F)[:,7]==take(f,F)[:,8]
    check.append(dict(seed=seed,both=sum(H&P0),onlyN=sum(H&~P0),onlyP=sum(P0&~H),neither=sum(~(H|P0)),recovered=sum(B&~(H|P0)),lost=sum(~B&(H|P0)),ties=sum(tie)))
    print(seed,check[-1],flush=True)
dump('certificates',certificates);dump('conditions',runs);dump('audit',check)
grid=np.array([i/20 for i in range(21)])
Y,N,P=map(np.concatenate,zip(*val))
scan=[]
for l in grid:
    l=float(l)  # match original Python scalar / float32 rank arithmetic
    idx=sort(l*N+(1-l)*P)[:,:8]
    z=take(Y,idx).min(1)
    scan.append([np.quantile(z.astype(float),.999),1-(idx==Y.argmin(1)[:,None]).any(1).mean(),(z.astype(float)-Y.min(1)).mean()])
loss=((np.array(scan)-np.min(scan,0))/np.ptp(scan,axis=0)).mean(1)
print('validation',grid[loss.argmin()],scan[loss.argmin()],loss.min())
np.savetxt('validation.csv',np.column_stack([grid,scan,loss]),delimiter=',',header='lambda,pooled_q,miss,regret,loss',comments='')
summary=[];ccdf=[];ts=np.arange(3,5.61,.025)
for (method,k),values in outputs.items():
    data=np.concatenate(values);z,h,r=data.T
    q=np.quantile(z.reshape(5,3,-1),.999,axis=2).mean(1)
    summary.append(dict(method=method,k=k,tail=q.mean(),sd=q.std(ddof=1),hits=int(h.sum()),regret=r.mean(),miss_cost=r[h==0].mean() if (h==0).any() else ''))
    print(method,k,*[round(float(t),7) for t in [q.mean(),q.std(ddof=1),h.sum(),r.mean(),r[h==0].mean() if (h==0).any() else 0]])
    if k==8 or k==128:
        ccdf.append((method if k==8 else 'oracle',(len(z)-np.searchsorted(np.sort(z),ts,'right'))/len(z)))
dump('overall',summary)
np.savetxt('ccdf.csv',np.column_stack([ts]+[a for _,a in ccdf]),delimiter=',',header='threshold,'+','.join(s for s,_ in ccdf),comments='')
