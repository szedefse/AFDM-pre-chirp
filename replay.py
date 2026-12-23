"""CPU replay on new streams using bundled numerical checkpoints.
Run python fresh.py --save before this script. PyTorch 2.6 with NumPy 1.26.
"""
import torch
import torch.nn.functional as F
from fresh import metrics
from direct import *
torch.set_num_threads(4)

DATA=Path(__file__).resolve().parent
def weights(seed,variant='main'):
    keys=('x_mean','x_std','y_mean','y_std','c2_grid')
    with np.load(DATA/'weights'/f'{variant}_{seed}.npz',allow_pickle=False) as file:
        st={key:file[key] for key in keys}
        st['state_dict']={key:torch.from_numpy(file[key]) for key in file.files if key not in keys}
    st['model_key']='MDV2SetMHA'+variant
    return st

def features(x):
    ii,jj=np.triu_indices(8,k=1)
    pairs=(x[:,jj]*x[:,ii].conj()).copy().view(np.float64)
    kind=np.repeat(np.eye(3),len(x)//3,axis=0)
    return np.concatenate([x.real,x.imag,abs(x),pairs,kind],axis=1)

@torch.inference_mode()
def evaluate(st,feat):
    label=st['model_key']
    z=torch.tensor((feat-st['x_mean'])/st['x_std'],dtype=torch.float32)
    w=st['state_dict']
    def dense(x,n):return F.linear(x,w[n+'.weight'],w[n+'.bias'])
    def ln(x,n):return F.layer_norm(x,(x.shape[-1],),w[n+'.weight'],w[n+'.bias'])
    def conv(x,n):return F.conv1d(F.pad(x,(2,2),mode='circular'),w[n+'.conv.weight'],w[n+'.conv.bias'])
    def hidden(x,k,n):return ln(F.gelu(dense(x,k+'.'+str(n))),k+'.'+str(n+2))
    B=w['tr_basis']
    angle=2*np.pi*w['phase_embedding.grid'][:,None]*w['phase_embedding.freqs'][None,:]
    pos=torch.cat([angle.sin(),angle.cos()],1)
    def score(v):
        h=dense(hidden(hidden(v,'base.net',0),'base.net',4),'base.net.8')
        if label!='MDV2SetMHANoAFDM':
            h+=torch.tanh(w['phys_scale'])*(dense(hidden(v,'phys_coeff',0),'phys_coeff.4') @ B/6)
        gain=torch.sigmoid(dense(F.gelu(dense(v,'condition.0')),'condition.3'))
        for i in range(1 if label=='MDV2SetMHAOneStep' else 3):
            c=h-h.mean(1,keepdim=True)
            e=F.relu(c-F.softplus(w['thresholds'][i])*c.std(1,keepdim=True).clamp_min(1.e-4))
            change=torch.zeros_like(h)
            if label!='MDV2SetMHANoCircular':
                change+=conv(F.gelu(conv(e[:,None,:],f'refiners.{i}.0')),f'refiners.{i}.2')[:,0,:]
            if label!='MDV2SetMHANoAFDM':
                change+=torch.tanh(w['proj_scale'])*(e @ B.T @ B/6)
            h=h-F.softplus(w['steps'][i])*gain[:,i:i+1]*change
        if 'set_token_proj.weight' not in w:
            return h,h
        E=dense(torch.cat([h[:,:,None],pos.expand(len(v),-1,-1)],2),'set_token_proj')
        q,k,val=F.linear(E,w['set_mha.in_proj_weight'],w['set_mha.in_proj_bias']).reshape(len(v),128,3,4,12).permute(2,0,3,1,4)
        mixed=F.scaled_dot_product_attention(q,k,val)
        m=dense(mixed.transpose(1,2).reshape(len(v),128,48),'set_mha.out_proj')
        correction=dense(ln(m,'set_out.0'),'set_out.1')[:,:,0]
        return h+torch.tanh(w['mixer_scale'])*correction,h
    out=zip(*(score(u) for u in z.split(96)))
    return [(torch.cat(batch).numpy()*float(st['y_std'])+float(st['y_mean'])) for batch in out]

def rank(x):
    return order(order(x))

def main():
    rows=[]; checks=[]; pairs=[]
    for seed in range(8192,8197):
        sub=f'seed_{seed}'
        trial=1200000+seed
        cache=np.load(DATA/'reference'/f'{sub}.npz',allow_pickle=False)
        feat0=features(benchmark(seed))
        state=weights(seed)
        pred,_=evaluate(state,feat0)
        archived=cache['neural_scores']
        diff=abs(pred-archived).max()
        np.testing.assert_allclose(pred,archived,rtol=0,atol=3.e-5)
        change=int((np.sort(order(pred)[:,:8],1)!=np.sort(order(archived)[:,:8],1)).any(1).sum())
        checks.append(dict(seed=seed,max_abs_score=diff,changed_lists=change))
        print('archive',checks[-1],flush=True)
        with np.load('local_'+str(seed)+'.npz') as data:
            x,y,p,m,ell=[data[k] for k in ('x','y','p','m','ell')]
        f=features(x)
        pr=rank(p)
        def record(name,a):
            rr=rank(a)+pr
            rows.append(metrics(trial,name,a,y))
            rows.append(metrics(trial,name+'_fused',rr,y))
            return rr
        s,h=evaluate(state,f)
        fused=record('main',s)
        record('bypass_at_inference',h)
        tri=order(fused)[:,:8]
        z0=col(y,tri).min(1)
        for name,other in [('neural',s),('derivative',p),('moment',m),('peak32',ell)]:
            short=order(other)[:,:8]
            z=col(y,short).min(1)
            delta=z-z0
            pairs.append(dict(seed=trial,competitor=name,lower_fusion=int((delta>TOL).sum()),
                      higher_fusion=int((delta<-TOL).sum()),tied=int((abs(delta)<=TOL).sum()),
                      delta_regret=delta.mean(),delta_hit_pp=100*(((tri==y.argmin(1)[:,None]).any(1)).mean()-
                                  ((short==y.argmin(1)[:,None]).any(1)).mean())))
        for typ in ('Full','NoAFDM','OneStep','NoCircular','NoMHA'):
            second=weights(seed,typ)
            for key in ('x_mean','x_std','y_mean','y_std','c2_grid'):
                np.testing.assert_allclose(second[key],state[key],atol=1.e-6,rtol=1.e-6)
            vals,_=evaluate(second,f)
            record(typ,vals)
        write('fresh_network',rows)
        write('fresh_paired',pairs)
        write('network_audit',checks)
        print(trial,rows[-14],rows[-13],flush=True)
if __name__=='__main__':
    main()
