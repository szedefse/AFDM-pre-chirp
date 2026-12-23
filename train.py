"""Compact reimplementation of the trained ranker and its optimization.
Use --smoke for an architecture and gradient check. Full training is optional.
No published scores are overwritten. Exact checkpoint replay uses replay.py.
"""
import argparse
import copy
import math
import torch
from torch import nn
import torch.nn.functional as F
from torch.utils.data import DataLoader,TensorDataset
from direct import *
from replay import features,weights,evaluate

def basis():
    t=torch.linspace(-1.,1.,128)
    bank=[]
    for f in [1,2,3,5,8,13]:
        for b in [0.,.5,-.5]:
            angle=2*math.pi*f*t+math.pi*b*t**2
            bank.extend([torch.sin(angle),torch.cos(angle)])
    return F.normalize(torch.stack(bank),dim=1)

class Circular(nn.Module):
    def __init__(self,a,b,q):
        super().__init__()
        self.conv=nn.Conv1d(a,b,q)
        self.half=q//2
    def forward(self,x):
        return self.conv(F.pad(x,(self.half,self.half),mode='circular'))

def pair(q):
    return nn.Sequential(Circular(1,12,q),nn.GELU(),Circular(12,1,q))

class Selector(nn.Module):
    def __init__(self,variant='main'):
        super().__init__()
        self.variant=variant
        self.base=nn.Module()
        self.base.net=nn.Sequential(nn.Linear(83,192),nn.GELU(),nn.LayerNorm(192),nn.Dropout(.05),
            nn.Linear(192,192),nn.GELU(),nn.LayerNorm(192),nn.Dropout(.05),nn.Linear(192,128))
        self.register_buffer('tr_basis',basis())
        self.phys_coeff=nn.Sequential(nn.Linear(83,96),nn.GELU(),nn.LayerNorm(96),nn.Dropout(.05),nn.Linear(96,36))
        self.phase_embedding=nn.Module()
        self.phase_embedding.register_buffer('grid',torch.arange(128,dtype=torch.float32)/128)
        self.phase_embedding.register_buffer('freqs',torch.arange(1,9,dtype=torch.float32))
        self.condition=nn.Sequential(nn.Linear(83,96),nn.GELU(),nn.Dropout(.05),nn.Linear(96,3),nn.Sigmoid())
        self.thresholds=nn.Parameter(torch.zeros(3))
        self.steps=nn.Parameter(torch.full((3,),.12))
        self.refiners=nn.ModuleList([pair(5) for _ in range(3)])
        if variant!='NoMHA':
            self.set_token_proj=nn.Linear(17,48)
            self.set_mha=nn.MultiheadAttention(48,4,batch_first=True)
            self.set_out=nn.Sequential(nn.LayerNorm(48),nn.Linear(48,1))
            self.mixer_scale=nn.Parameter(torch.tensor(0.))
        # These two auxiliary heads were retained in the saved state. Their loss weights are zero.
        self.goodset_head=pair(3)
        self.tail_head=pair(5)
        self.phys_scale=nn.Parameter(torch.tensor(0.))
        self.proj_scale=nn.Parameter(torch.tensor(0.))
    def forward(self,z):
        h=self.base.net(z)
        B=self.tr_basis
        if self.variant!='NoAFDM':
            h=h+self.phys_scale.tanh()*(self.phys_coeff(z) @ B/6)
        gain=self.condition(z)
        for i in range(1 if self.variant=='OneStep' else 3):
            c=h-h.mean(1,keepdim=True)
            e=F.relu(c-F.softplus(self.thresholds[i])*c.std(1,keepdim=True).clamp_min(1.e-4))
            change=torch.zeros_like(e)
            if self.variant!='NoCircular':
                change=change+self.refiners[i](e[:,None,:])[:,0,:]
            if self.variant!='NoAFDM':
                change=change+self.proj_scale.tanh()*(e @ B.T @ B/6)
            h=h-F.softplus(self.steps[i])*gain[:,i:i+1]*change
        if self.variant=='NoMHA':
            return h
        angle=2*math.pi*self.phase_embedding.grid[:,None]*self.phase_embedding.freqs[None,:]
        emb=torch.cat([angle.sin(),angle.cos()],1)
        tokens=self.set_token_proj(torch.cat([h[:,:,None],emb.expand(len(h),-1,-1)],2))
        mixed,_=self.set_mha(tokens,tokens,tokens)
        return h+self.mixer_scale.tanh()*self.set_out(mixed)[:,:,0]

def loss(scores,y,weight,epoch,training):
    tau=.60+(.18-.60)*min(1.,(epoch-1)/11)
    logits=-scores/tau
    if training:
        logits=logits-torch.empty_like(logits).exponential_().log()
    remaining=torch.ones_like(logits)
    mask=torch.zeros_like(logits)
    for _ in range(8):
        p=F.softmax(logits+remaining.log(),dim=1)
        mask=mask+p
        remaining=(remaining-p).clamp_min(1.e-6)
    mask=mask.clamp(0,1)
    reg=(weight*(scores-y)**2).sum()/weight.sum()
    ce=F.cross_entropy(-scores/.35,y.argmin(1))
    top=torch.topk(y,k=8,dim=1,largest=False)
    hit=mask.gather(1,top.indices).sum(1)
    dice=(2*hit+1.e-6)/(mask.sum(1)+8+1.e-6)
    overlap=(.5*(1-dice)+.5*(1-hit/8)).mean()
    prob=mask/mask.sum(1,keepdim=True).clamp_min(1.e-6)
    relative=y-y.min(1,keepdim=True).values
    energy=(prob*(relative+.1*F.relu(y-top.values[:,7:8]-.03))).sum(1).mean()
    grid=torch.arange(128,dtype=scores.dtype,device=scores.device)
    distance=(grid[:,None]-grid[None,:]).abs()
    distance=torch.minimum(distance,128-distance)/128.
    kernel=torch.exp(-distance**2/(2*.035**2)).masked_fill(distance==0,0)
    diversity=((prob @ kernel)*prob).sum(1).mean()
    return reg+.05*ce+.25*overlap+.08*energy+.02*diversity

def synth(x):
    return np.concatenate([db((abs(waves(b[:,None,:]*phase[:,:8],M))**2).max(2),
                            (abs(b)**2).sum(1)) for b in (x[j:j+32] for j in range(0,len(x),32))])

def chunks(rng,n,stats=None):
    symbols=draws(rng,n)
    x=features(symbols); y=synth(symbols)
    if stats is None:
        stats=dict(x_mean=x.mean(0,keepdims=True),x_std=x.std(0,keepdims=True)+1.e-8,
                   y_mean=y.mean(),y_std=y.std()+1.e-8)
    z=(x-stats['x_mean'])/stats['x_std']
    target=(y-stats['y_mean'])/stats['y_std']
    weight=.2+np.exp(-(y-y.min(1,keepdims=True))/.45)
    return TensorDataset(*(torch.as_tensor(arr,dtype=torch.float32) for arr in
                           (z,target,weight/weight.mean()))),stats

def run(o):
    rng=np.random.default_rng(o.seed)
    torch.manual_seed(o.seed+10000+27)
    model=Selector(o.variant).to(o.device)
    n,v,epochs,batch=(32,16,2,32) if o.smoke else (10000,2000,25,512)
    train,stats=chunks(rng,n)
    valid,_=chunks(rng,v,stats)
    if o.smoke:
        # Verify each architecture against its independently coded frozen forward pass.
        original=features(draws(rng,16))
        for variant in ('main','Full','OneStep','NoAFDM','NoCircular','NoMHA'):
            st=weights(8192,variant)
            check=Selector(variant).eval()
            torch.testing.assert_close(check.tr_basis,st['state_dict']['tr_basis'])
            check.load_state_dict(st['state_dict'],strict=True)
            with torch.inference_mode():
                z=torch.tensor((original-st['x_mean'])/st['x_std'],dtype=torch.float32)
                pred=check(z).numpy()*float(st['y_std'])+float(st['y_mean'])
            np.testing.assert_allclose(pred,evaluate(st,original)[0],rtol=0,atol=3.e-5)
        print('Verified six checkpoint paths')
    generator=torch.Generator().manual_seed(o.seed+20000+27)
    loader=DataLoader(train,batch_size=batch,shuffle=True,generator=generator)
    optim=torch.optim.AdamW(model.parameters(),lr=.001,weight_decay=.0001)
    best=np.inf
    stale=0
    for epoch in range(1,epochs+1):
        model.train()
        for data in loader:
            x,y,w=(t.to(o.device) for t in data)
            optim.zero_grad(set_to_none=True)
            obj=loss(model(x),y,w,epoch,True)
            obj.backward()
            nn.utils.clip_grad_norm_(model.parameters(),5.,error_if_nonfinite=True)
            optim.step()
        model.eval()
        losses=[]
        with torch.no_grad():
            for j in range(0,len(valid),batch):
                x,y,w=(t[j:j+batch].to(o.device) for t in valid.tensors)
                losses.append(loss(model(x),y,w,epoch,False).item())
        current=np.mean(losses)
        print(epoch,'validation',current,flush=True)
        if current<best-1.e-5:
            best=current
            state=copy.deepcopy(model.state_dict())
            stale=0
        else:
            stale+=1
        if stale>=7:
            break
    if not o.smoke:
        arrays={k:v.cpu().numpy() for k,v in state.items()}
        np.savez_compressed(f'newfit_{o.variant}_{o.seed}.npz',**arrays,**stats,c2_grid=np.arange(128)/256)
if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--seed',type=int,default=8192)
    p.add_argument('--variant',choices=['main','Full','OneStep','NoAFDM','NoCircular','NoMHA'],default='main')
    p.add_argument('--device',default='cpu')
    p.add_argument('--smoke',action='store_true')
    run(p.parse_args())
