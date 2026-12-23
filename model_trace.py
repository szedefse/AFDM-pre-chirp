"""Replay the Gaussian example shared by Figs. 1, 4 and 8. PyTorch 2.6 with NumPy 1.26."""
from pathlib import Path
import sys
import torch,numpy as np
import torch.nn.functional as fn
from replay import weights,features
from direct import benchmark,db,waves,phase,order
state=weights(8192)
out=Path(__file__).resolve().parent/'data'
idx=30
sample=benchmark(8192)
sample_features=features(sample)
cache=np.load(out.parent/'reference'/'seed_8192.npz',allow_pickle=False)
norm=state
z=torch.tensor((sample_features[idx:idx+1]-norm['x_mean'])/norm['x_std'],dtype=torch.float32)
w=state['state_dict']
def dense(x,name):return fn.linear(x,w[name+'.weight'],w[name+'.bias'])
def ln(x,name):return fn.layer_norm(x,(x.shape[-1],),w[name+'.weight'],w[name+'.bias'])
def conv(x,name):return fn.conv1d(fn.pad(x,(2,2),mode='circular'),w[name+'.conv.weight'],w[name+'.conv.bias'])
def hidden(x,k,n):return ln(fn.gelu(dense(x,k+'.'+str(n))),k+'.'+str(n+2))
base=dense(hidden(hidden(z,'base.net',0),'base.net',4),'base.net.8')
B=w['tr_basis']
basis=torch.tanh(w['phys_scale'])*(dense(hidden(z,'phys_coeff',0),'phys_coeff.4') @ B/6)
g=torch.sigmoid(dense(fn.gelu(dense(z,'condition.0')),'condition.3'))
h=base+basis
blocks=[base,basis,h]
for i in range(3):
 c=h-h.mean(1,keepdim=True)
 e=fn.relu(c-fn.softplus(w['thresholds'][i])*c.std(1,keepdim=True).clamp_min(1e-4))
 change=conv(fn.gelu(conv(e[:,None,:],f'refiners.{i}.0')),f'refiners.{i}.2')[:,0,:]
 change+=torch.tanh(w['proj_scale'])*(e @ B.T @ B/6)
 h=h-fn.softplus(w['steps'][i])*g[:,i:i+1]*change
 blocks.append(h)
angle=2*np.pi*w['phase_embedding.grid'][:,None]*w['phase_embedding.freqs'][None,:]
E=dense(torch.cat([h.T,angle.sin(),angle.cos()],1),'set_token_proj')
q,k,v=fn.linear(E,w['set_mha.in_proj_weight'],w['set_mha.in_proj_bias']).reshape(128,3,4,12).permute(1,2,0,3)
A=torch.softmax(q @ k.transpose(1,2)/(12**.5),dim=-1)
mixed=dense((A @ v).transpose(0,1).reshape(128,48),'set_mha.out_proj')
correction=dense(ln(mixed,'set_out.0'),'set_out.1').T
s=h+torch.tanh(w['mixer_scale'])*correction
pred=s.numpy().ravel()*float(norm['y_std'])+float(norm['y_mean'])
print('Peak score error',np.max(abs(pred-cache['neural_scores'][idx])))
print('Head extrema',A.amin((1,2)),A.amax((1,2)))
np.testing.assert_allclose(pred,cache['neural_scores'][idx],rtol=0,atol=2e-5)
r=pred.argsort(kind='stable').argsort()
np.testing.assert_array_equal(r,order(order(cache['neural_scores']))[idx])
p_rank=cache['physics_rank'][idx]
fused=(p_rank+r)/2
chosen=fused.argsort(kind='stable')[:8]
x=sample[idx:idx+1]
target=db((abs(waves(x[:,None,:]*phase[:,:8],640))**2).max(2),(abs(x)**2).sum(1))[0]
assert (r[76],p_rank[76],target.argmin(),chosen[5])==(9,21,76,76)
print(chosen,target[chosen])
np.savez_compressed(out/'model_trace.npz',states=torch.cat(blocks).numpy(),attention=A.numpy(),neural=r,physical=p_rank,chosen=chosen,papr=target,bank=B.numpy())
