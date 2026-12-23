"""Independent Gaussian stress test on new blocks. No training or project files.
Run from output directory with Python 3 and NumPy. Writes stress.csv and speed.csv.
"""
import numpy as np, csv, time, platform
phase=np.exp(2j*np.pi*np.outer(np.arange(128)/256,np.arange(64)**2))
def peak(x,Q,idx=None):
    a=x[:,None,:]*(phase if idx is None else phase[idx])
    if Q<64:
        a=a.reshape(*a.shape[:-1],64//Q,Q).sum(axis=-2)
    w=np.fft.ifft(a,n=Q,axis=-1)*Q
    return 10*np.log10((abs(w)**2).max(2)/(abs(x)**2).sum(1)[:,None])
def screen(x,Q):
    low=peak(x,Q)
    idx=low.argsort(axis=1,kind='stable')[:,:9]
    z=peak(x,640,idx[:,:8]).min(1)
    b=np.take_along_axis(low,idx,axis=1)[:,8]
    return z,z+1e-9<b
def batches(X):
    for i in range(0,len(X),32):yield X[i:i+32]
def test(X):
    full=np.vstack([peak(x,640) for x in batches(X)])
    for Q in (32,64,128):
        low=np.vstack([peak(x,Q) for x in batches(X)])
        assert np.all(low<=full+1e-9)
        idx=low.argsort(axis=1,kind='stable')[:,:9]
        z=np.take_along_axis(full,idx[:,:8],axis=1).min(1)
        cert=z+1e-9<np.take_along_axis(low,idx,axis=1)[:,8]
        regret=z-full.min(1)
        assert (regret[cert]<1e-9).all()
        yield [Q,int(cert.sum()),int((regret==0).sum()),regret.mean(),regret.max()]
with open('stress.csv','w',newline='') as f:
    w=csv.writer(f);w.writerow(['active','Q','cert','optimal','mean','maximum'])
    for count in [8,16,32,64]:
        rng=np.random.default_rng(20261215+count)
        X=np.zeros((1024,64),complex)
        X[:,:count]=(rng.normal(size=(1024,count))+1j*rng.normal(size=(1024,count)))/np.sqrt(2)
        for row in test(X):
            print(count,row,flush=True);w.writerow([count]+row)
        if count==8:base=X[:256].copy()
print(platform.processor(),np.__version__)
with open('speed.csv','w',newline='') as f:
    w=csv.writer(f);w.writerow(['repeat','Q_or_full','ms_per_block'])
    for rep in range(6):
        for q in np.roll([32,64,640],rep):
            start=time.perf_counter()
            out=[peak(x,640).min(1) if q==640 else screen(x,int(q))[0] for x in batches(base)]
            elapsed=1000*(time.perf_counter()-start)/len(base)
            if rep:w.writerow([rep,q,elapsed])
