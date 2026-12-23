"""Reproduce the additional vector graphics from generated symbols and tabulated results."""
from pathlib import Path
import csv, sys
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib as mpl
import numpy as np
from matplotlib.lines import Line2D
D=Path(__file__).resolve().parent
from direct import benchmark,phase,db,waves,order
for name in ('preview','source'):
    (D/name).mkdir(exist_ok=True)
def read(filename):
    return list(csv.DictReader((D/'data'/(filename+'.csv')).open(encoding='utf-8-sig')))
navy,blue,amber,teal,red,gray='#172F45','#2368A0','#AF5300','#00756C','#B02B41','#506274'
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':8.7,'axes.labelsize':8.8,
    'axes.titlesize':9.2,'axes.titleweight':'bold','axes.spines.right':False,
    'axes.spines.top':False,'axes.linewidth':.7,'axes.edgecolor':gray,'axes.labelcolor':navy,
    'axes.titlecolor':navy,'text.color':navy,'xtick.color':navy,'ytick.color':navy,
    'xtick.labelsize':8.1,'ytick.labelsize':8.1,'xtick.major.size':2.5,'ytick.major.size':2.5,
    'legend.frameon':False,'legend.fontsize':8.2,'lines.linewidth':1.3,'pdf.fonttype':42,
    'ps.fonttype':42,'axes.axisbelow':True,'mathtext.fontset':'dejavusans',
    'axes.formatter.useoffset':False})
def save(num,f):
    for folder,fmt in (('source','pdf'),('preview','png')):
        f.savefig(D/folder/('F%02d.'%num+fmt),bbox_inches='tight',pad_inches=.045,dpi=180)
    plt.close(f)
def panel(a,h):
    a.set_title(h,loc='left',pad=5)
    a.grid(axis='y',color='#DDE3E9',lw=.55)
def curve(seed,row,tones,q):
    x=benchmark(seed)[row:row+1]
    a=x[:,None,:]*phase[:,tones]
    return db((abs(waves(a,q,tones))**2).max(2),(abs(x)**2).sum(1))[0]
tones=np.arange(8)
# 21. Compare actual samples before and after the index map.
base=curve(8192,30,tones,640)
comb=curve(8192,30,9*tones,640)
r=(81*np.arange(128))%128
np.testing.assert_allclose(comb,base[r],rtol=0,atol=1.e-9)
f,axes=plt.subplots(1,2,figsize=(7.1,2.43),layout='constrained',sharey=True)
for ax,y,marker,hue,heading in zip(axes,[base,comb],[76,12],[blue,teal],
        ['A   Adjacent tones,  $s=1$','B   Interleaved tones,  $s=9$']):
    panel(ax,heading)
    ax.plot(np.arange(128),y,color=hue,lw=.9,marker='.',ms=2.45)
    ax.plot(marker,y[marker],marker='*',mec='white',mew=.5,ms=12,c=red,zorder=4)
    ax.set(xlim=(-2,129),xticks=[0,32,64,96,127],xlabel='Pre-chirp index  $j$',ylim=(2.44, max(base)+.39))
    ax.annotate('$j='+str(marker)+'$',(marker,y[marker]),(marker+17,2.66),fontsize=8.8,color=red,
        bbox=dict(boxstyle='round,pad=.15',fc='white',ec='none',alpha=.96),
        arrowprops=dict(arrowstyle='-',color=red,lw=.75,shrinkB=4.5))
axes[0].set_ylabel('Full-grid PAPR (dB)')
save(21,f)
# 22. A success and the largest observed loss, with the same sampling rule.
f,axes=plt.subplots(1,2,figsize=(7.12,2.72),layout='constrained')
for ax,seed,row,head in zip(axes,[8192,8195],[30,756],
        ['A   Certified after one check','B   Minimum at position nine']):
    y=curve(seed,row,tones,640)
    low=curve(seed,row,tones,32)
    j=order(low[None,:])[0,:11]
    t=np.arange(1,12)
    z=np.minimum.accumulate(y[j])
    panel(ax,head)
    ax.axvspan(8.5,11.5,color='#F3F0EB',lw=0)
    ax.vlines(t,low[j],y[j],color='#9BA9B6',lw=.8)
    ax.plot(t,low[j],'o-',color=blue,ms=4,mfc='white',mew=1)
    ax.scatter(t,y[j],marker='^',color=amber,s=18)
    ax.step(t,z,where='post',color=teal,lw=1.3,ls='--')
    ax.axvline(8.5,ls=':',lw=1,c=gray)
    ax.set(xticks=t,xlim=(.6,11.4),xlabel='Position in ascending bound order')
    if seed==8192:
        ax.set_ylabel('PAPR (dB)')
        ax.set_ylim(2.64,3.55)
    else:
        ax.set_ylim(3.53,4.11)
        ax.annotate('0.00399 dB',(9,y[j[8]]),(6.2,3.60),fontsize=8.1,color=red,
         arrowprops={'arrowstyle':'->','color':red,'lw':.8})
f.legend(handles=[Line2D([],[],c=blue,marker='o',ms=4,mfc='white',label='Lower bound'),
    Line2D([],[],c=amber,marker='^',lw=0,ms=4,label='Full PAPR'),
    Line2D([],[],c=teal,ls='--',label='Best so far'),mpl.patches.Patch(fc='#F3F0EB',label='Beyond $K=8$')],
    loc='outside lower center',ncol=4,columnspacing=1.35)
save(22,f)
# 23. Exact counts avoid rounding rare certificates to zero.
geo=read('geometry')
f,axes=plt.subplots(1,2,figsize=(7.16,2.86),layout='constrained',sharey=True)
cm=mpl.colors.LinearSegmentedColormap.from_list('count',['#EEF4F6','#A2D8CF','#2A827E','#193F64'])
for ax,key,heading in zip(axes,['cert','optimal'],['A   Certified','B   Grid minimum attained']):
    A=np.array([[int(next(row[key] for row in geo if row['allocation']==name and int(row['Q'])==q))
        for q in (10,20,40,80)] for name in ('low8','comb9','sparse8','low32','all64')])
    ax.set_title(heading,loc='left',pad=6)
    ax.pcolormesh(A,cmap=cm,vmin=0,vmax=4096,edgecolor='white',linewidth=1.3)
    ax.set(yticks=np.arange(5)+.5,yticklabels=['Adjacent 8','8 at stride 9','Irregular 8','Adjacent 32','All 64'],
           xticks=np.arange(4)+.5,xticklabels=['10, 18','20, 16','40, 12','80, 4'],xlabel='Coarse samples and full checks  $(Q,K)$')
    ax.set_ylim(5,0)
    for (k,l),v in np.ndenumerate(A):
        ax.text(l+.5,k+.5,f'{v:,}',ha='center',va='center',weight='bold',size=8.7,color='white' if v>2250 else navy)
save(23,f)
# 24. Same-machine measurements. Seven timing repeats per method.
timing=read('timing')
f,ax=plt.subplots(figsize=(7.12,2.86),layout='constrained')
keys=['neural','derivative','fusion','moment','fixed_16','fixed_32','fixed_64','exact_16','exact_32','exact_64','full']
labels=['Neural','Derivative','Fusion','Moment','Fixed, 16','Fixed, 32','Fixed, 64','Adaptive, 16','Adaptive, 32','Adaptive, 64','Exhaustive']
for k,method in enumerate(keys):
    values=[float(t['ms_per_block']) for t in timing if t['method']==method]
    left,value,right=np.percentile(values,[25,50,75])
    color=blue if k<4 else teal if k<7 else amber if k<10 else navy
    ax.hlines(k,0,value,color=color,lw=1.6,alpha=.45)
    ax.errorbar(value,k,xerr=[[value-left],[right-value]],color=color,ms=4.5,capsize=2.8,elinewidth=1.55,marker='o')
    ax.text(right+.024,k,f'{value:.3f}',va='center',size=8.0,color=navy)
ax.set(yticks=range(len(keys)),yticklabels=labels,xticks=np.arange(7)*.2,xlim=(0,1.32),ylim=(10.65,-.68),xlabel='CPU time per block (ms)')
ax.grid(axis='x',color='#DDE3E9',lw=.55)
for at in (3.5,6.5,9.5):
    ax.axhline(at,lw=.4,c=gray,alpha=.45,ls='--')
save(24,f)
