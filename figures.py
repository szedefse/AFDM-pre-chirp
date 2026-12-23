"""Rebuild the first 20 plot files from data/.
Python 3.10, matplotlib 3.10, NumPy 1.26. No network access needed."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle,FancyArrowPatch,Circle
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.lines import Line2D
import numpy as np
import csv
from pathlib import Path
D=Path(__file__).resolve().parent
for folder in ('source','preview'):(D/folder).mkdir(exist_ok=True)
navy,blue,amber,teal,red,gray,purple='#172F45','#2368A0','#BF650B','#007C70','#BB3048','#506274','#70479C'
pal=[blue,amber,teal,navy,purple]
names=['Neural','Derivative','Rank fusion','Oracle','Moment']
marks=['o','^','s','D','x']
sty=['-','--','-',(0,(5,2,1,2)),':']
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':9,'axes.labelsize':9,'axes.titlesize':9.3,'axes.titleweight':'bold','axes.spines.right':False,'axes.spines.top':False,'axes.linewidth':.7,'axes.edgecolor':gray,'axes.labelcolor':navy,'axes.titlecolor':navy,'text.color':navy,'xtick.color':navy,'ytick.color':navy,'xtick.labelsize':8.2,'ytick.labelsize':8.2,'xtick.major.size':3,'ytick.major.size':3,'legend.frameon':False,'legend.fontsize':8.4,'lines.linewidth':1.6,'pdf.fonttype':42,'ps.fonttype':42,'axes.axisbelow':True,'mathtext.fontset':'dejavusans','axes.formatter.useoffset':False})
def read(k):
 name=f'ch{k:02}' if type(k)==int else k
 with (D/'data'/(name+'.csv')).open(encoding='utf-8-sig') as f:return list(csv.DictReader(f))
def col(r,key):
 if type(key)==int:key=list(r[0])[key]
 return np.array([float(t[key]) for t in r])
def arr(k):
 r=read(k)
 return [col(r,i) for i in range(len(r[0]))]
def by(r,k):
 if isinstance(k,int):k=list(r[0])[k]
 return [[x for x in r if x[k]==v] for v in dict.fromkeys(x[k] for x in r)]
def plot(h,r=1,c=1,w=7.15,**kw):
 f,ax=plt.subplots(r,c,figsize=(w,h),layout='constrained',**kw)
 for a in np.atleast_1d(ax).flat:a.grid(axis='y',lw=.55,c='#D9E2E9')
 return f,ax
def save(i,f):
 f.savefig(D/'source'/f'F{i:02}.pdf',bbox_inches='tight',pad_inches=.05)
 f.savefig(D/'preview'/f'F{i:02}.png',dpi=190,bbox_inches='tight',pad_inches=.05)
 plt.close(f)
def title(a,t):
 a.set_title(t,loc='left',pad=6)
def key(f,count=3):
 f.legend(handles=[Line2D([],[],c=pal[i],marker=marks[i],ms=4,ls=sty[i],label=names[i]) for i in range(count)],loc='outside lower center',ncol=count,columnspacing=2,handlelength=2.7)
def line(a,x,y,i):
 a.plot(x,y,color=pal[i],ls=sty[i],marker=marks[i],ms=4.2,mec='white',mew=.6,label=names[i])
def canvas(h):
 f=plt.figure(figsize=(7.2,h*.5));a=f.add_axes((0,0,1,1),xlim=(0,14.4),ylim=(0,h));a.set_axis_off()
 return f,a
def txt(x,y,t,c=navy,s=9,b=False,ha='center'):
 a.text(x,y,t,color=c,fontsize=s,va='center',ha=ha,weight='bold' if b else 'normal',linespacing=1.25)
def box(x,y,w,h,t,c=navy,s=8.8,fill=True):
 a.add_patch(Rectangle((x-w/2,y-h/2),w,h,fc=c+'0C' if fill else 'white',ec=c,lw=.92))
 txt(x,y,t,c,s)
def arrow(*points,c=gray):
 if len(points)>2:a.plot(*zip(*points[:-1]),lw=1,c=c)
 a.add_patch(FancyArrowPatch(points[-2],points[-1],arrowstyle='-|>',color=c,mutation_scale=9,lw=1,shrinkA=0,shrinkB=.5))
def join(x1,x2,y,c=gray):arrow((x1,y),(x2,y),c=c)
trace=np.load(D/'data/model_trace.npz')
def paper(H):
 f=plt.figure(figsize=(7.2,H/100));a=f.add_axes([0,0,1,1],xlim=(0,720),ylim=(H,0));a.set_axis_off()
 return f,a
def frame(x,y,w,h,c,fc='white',lw=.8):
 a.add_patch(Rectangle((x,y),w,h,edgecolor=c,facecolor=fc,lw=lw))
def banner(x,y,w,t,c):
 frame(x,y,w,28,c,c)
 txt(x+11,y+14,t,'white',10.2,True,'left')
def down(x,y,b,c=gray):
 arrow((x,y),(x,b),c=c)
def spark(x,y,w,h,v,c,lim=None):
 v=np.asarray(v)
 lo,hi=lim if lim else (v.min(),v.max())
 a.plot(np.linspace(x,x+w,len(v)),y+h*(hi-v)/(hi-lo),lw=.76,c=c)
def sign(x,y,t,c):
 a.add_patch(Circle((x,y),10,ec=c,fc='white',lw=1.15,zorder=2))
 txt(x,y,t,c,11,True)
def matrix(x,y,w,h,data,cmap,vmin,vmax):
 a.imshow(data,extent=[x,x+w,y+h,y],origin='upper',interpolation='nearest',aspect='auto',cmap=cmap,vmin=vmin,vmax=vmax,zorder=1.5)
def rankstrip(x,y,w,v,c):
 for i,z in enumerate(v):
  a.add_patch(Rectangle((x+i*w/128,y),w/128+.05,16,ec='none',fc=c,alpha=.07+.93*(127-z)/127))
 frame(x+76*w/128-1,y-1,w/128+2,18,red,'none',1.15)
f,a=paper(722)
frame(146,3,428,35,navy,'#F1F5F8')
txt(360,20,'AFDM input block    ·    8 active complex symbols',navy,10.4,True)
for x,c in [(240,blue),(603,amber)]:
 arrow((360,38),(360,51),(x,51),(x,66),c=c)
frame(2,66,476,469,blue,'#F5F9FC')
frame(491,66,227,469,amber,'#FFFAF3')
banner(2,66,476,'A    Neural ranking with Set-MHA',blue)
banner(491,66,227,'B    Derivative ranking',amber)
box(237,119,313,32,'83 standardized features including input class',blue,9,False)
for x in [99,275,416]:arrow((239,135),(239,149),(x,149),(x,162),c=blue)
frame(14,162,170,108,blue)
txt(99,178,'Base MLP',blue,9.5,True)
for i,(xx,num) in enumerate(zip([42,78,118,156],[4,6,6,4])):
 nodes=np.linspace(212-4.4*(num-1),212+4.4*(num-1),num)
 if i:
  for ny in nodes:
   for last in prev:a.plot([old,xx],[last,ny],c='#94B9D3',lw=.43,zorder=1.1)
 a.scatter([xx]*num,nodes,s=13,c=blue,edgecolor='white',lw=.4,zorder=2)
 old,prev=xx,nodes
txt(99,254,'83 → 192 → 192 → 128',navy,9.0)
frame(196,162,158,108,purple)
txt(275,178,'Basis coefficients',purple,9.4,True)
txt(275,198,'83 → 96 → 36',navy,9.1)
matrix(211,211,128,25,trace['bank'],'PuOr',-.16,.16)
txt(275,253,r'$\tanh(\alpha)\,a(z) B / 6$',purple,10)
frame(366,162,100,108,blue)
txt(416,179,'Step sizes',blue,9.2,True)
txt(416,205,'83 → 96 → 3',navy,8.6)
txt(416,225,'Sigmoid',navy,8.7)
txt(416,248,r'$\eta_0,\ \eta_1,\ \eta_2$',blue,10.3)
arrow((99,270),(99,289),(172,289),c=blue)
arrow((275,270),(275,289),(194,289),c=purple)
sign(183,289,'+',navy)
arrow((183,299),(183,309),(85,309),(85,326),c=navy)
txt(142,318,r'$h^{(0)}$',navy,9.5)
a.plot([416,416,101],[270,303,303],c=blue,lw=.75,ls='--')
for i,x in enumerate([85,240,395]):
 down(x+16,303,326,blue)
 frame(x-67,326,134,72,blue)
 txt(x,340,'Stage '+str(i+1)+'   '+r'$h^{('+str(i+1)+r')}$',blue,9.2,True)
 spark(x-56,353,112,37,trace['states'][3+i],blue,(-2.1,2.6))
 if i<2:join(x+67,x+88,363,blue)
arrow((395,398),(395,406),(88,406),(88,416),c=blue)
down(395,398,416,blue)
frame(14,416,452,61,blue)
txt(88,433,'Periodic tokens',blue,9.1,True)
txt(88,457,'128 × 17 → 128 × 48',navy,8.45)
join(159,181,447,blue)
txt(245,433,'Self-attention',purple,9.1,True)
txt(245,457,'4 heads × 12',navy,8.8)
join(306,324,447,blue)
txt(393,433,'Gated residual',blue,9.1,True)
txt(393,457,r'$s_N=h^{(3)}+\tanh(\gamma)\,r$',navy,9.1)
down(393,477,503,blue)
txt(23,493,'Neural ranks  '+r'$r_N$',blue,9.1,True,'left')
rankstrip(23,505,434,trace['neural'],blue)
box(605,125,194,44,'Pre-chirp grid   '+r'$c_j=j/256$'+'\n128 candidate values',amber,9.1,False)
down(605,147,166,amber)
box(605,193,194,54,'Pairwise power terms\n'+r'$G_p$ and $\dot{G}_p$ for each $c_j$',amber,9.3,False)
down(605,220,240,amber)
box(605,268,194,56,'Fourth-moment derivative\n'+r"$I'=4\,\mathrm{Re}[(G*G*G*\dot G)_0]$",amber,9.1,False)
down(605,296,316,amber)
frame(508,316,194,86,amber)
txt(605,330,'Minimum neighborhoods',amber,9.0,True)
xx=np.linspace(-1,1,70)
a.plot([530,680],[358,358],ls=':',c=gray,lw=.8)
a.plot(605+74*xx,358-17*np.tanh(xx*2.3),color=amber,lw=1.5)
a.scatter([605],[358],c=amber,s=18)
txt(605,389,r"$I'_j \leq 0 \leq I'_{j+1}$",navy,9.3)
down(605,402,419,amber)
box(605,448,194,58,'Scale by median '+r"$|I'|$"+'\nAdd 0.35 outside '+r'$\mathcal{M}$',amber,9.1,False)
down(676,477,503,amber)
txt(507,493,'Physical ranks  '+r'$r_P$',amber,9.1,True,'left')
rankstrip(507,505,195,trace['physical'],amber)
down(240,522,558,blue);down(605,522,558,amber)
frame(2,558,716,161,teal,'#F3FAF8')
banner(2,558,716,'C    Equal-weight rank fusion and exact verification',teal)
txt(101,609,r'$s_F=(r_N+r_P)/2$',teal,11,True)
txt(101,632,'Rank all 128 candidates',navy,9.2)
txt(101,658,'Retain the eight',navy,9.1)
txt(101,675,'lowest scores',navy,9.1)
join(191,213,648,teal)
txt(380,605,'PAPR on the full 640-sample grid (dB)',teal,9.5,True)
for i,j in enumerate(trace['chosen']):
 x=239+40*i;cl=red if j==76 else teal
 v=trace['papr'][j];ht=v*12
 frame(x-13,682-ht,26,ht,cl,cl,.1)
 txt(x,673-ht,f'{v:.2f}',cl,8.3,j==76)
 txt(x,695,str(j),cl,8.7,True)
txt(381,710,'Candidate index in fused order',gray,8.2)
join(550,570,648,teal)
box(642,650,134,90,'Selected index\n'+r'$j=76$'+'\n'+r'$c_2=76/256$'+'\n2.8019 dB',teal,9.7,False)
save(1,f)
f,a=canvas(1.95)
left=.22
for i,(d,c) in enumerate(zip(col(read(2),'dimensions'),[blue,purple,teal,amber])):
 w=d/83*13.96
 a.add_patch(Rectangle((left,.96),w,.72,fc=c,ec='white',lw=1))
 txt(left+w/2,1.32,str(int(d)),'white',9.3,True)
 left+=w
for i,(x,c,t) in enumerate(zip([.35,4.37,7.32,12.34],[blue,purple,teal,amber],['Real and imaginary','Magnitude','Pairwise products','Class'])):
 a.scatter(x,.46,s=32,c=c,marker='s');txt(x+.22,.46,t,navy,8.6,False,'left')
save(2,f)
f,a=canvas(5.55)
txt(.1,5.25,'A   Initial scores',navy,9.7,True,'left')
txt(7.27,5.25,'B   Three serial updates',navy,9.7,True,'left')
box(.82,3.73,1.42,.94,'Input $z$\n83 values')
box(3.72,4.4,3.35,.8,'MLP   83 → 192 → 192 → 128',blue,8.1)
box(3.72,3.08,3.35,1.02,'36 learned coefficients\n× fixed basis   36 × 128',purple)
for y,c in [(4.4,blue),(3.08,purple)]:
 arrow((1.53,3.73),(1.8,3.73),(1.8,y),(2.04,y),c=c)
 arrow((5.4,y),(5.96,y),(5.96,3.73+(.23 if y>4 else -.23)),c=c)
a.add_patch(Circle((5.96,3.73),.225,ec=navy,fc='white'));txt(5.96,3.73,'+',navy,10,True)
txt(6.79,4.11,r'$h^{(0)}$');join(6.19,7.32,3.73)
for j in range(3):
 x=8.16+2.2*j
 box(x,3.73,1.67,1.18,'Stage '+str(j+1)+'\n'+r'$t='+str(j)+'$',blue)
 if j<2:join(x+.84,x+1.36,3.73)
join(13.41,14.18,3.73);txt(13.84,4.12,r'$h^{(3)}$')
a.plot([.1,14.3],[2.32,2.32],lw=.8,c='#C4D4DE')
txt(.1,1.96,'C   Inside each stage',navy,9.7,True,'left')
box(1.78,.87,3.32,1.02,'Center and scale\nThreshold the residual',blue)
box(6.01,1.36,3.91,.68,'Circular convolutions   1 → 12 → 1',teal,8.2)
box(6.01,.39,3.91,.68,'Shared basis projection',purple)
for y,c in [(.39,purple),(1.36,teal)]:
 arrow((3.45,.87),(3.71,.87),(3.71,y),(4.05,y),c=c)
 arrow((7.97,y),(8.26,y),(8.26,.87),(8.62,.87),c=c)
box(9.91,.87,2.55,1.02,'Combine and scale\nby step '+r'$\eta_t(z)$',navy,8.4)
join(11.2,11.8,.87);box(13.04,.87,2.45,1.02,'Subtract from '+r'$h^{(t)}$'+'\nto get '+r'$h^{(t+1)}$',blue,8.5)
save(3,f)
f,a=paper(494)
banner(2,1,716,'Set-MHA    /    Candidate embedding and attention projections',blue)
box(84,77,132,51,'Refined scores\n'+r'$h^{(3)}$    128 × 1',blue,9.2,False)
join(151,181,77,blue)
box(254,77,144,51,'Concatenate 16\nperiodic features',blue,9.1,False)
join(327,352,77,blue)
box(426,77,146,51,'Shared projection\n17 → 48',blue,9.2,False)
join(500,528,77,blue)
box(613,77,167,51,'Embedding  '+r'$E$'+'\n128 × 48',purple,9.2,False)
for x,s in zip([184,382,580],['Q','K','V']):
 arrow((613,103),(613,120),(x,120),(x,138),c=purple)
 box(x,154,170,31,r'$'+s+' = E W_'+s+' + b_'+s+'$',purple,9.8,False)
 down(x,170,183,purple)
frame(91,184,604,32,purple,'#F6F3FA')
txt(393,200,'Split each projection into four heads     ·     Each head uses 128 × 12 queries, keys and values',purple,9.1)
from matplotlib.colors import LogNorm
from matplotlib.ticker import NullLocator
cmap=LinearSegmentedColormap.from_list('attn',['#FAF8F0','#9BD5CD','#288E9F','#294179','#371151'])
for i in range(4):
 x=102+142*i
 down(x+57,216,234,purple)
 txt(x+57,246,'Head '+str(i+1),purple,9.2,True)
 m=a.imshow(trace['attention'][i],extent=[x,x+114,369,255],interpolation='nearest',origin='upper',aspect='auto',norm=LogNorm(1e-5,.2),cmap=cmap)
 txt(x+57,381,'Key index',gray,8.2)
 down(x+57,390,402,purple)
a.text(89,312,'Query index',fontsize=8.2,rotation=90,color=gray,va='center',ha='center')
cb=f.colorbar(m,cax=f.add_axes((.923,125/494,.013,114/494)),ticks=[.00001,.0001,.001,.01,.1])
cb.ax.yaxis.set_minor_locator(NullLocator())
txt(672,245,'Weight',gray,8.5,True)
frame(92,403,603,28,purple,'#F6F3FA')
txt(394,417,r'Join outputs $A_i V_i$    →    output projection $W_O$   (48 → 48)    →    LayerNorm    →    48 → 1',purple,9)
arrow((394,432),(394,462),(351,462),c=purple)
box(268,462,162,32,r'Gated term  $\tanh(\gamma)\,r$',teal,9.2,False)
arrow((186,462),(55,462),c=teal)
arrow((44,103),(44,450),c=blue)
sign(44,462,'+',blue)
txt(109,446,r'$h^{(3)}$ skip path',blue,8.3)
arrow((44,473),(44,488),(479,488),(479,466),(513,466),c=teal)
box(607,466,184,39,'Neural scores  '+r'$s_N$'+'   (128)',teal,9.2,False)
save(4,f)
f,a=canvas(4.18)
for x,t,w,c in [ (1.43,'Scores '+r'$-s_N/\tau$'+'\n+ Gumbel noise',2.6,blue),(5,'Eight softmax rounds\nwith remaining mass',3.34,purple),(8.8,'Clip soft mask\nto [0, 1]',2.68,teal),(12.71,'Set, energy and\ndiversity terms',3.07,teal)]:
 box(x,3.25,w,1.12,t,c)
for i,j in [(2.74,3.32),(6.68,7.45),(10.15,11.16)]:join(i,j,3.25)
txt(.14,2.05,'Training objective',navy,9.4,True,'left')
for i,(lab,coeff) in enumerate(zip(['Regression','Ranking','Set overlap','Energy','Diversity'],col(read(5),1))):
 c=[blue,blue,teal,teal,teal][i]
 box(1.45+i*2.87,1.12,2.64,.93,lab+'\n'+r'$\times$ '+f'{coeff:.2f}',c)
txt(7.18,.24,'Temperature drops from 0.60 to 0.18 over epochs 1–12. Hard selection at inference uses no noise.',gray,8.6)
save(5,f)
x=np.arange(128)
def candidate(a,id):
 a.axvline(id,c=red,lw=.95,ls='--');a.set(xlim=(-1,128),xticks=[0,16,32,48,64,80,96,112,127])
def series(a,y,o,idx,i):
 candidate(a,o)
 a.plot(x,y,lw=1.25,c=gray)
 a.scatter(x[idx],y[idx],s=30,c=pal[i],marker=marks[i],zorder=4,edgecolors='white',lw=.5)
 a.scatter([o],[y[o]],marker='*',s=89,c=red,edgecolors='white',lw=.45,zorder=5)
 a.set_ylabel('PAPR (dB)');a.set_ylim(y.min()-.55,y.max()+.4)
f,ax=plot(3.36,2,sharex=True)
r=read(6); y=col(r,1);score=col(r,3);idx=col(r,4)>0;o=y.argmin()
assert o==90 and not idx[90] and idx[91]
series(ax[0],y,o,idx,1)
title(ax[0],'A   Full PAPR and the eight derivative selections')
ax[0].text(93,7.6,'Minimum at 90',color=red)
candidate(ax[1],o);ax[1].plot(x,score,c=amber,lw=1.2);ax[1].scatter(x[idx],score[idx],s=29,marker='^',c=amber,edgecolors='white',lw=.6,zorder=5)
ax[1].set(ylim=(-.08,1.08),ylabel='Scaled score',xlabel='Pre-chirp index  $j$')
ax[1].annotate('91 retained',(91,score[91]),(99,.57),color=amber,arrowprops=dict(arrowstyle='->',color=amber,lw=.9))
title(ax[1],'B   Derivative score after min–max scaling')
save(6,f)
r=read(7); y=col(r,1);o=y.argmin();z=np.stack([col(r,i) for i in [2,3,4]])
assert o==76 and (z[:,o]==[9,21,15]).all()
f,a=plot(1.77)
cmap=LinearSegmentedColormap.from_list('rank',['#103A62','#3A88B1','#B8DCEA','#F2F7FA'])
hm=a.pcolormesh(np.arange(129)-.5,np.arange(4)-.5,z,cmap=cmap,vmin=0,vmax=127,shading='flat')
a.invert_yaxis();a.grid(False);a.set(yticks=[0,1,2],yticklabels=['Neural','Derivative','Average'],xlabel='Pre-chirp index  $j$',xticks=[0,16,32,48,64,80,96,112,127])
a.add_patch(Rectangle((74.95,-.5),2.1,3,fill=False,ec=red,lw=1.25))
title(a,'Full rankings and their mean')
a.text(76,-.76,'Oracle 76',color=red,ha='center',fontsize=9)
cb=f.colorbar(hm,ax=a,aspect=12,pad=.02,ticks=[0,64,127]);cb.set_label('Rank value')
save(7,f)
f,ax=plot(4.33,3,sharex=True)
for i,a in enumerate(ax):
 idx=col(r,i+5)>0
 assert idx.sum()==8 and idx[76]==(i==2)
 series(a,y,o,idx,i)
 title(a,['A   Neural selection','B   Derivative selection','C   Rank fusion'][i])
 a.text(.99,1.06,['Rank 9   ·   missed','Rank 21   ·   missed','Mean rank 15   ·   sixth place'][i],transform=a.transAxes,ha='right',color=pal[i],fontsize=8.5,va='bottom')
ax[-1].set_xlabel('Pre-chirp index  $j$')
save(8,f)
f,ax=plot(4.0,2,2,sharex=True)
r=read(9);w=col(r,0)
for i,(a,j,t) in enumerate(zip(ax.flat,[2,5,6,-1],['A   Pooled tail PAPR (dB)','B   Hit rate (%)','C   Mean regret (dB)','D   Composite loss'])):
 v=col(r,j)*(100 if j==5 else 1)
 a.axvline(.5,color=red,lw=.9,ls='--')
 a.plot(w,v,c=teal,lw=1.35,marker='o',ms=3.3,mec='white',mew=.4)
 a.scatter(.5,v[10],color=red,s=25,zorder=4);title(a,t)
 a.set(xticks=[0,.25,.5,.75,1],xlim=(-.025,1.025));a.margins(y=.13)
 if i>1:a.set_xlabel(r'Neural weight  $\lambda$')
 if i==3:a.text(.54,.23,'0.01627',color=red,fontsize=8.6)
save(9,f)
f,(a,b)=plot(2.67,1,2,width_ratios=[1.22,1])
title(a,'A   Oracle coverage by branch')
title(b,'B   Recovery after a joint miss')
v=col(read(10),1)[:4];rc=read('recovery');pct=100*col(rc,1)/col(rc,0)
a.bar(range(4),v/750,color=[teal,blue,amber,'#91A4B2'],width=.67)
a.set(xticks=range(4),xticklabels=['Both','Neural\nonly','Derivative\nonly','Neither'],ylabel='Test blocks (%)',ylim=(0,72))
for i,y in enumerate(v):a.text(i,y/750+1,f'{y/750:.2f}%\n{int(y):,}',va='bottom',ha='center',fontsize=8)
b.bar(range(3),pct,color='#58A99B',width=.62)
b.set(xticks=range(3),xticklabels=['Gaussian','64-QAM','128-QAM'],ylabel='Recovered (%)',ylim=(0,32))
for i,y in enumerate(pct):b.text(i,28,f'{y:.2f}%',ha='center',fontsize=8.2)
b.axhline(100*1851/7374,c=navy,lw=1,ls='--');b.text(1.0,4,'Overall   25.10%',ha='center',color=navy,fontsize=8.2,bbox=dict(fc='white',ec='none',pad=2))
save(10,f)
f,a=plot(3.23)
r=read('ccdf');q=col(r,0)
for i,k in enumerate(['neural','derivative','fusion','oracle','moment']):
 v=col(r,k)
 a.semilogy(q,np.where(v>0,v,np.nan),c=pal[i],ls=sty[i],lw=1.8 if i!=3 else 1.25,label=names[i])
assert np.array_equal(col(r,'peak32'),col(r,'oracle'))
a.set(xlim=(3,4.52),ylim=(.0001,1.03),xlabel='Selected PAPR threshold (dB)',ylabel='Exceedance probability')
a.axhline(.001,c=gray,ls=(0,(2,3)),lw=.8)
a.legend(loc='lower left',ncol=1,handlelength=3.2,frameon=True,edgecolor='none',facecolor='white',framealpha=1)
title(a,'Empirical complementary cumulative distribution')
save(11,f)
f,a=plot(2.95)
cdf=read('regret_cdf')
for i in range(3):
 xx=col(cdf,0);yy=col(cdf,i+1)
 a.plot(xx,yy,color=pal[i],ls=sty[i],label=names[i]+f'  ({100*yy[0]:.2f}% at zero)')
 a.scatter([0],[yy[0]],s=27,c=pal[i],marker=marks[i],clip_on=False,zorder=4)
a.set(xlabel='Excess PAPR relative to exhaustive search (dB)',ylabel='Cumulative probability',ylim=(.65,1.01),xlim=(0,.5))
a.legend(loc='lower right',handlelength=3.2,frameon=True,edgecolor='none',facecolor='white',framealpha=1);title(a,'Empirical distribution of blockwise regret')
save(12,f)
f,ax=plot(2.65,1,2)
for j,i,lab,c in [(0,4,'Training',blue),(0,5,'Validation',amber),(1,6,'Validation',teal)]:
 y=np.stack([col(t,i) for t in by(read(13),0)])*(100 if j else 1)
 u=y.mean(0);sd=y.std(0,ddof=1);ep=np.arange(1,26)
 ax[j].fill_between(ep,u-sd,u+sd,color=c,alpha=.24);ax[j].plot(ep,u,label=lab,c=c,ls='--' if i==5 else '-')
 ax[j].set(xticks=[1,5,10,15,20,25],xlabel='Epoch',xlim=(1,25))
 if i==6:ax[j].text(24.9,58,f'{u[-1]:.2f}% at epoch 25',color=teal,ha='right',fontsize=8.3)
title(ax[0],'A   Training and validation loss');title(ax[1],'B   Neural validation hit rate (%)')
ax[0].legend();save(13,f)
r=by(read(14),'method');seeds=np.arange(8192,8197)
def seedplot(a,idx):
 for i,t in enumerate(r[:4 if idx==7 else 3]):line(a,seeds,col(t,idx)*(100 if idx==10 else 1),i)
 a.set_xticks(seeds,[str(v) for v in seeds]);a.set_xlabel('Seed')
f,a=plot(2.76);seedplot(a,7);a.set_ylabel('Tail PAPR (dB)');key(f,4);save(14,f)
f,ax=plot(2.75,1,2)
for j,t in enumerate(['A   Hit rate (%)','B   Mean regret (dB)']):seedplot(ax[j],10+j);title(ax[j],t)
key(f);save(15,f)
f,ax=plot(2.88,1,3)
for j,(a,t) in enumerate(zip(ax,['A   Tail PAPR (dB)','B   Hit rate (%)','C   Mean regret (dB)'])):
 title(a,t)
 for i,r in enumerate(by(read(16),0)[:3]):
  k=[4,10,12][j];scale=100 if j==1 else 1
  a.errorbar(np.arange(3)+(i-1)*.19,col(r,k)*scale,yerr=col(r,k+1)*scale,ls='',marker=marks[i],ms=4.8,c=pal[i],capsize=2,lw=1.2)
 a.set(xticks=range(3),xticklabels=['Gauss.','64-QAM','128-QAM'],xlim=(-.5,2.5));a.tick_params(axis='x',labelsize=7.5)
key(f);save(16,f)
f,ax=plot(2.96,1,2,width_ratios=[1,1.2])
r=read(17)
a,b=ax; title(a,'A   Measured latency and tail PAPR');title(b,'B   Time by component (ms per block)')
ms=col(r,10)
tail=[float(next(t for t in read('overall') if t['method']==method and int(t['k'])==8)['tail']) for method in ('neural','derivative','fusion')]
assert np.allclose(tail,[4.1673,4.0937,4.0498],atol=.00005)
for i,j in enumerate(range(3)):
 a.scatter(ms[i],tail[j],s=47,c=pal[i],marker=marks[i],zorder=4)
 a.annotate(names[i]+'\n'+f'{int(col(r,3)[i]):,}'+' parameters',(ms[i],tail[j]),xytext=[(9,-11),(-8,4),(-8,1)][i],textcoords='offset points',color=pal[i],fontsize=8.0,ha='left' if i==0 else 'right')
a.set(xlim=(.088,.572),ylim=(4.03,4.19),xlabel='Time (ms per block)',ylabel='Tail PAPR (dB)')
bb=np.zeros(3)
for i,c,lab in [(4,blue,'Scoring'),(6,amber,'Sort'),(8,teal,'Recheck')]:
 b.barh([2,1,0],col(r,i),left=bb,height=.47,color=c,label=lab)
 bb+=col(r,i)
b.set(yticks=[2,1,0],yticklabels=names[:3],xlim=(0,.69),ylim=(-.8,2.45));b.legend(ncol=3,loc='lower left',handlelength=1,columnspacing=.9,fontsize=7.8,borderpad=.2)
for i,s in enumerate(ms):b.text(s+.016,2-i,f'{s:.4f}',va='center',fontsize=8.2)
save(17,f)
f,ax=plot(3.27,1,3)
r=by(read(18),0)
for i,(a,t) in enumerate(zip(ax,['A   Tail PAPR (dB)','B   Oracle hit rate (%)','C   Mean regret (dB)'])):
 title(a,t);a.axvline(3,lw=1,color=red,ls=':')
 for j,v in enumerate(r):
  y=col(v,i+2)*(100 if i==1 else 1)
  line(a,np.arange(8),y,j)
 a.set(xticks=range(8),xticklabels=[1,2,4,8,16,32,64,128],xlabel='Shortlist size  $K$')
 a.tick_params(axis='x',labelsize=7.6)
key(f);save(18,f)
r=read('certificates')
f,ax=plot(3.04,1,2)
for i,g in enumerate(by(r,'Q')):
 v=np.array([[col(t,key).sum()/750 for key in ['cert','hits']] for t in by(g,'K')])
 for j,a in enumerate(ax):
  line(a,np.arange(4),v[:,j],i)
  a.set(xticks=range(4),xticklabels=[1,2,4,8],ylim=(10,104),xlabel='Full evaluations  $K$')
  title(a,['A   Decisions certified (%)','B   Oracle hits (%)'][j])
f.legend(handles=[Line2D([],[],color=pal[i],ls=sty[i],marker=marks[i],label=f'$Q={q}$',ms=4) for i,q in enumerate([16,32,64])],loc='outside lower center',ncol=3)
save(19,f)
r=read('stress')
f,ax=plot(2.96,1,2)
for a,k,t in zip(ax,['cert','optimal'],['A   Certified decisions (%)','B   Optimal selections (%)']):
 z=col(r,k).reshape(4,3)/10.24
 a.grid(False);a.pcolormesh(z,cmap=cmap.reversed(),vmin=0,vmax=100,lw=2,edgecolor='white')
 a.set(xticks=np.arange(3)+.5,xticklabels=[32,64,128],yticks=np.arange(4)+.5,yticklabels=[8,16,32,64],xlabel='Preliminary samples  $Q$',ylabel='Active tones')
 a.invert_yaxis();title(a,t)
 for (i,j),v in np.ndenumerate(z):a.text(j+.5,i+.5,f'{v:.1f}',ha='center',va='center',color='white' if v>=61 else navy,weight='bold',fontsize=9)
save(20,f)
