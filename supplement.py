"""Render the supplementary nested-search figure from results/nested.csv."""
import csv
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

root=Path(__file__).resolve().parent
with (root/'results/nested.csv').open(encoding='utf-8-sig') as f:
    records={r['allocation']:r for r in csv.DictReader(f) if r['seed']=='710204'}
names=['comb9_mapped','comb9_direct','sparse8','low32','all64']
labels=['Stride 9, mapped','Stride 9, direct','Irregular 8','Adjacent 32','Adjacent 64']
colors=['#007064','#2B60A3','#B44B21','#75418C','#414E5A']
plt.rcParams.update({'font.size':9,'font.family':'DejaVu Sans','font.weight':'normal',
    'axes.titleweight':'bold','axes.titlesize':9.8,'axes.labelsize':9,'axes.spines.top':False,
    'axes.spines.right':False,'axes.edgecolor':'#A0B0BC','text.color':'#142F44',
    'xtick.color':'#304B5D','ytick.color':'#304B5D','axes.labelcolor':'#304B5D',
    'grid.color':'#D9E1E6','axes.axisbelow':True,'pdf.fonttype':42})
fig,(ax,bx)=plt.subplots(1,2,figsize=(7.18,2.92),gridspec_kw={'width_ratios':[1,1.45]},layout='constrained')
for i,name in enumerate(names):
    row=records[name]
    y=[float(row['after'+str(q)]) for q in (16,32,64,128)]
    ax.plot(np.arange(4)+0.026*(i-2),y,linestyle=['-','--',':','-.','--'][i],c=colors[i],marker=['o','s','D','^','x'][i],
            ms=[4.5,4.5,5,5,6][i],lw=1.45,markerfacecolor='white' if i else colors[i],zorder=6-i)
    val=float(row['outputs'])
    bx.barh(i,val/1000,color=colors[i],height=.49)
    inside=val>55000
    bx.text(val/1000+(-1.8 if inside else 1.6),i,f'{val:,.0f}',fontsize=8.5,
            color='white' if inside else '#142F44',ha='right' if inside else 'left',va='center')
    bx.plot([-3.5],[i],color=colors[i],marker=['o','s','D','^','x'][i],ms=4.5,
            markerfacecolor='white' if i else colors[i],clip_on=False)
ax.set_yscale('log',base=2)
ax.set_ylim(.88,177)
ax.set_xticks(range(4),['16','32','64','128'])
ax.set_yticks([1,2,4,8,16,32,64,128], [str(i) for i in [1,2,4,8,16,32,64,128]])
ax.grid(axis='y',linewidth=.6)
ax.set_xlabel('Samples per surviving candidate')
ax.set_ylabel('Mean candidates retained')
ax.set_title('A   Candidates after pruning',loc='left',pad=10)
bx.set_yticks(range(5),labels)
for tick,c in zip(bx.get_yticklabels(),colors):
    tick.set_color(c)
bx.set_xlim(-6.5,90)
bx.set_xticks([0,20,40,60,80])
bx.grid(axis='x',linewidth=.6)
bx.set_ylim(4.5,-.72)
bx.set_title('B   Total transform outputs',loc='left',pad=10)
bx.set_xlabel('Outputs per block (thousands)')
bx.axvline(81.92,ls='--',lw=1,color='#536D7D')
bx.text(80,-.62,'Exhaustive',ha='right',va='top',fontsize=7.8,color='#3B5264')
for folder,ext in [('source','pdf'),('preview','png')]:
    (root/folder).mkdir(exist_ok=True)
    fig.savefig(root/folder/('S01.'+ext),dpi=190,bbox_inches='tight',pad_inches=.055)
plt.close(fig)
