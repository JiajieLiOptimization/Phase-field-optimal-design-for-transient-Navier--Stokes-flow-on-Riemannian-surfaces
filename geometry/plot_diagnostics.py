"""Plot exported accepted histories and actual saved phase bounds."""
from pathlib import Path
import json,csv
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import LogLocator,LogFormatterMathtext,MaxNLocator
ROOT=Path(__file__).resolve().parent
OUT=ROOT/'figures';OUT.mkdir(exist_ok=True)
plt.rcParams.update({'font.family':'DejaVu Serif','font.size':12,'axes.titlesize':14,'axes.labelsize':13,'xtick.labelsize':11,'ytick.labelsize':11,'legend.fontsize':10.5,'font.weight':'normal','axes.titleweight':'normal','axes.labelweight':'normal','mathtext.fontset':'dejavuserif'})
colors=['#2166ac','#d95f02','#13854b'];lines=['-','--','-.'];markers=['o','s','^']

cases=json.loads((ROOT/'cases.json').read_text());data=[]
for c in cases:
 base=ROOT/f'opt_{c["tag"]}'/c['prefix']
 rows=np.genfromtxt(str(base)+'_history.csv',delimiter=',',names=True)
 sm=dict(line.split() for line in Path(str(base)+'_summary.txt').read_text().splitlines())
 assert sm['converged']=='1' and int(rows['iteration'][-1])==int(sm['iterations'])
 initial=np.genfromtxt(str(base)+'_initial_nodes.csv',delimiter=',',names=True)
 area=initial['mass'].sum()
 error=np.abs(rows['volume']*area-1.52)/1.52
 error[0]=abs(np.dot(initial['mass'],initial['phi'])-1.52)/1.52
 snapshots={0:'initial',13:'intermediate',int(sm['iterations']):'final'}
 for path in base.parent.glob(base.name+'_k*_nodes.csv'):
  key=path.name[len(base.name)+1:].split('_')[0]
  snapshots[int(key[1:])]=key
 bounds={}
 for iteration,stage in snapshots.items():
  phase=np.genfromtxt(f'{base}_{stage}_nodes.csv',delimiter=',',names=True)['phi']
  bounds[iteration]=(phase.min(),phase.max())
 data.append(dict(case=c,k=rows['iteration'],error=error,res=rows['stationarity'],bounds=bounds,reference=float(sm['verified_stationarity'])))
 print(c['beta'],error.max(),bounds)
def figure(title,ylabel):
 fig,ax=plt.subplots(figsize=(3.4,3.4));fig.subplots_adjust(left=.235,right=.965,bottom=.205,top=.89)
 ax.set_title(title,pad=7);ax.set_xlabel('Optimization iteration',labelpad=4);ax.set_ylabel(ylabel,labelpad=4)
 ax.grid(True,alpha=.17,lw=.65);ax.xaxis.set_major_locator(MaxNLocator(4,integer=True));ax.tick_params(direction='out',length=3,width=.7)
 return fig,ax
names=['phase_bounds_three_betas.png','fluid_area_error_three_betas.png','stationarity_three_betas.png']
f,ax=figure('Phase-field bounds',r'$\min\phi_h,\ \max\phi_h$')
for i,d in enumerate(data):
 items=sorted(d['bounds'].items());kk=np.array([a for a,b in items]);lo=np.array([b[0] for a,b in items]);hi=np.array([b[1] for a,b in items]);label=rf'$\beta={d["case"]["beta"]:g}$'
 # Different marker sampling keeps coincident bounds identifiable without offsetting values.
 ax.plot(kk,hi,color=colors[i],ls=lines[i],lw=1.65,marker=markers[i],mfc='none',ms=4,markevery=(i,3),label=label)
 ax.plot(kk,lo,color=colors[i],ls=lines[i],lw=1.65,marker=markers[i],mfc='none',ms=4,markevery=(i,3))
ax.set_ylim(-.065,1.085);ax.set_yticks([0,.25,.5,.75,1]);ax.legend(loc='center right',handlelength=2.1,borderpad=.35,labelspacing=.3)
ax.text(.98,.80,'Maximum',ha='right',transform=ax.transAxes,fontsize=10,color='#444');ax.text(.98,.12,'Minimum',ha='right',transform=ax.transAxes,fontsize=10,color='#444')
f.savefig(OUT/names[0],dpi=400);plt.close(f)
f,ax=figure('Fluid-area error','Relative area error')
for i,d in enumerate(data):
 y=d['error'].copy();y[y==0]=np.nan
 ax.plot(d['k'],y,color=colors[i],ls=lines[i],lw=1.35,marker=markers[i],mfc='white',ms=3,markevery=11,label=rf'$\beta={d["case"]["beta"]:g}$')
ax.set_yscale('log');ax.set_ylim(1e-16,1e-13);ax.yaxis.set_major_locator(LogLocator(base=10));ax.yaxis.set_major_formatter(LogFormatterMathtext());ax.legend(loc='upper right',borderpad=.3,labelspacing=.25,handlelength=1.7)
f.savefig(OUT/names[1],dpi=400);plt.close(f)
f,ax=figure('Stationarity residual','Residual')
for i,d in enumerate(data):
 ok=d['res']>0
 ax.plot(d['k'][ok],d['res'][ok],color=colors[i],ls=lines[i],lw=1.7,marker=markers[i],mfc='white',ms=3.4,markevery=11,label=rf'$\beta={d["case"]["beta"]:g}$')
 ax.plot(d['k'][-1],d['reference'],marker='D',color=colors[i],ms=5,mec='white',mew=.5,zorder=5)
ax.set_yscale('log');ax.set_ylim(7e-8,10**np.ceil(np.log10(max(d['res'].max() for d in data))));ax.axhline(1e-6,color='.35',ls=':',lw=1.4);ax.text(.98,1.2e-6,r'$10^{-6}$',transform=ax.get_yaxis_transform(),ha='right',va='bottom',fontsize=10,color='.3');ax.legend(loc='upper right',borderpad=.3,labelspacing=.25,handlelength=1.7)
f.savefig(OUT/names[2],dpi=400);plt.close(f)
