import pandas as pd,numpy as np,matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as p
from pathlib import Path
P=Path(__file__).parent; p.rcParams.update({'font.size':9,'font.family':'serif','axes.labelsize':9,'legend.fontsize':8,'pdf.fonttype':42,'axes.spines.top':False,'axes.spines.right':False})
def read(n):return pd.read_csv(P/'data'/f'{n}.csv')
def save(n):p.tight_layout();p.savefig(P/'figures'/f'{n}.pdf',bbox_inches='tight');p.close()
a=read('operator_enclosure');print('operator',a.shape,a[['L','Lnew','old_rank','new_rank','t']].drop_duplicates().shape);print(a.groupby('new_rank').apply(lambda x:(x.upper/x.global_bound).median()).to_string())
# fixed old rank and expansion; exact enclosures as a function of elapsed time
b=a[(a.L==.5)&(a.Lnew==.75)&(a.old_rank==4)];p.figure(figsize=(5.7,3.15))
for rank,g in b.groupby('new_rank'):
 g=g.sort_values('t');p.loglog(g.t,g.upper,'o-',ms=3,label=f'{rank} modes');
g=b[b.new_rank==b.new_rank.max()].sort_values('t');p.loglog(g.t,g.reference_lower,'k--',label='Reference lower');p.loglog(g.t,g.global_bound,':',color='0.35',label='Global contraction');p.xlabel('Elapsed time');p.ylabel('Upper contraction factor');p.legend(ncol=2);p.grid(alpha=.15,which='both');save('operator')
# reconstructed bounds for worst mesh and finer mesh across modes
p.figure(figsize=(5.7,3.2));
for name,label in [('approx','Cluster residual'),('individual','Separated residual'),('reconstructed','Elliptic reconstruction')]:
 d=read(name);g=d.groupby('rank').apply(lambda x:(x.besthi/x.reflo).median());p.semilogy(g.index,g,'o-',label=label);print(name,(d[d['rank']==16].besthi/d[d['rank']==16].reflo).agg(['median','max']).to_dict())
p.axhline(1,color='k',ls=':',lw=.8);p.xlabel('Retained new modes');p.ylabel('Median upper bound / reference lower');p.xticks([2,4,8,16]);p.legend();p.grid(alpha=.15);save('approx')
# effectivity at nodes, all modes
l=read('leakage');t=read('tensor2d');h=read('heterogeneous');b=read('baseline');r=read('irregular_startup');s=read('all_results');
for rank,g in l.groupby('modes'):print('1d',rank,(g.bound/g.error).agg(['median','max']).to_dict(), 'post', (g[g.event>0].bound/g[g.event>0].error).median())
for rank,g in t.groupby('modes_per_axis'):print('2d',rank,(g.bound/g.error).agg(['median','max']).to_dict())
print('scalar1d', (h.support/h.error).agg(['median','max']).to_dict());print('baseline',[(c,(b[c]/b.error).median(),(b[c]/b.error).max()) for c in ['elliptic_endpoint','sutton_interval_sup']]);print('scalar2d',[(c,(t[t.modes_per_axis==16][c]/t[t.modes_per_axis==16].error).median()) for c in ['scalar','semigroup']]);print('hot',[(c,(r[c]/r.reference_error).median()) for c in ['scalar','retained']]);print('smooth',s.groupby(['cycles','completion']).apply(lambda x:(x.bound/x.error).median()).to_string());
# boxplots use log axes, both dimensions separately
p.figure(figsize=(6.3,3.2));ax=p.gca();data=[h.support/h.error]+[g.bound/g.error for _,g in l.groupby('modes')];ax.boxplot(data,labels=['Scalar','4','8','16','32'],showfliers=False,whis=(5,95));ax.set_yscale('log');ax.set_xlabel('Resolved modes (1D)');ax.set_ylabel('Effectivity');ax.axhline(1,ls=':',color='k');ax.grid(alpha=.2,axis='y');save('effectivity1d')
p.figure(figsize=(5.7,3.2));ax=p.gca();data=[t[t.modes_per_axis==16].scalar/t[t.modes_per_axis==16].error]+[g.bound/g.error for _,g in t.groupby('modes_per_axis')];ax.boxplot(data,labels=['Scalar','16','64','256'],showfliers=False,whis=(5,95));ax.set_yscale('log');ax.set_xlabel('Resolved modes (2D)');ax.set_ylabel('Effectivity');ax.axhline(1,ls=':',color='k');ax.grid(alpha=.2,axis='y');save('effectivity2d')
# matched 1d hot heterogeneous temporal curves
sel=l[(l.capacity=='(1, 3, 0.5)')&(l.n==16)&(l.dt==.0025)&(l.modes==32)].copy();sel['time']=.04*sel.event+(sel.step+1)*sel.dt;hs=h[(h.capacity=='(1, 3, 0.5)')&(h.n==16)&(h.dt==.0025)].copy();hs['time']=.04*hs.event+(hs.step+1)*hs.dt
p.figure(figsize=(5.7,3.15));p.semilogy(sel.time,sel.error,'k-',label='Reference error');p.semilogy(hs.time,hs.support,'--',label='Scalar');p.semilogy(sel.time,sel.baseline,':',label='Spectral, global history');p.semilogy(sel.time,sel.bound,'-',label='Spectral leakage');
for v in [.04,.08]:p.axvline(v,color='.6',lw=.8)
p.xlabel('Time');p.ylabel('Weighted temperature error / bound');p.legend();p.grid(alpha=.15);save('history')
# irregular geometry and comparison plot
p.figure(figsize=(5.7,3.15));ax=p.gca();data=[];labels=[]
for c,g in r.groupby('case',sort=False):data.extend([g.scalar/g.reference_error,g.retained/g.reference_error]);labels.extend([c+' S',c+' R'])
ax.boxplot(data,labels=labels,showfliers=False,whis=(5,95));ax.set_yscale('log');ax.set_ylabel('Effectivity vs refined FEM');ax.grid(alpha=.15,axis='y');save('irregular')
# schematic geometry from exact cell lists
from matplotlib.patches import Rectangle
seqs={'L':[[1,1],[2,1],[3,1]],'Stair':[[1,1,1],[2,1,1],[3,2,1]],'U':[[1,1,1],[2,1,2],[3,1,3]]};fig,axs=p.subplots(1,3,figsize=(6.0,2.2));
for ax,(name,seq) in zip(axs,seqs.items()):
 for i,ht in enumerate(seq[-1]):
  for j in range(ht):
   k=next(k for k,x in enumerate(seq) if j<x[i]);ax.add_patch(Rectangle((i,j),1,1,facecolor=['.85','.6','.3'][k],edgecolor='k',lw=.6));
 ax.set_aspect('equal');ax.set(xlim=(0,3.1),ylim=(0,3.1),title=name);ax.set_xticks([]);ax.set_yticks([]);[sp.set_visible(False) for sp in ax.spines.values()]
save('geometry')
