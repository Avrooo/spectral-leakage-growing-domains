from pathlib import Path
import pandas as pd,numpy as np
p=Path(__file__).resolve().parent
archives=p.parent
b=pd.read_csv(archives/'ht06b/ablation.csv'); c=pd.read_csv(archives/'ht06c/all_results.csv'); t=pd.read_csv(archives/'ht06c/all_timings.csv'); s=pd.read_csv(archives/'ht04/single_comparison.csv'); g=pd.read_csv(archives/'ht04/results.csv')
keys=['case','n','dt','event','step']; assert len(b)==324 and len(c)==1296
rows=[]
for name,col in [('HT05','original'),('HT06B','optimized')]:
 a=b[col]/b.error;rows.append(dict(method=name,rows=len(b),median_effectivity=a.median(),max_effectivity=a.max(),violations=int((b[col]+1e-10<b.error).sum())))
for mode,x in c.groupby(['cycles','quadratic','completion']):
 a=x.bound/x.error; ts=t[(t.cycles==mode[0])&(t.quadratic==mode[1])&(t.completion==mode[2])];rows.append(dict(method=str(mode),rows=len(x),median_effectivity=a.median(),max_effectivity=a.max(),violations=int((x.bound+1e-10<x.error).sum()),aggregate_seconds=ts.total.sum(),remainder_violations=int((x.remainder+1e-10<x.corrected_error).sum()),lower_violations=int((x.lower>x.error+1e-10).sum())))
 z=x.merge(b,on=keys);print(mode,'base agreement',np.max(np.abs(z.base-z.optimized)), 'error agreement',np.max(np.abs(z.error_x-z.error_y)))
print(pd.DataFrame(rows).to_string(index=False));pd.DataFrame(rows).to_csv(p/'audit_summary.csv',index=False)
for r,x in s.groupby('r'): print('spectral',r,len(x), 'upper/lower ref med/max', (x.upper/x.reflo).median(),(x.upper/x.reflo).max(), 'overlap failure', ((x.upper+1e-10<x.reflo)|(x.low>x.refhi+1e-10)).sum())
x=g[g.test=='growth'];print('growth',len(x),'overlap failures',((x.upper+1e-10<x.reflo)|(x.low>x.refhi+1e-10)).sum())
