import sys,pandas as pd,numpy as np
D=pd.read_csv(sys.argv[1] if len(sys.argv)>1 else 'all_results.csv'); T=pd.read_csv(sys.argv[2] if len(sys.argv)>2 else 'all_timings.csv'); keys=['case','n','dt']; baseline=T[T.cycles==0].set_index(keys).total
for (c,q,p),g in D.groupby(['cycles','quadratic','completion']):
    a=g.bound/g.error; tm=T[(T.cycles==c)&(T.completion==p)].set_index(keys).total/baseline
    print(dict(cycles=c,quadratic=q,completion=p,rows=len(g),violations=int(sum(g.bound+1e-10<g.error)),median_effectivity=a.median(),maximum_effectivity=a.max(),median_paired_reduction=(1-g.bound/g.base).median(),median_runtime_ratio=tm.median()))
