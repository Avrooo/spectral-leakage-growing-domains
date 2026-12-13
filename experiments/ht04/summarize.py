from pathlib import Path
import numpy as np,pandas as pd
p=Path(__file__).parent
x=pd.read_csv(p/'results.csv');s=x[x.test=='single'].merge(pd.read_csv(p/'flux_results.csv'),on=['n','case','method']);s['fluxbound']=np.minimum(s.naive,s.flux_neg/np.sqrt(2*np.e*s.t));s.to_csv(p/'single_comparison.csv',index=False)
print(s.groupby('r').effectivity.agg(['median','max']))
print(x.query("test=='growth' and j==16")[['method','r','upper','reflo','refhi']])
print(pd.read_csv(p/'timing.csv').speedup.describe())
