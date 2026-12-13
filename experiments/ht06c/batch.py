import sys
from experiment import run,write
seqs={'L':[[1,1],[2,1],[3,1]],'stair':[[1,1,1],[2,1,1],[3,2,1]],'U':[[1,1,1],[2,1,2],[3,1,3]]}
n=int(sys.argv[1]); rows=[];tim=[]
for name,seq in seqs.items():
 if len(sys.argv)>2 and name!=sys.argv[2]:continue
 for dt in ([float(sys.argv[3])] if len(sys.argv)>3 else [.025,.0125]):
  for k,q,c in [(0,False,False),(1,False,False),(3,True,False),(3,True,True)]:
   r,s=run(name,seq,n,dt,k,q,c);rows+=r;tim.append(s);print(name,n,dt,k,q,c,'seconds',round(s['total'],3),'final effectivity',round(r[-1]['bound']/r[-1]['error'],3),flush=True)
tag=(sys.argv[2] if len(sys.argv)>2 else "all")+("_"+sys.argv[3] if len(sys.argv)>3 else "");write(f"results_{n}_{tag}.csv",rows);write(f"timing_{n}_{tag}.csv",tim)
