"""Export a polyhedral graph and mesh-only quadratic normal recovery."""
from pathlib import Path
import argparse,sys,json
import numpy as np
ROOT=Path(__file__).resolve().parent
from mesh_io import readmesh
p=argparse.ArgumentParser();p.add_argument('mesh');p.add_argument('beta',type=float);p.add_argument('output');a=p.parse_args()
m=readmesh(a.mesh);xy=m['Vertices'][:,:2];tri=m['Triangles'][:,:3].astype(int)-1
# Analytic formula is used ONLY to place the geometry vertices.
height=1.35*a.beta*(np.sqrt(1+.9*xy[:,0]**2-.64*xy[:,1]**2)-1)
xyz=np.c_[xy,height];adj=[set() for i in xy]
for t in tri:
 for i in t:adj[i].update(t)
grad=np.zeros_like(xy);conds=[]
for i in range(len(xy)):
 ids=set(adj[i])
 for j in list(ids):ids.update(adj[j])
 if len(ids)<12:
  for j in list(ids):ids.update(adj[j])
 ids=np.array(sorted(ids));d=xy[ids]-xy[i];scale=np.max(np.linalg.norm(d,axis=1));d/=scale
 A=np.c_[np.ones(len(d)),d[:,0],d[:,1],d[:,0]**2,d[:,0]*d[:,1],d[:,1]**2]
 w=1/np.maximum(np.linalg.norm(d,axis=1),.3)
 c,_,rank,sv=np.linalg.lstsq(A*w[:,None],(height[ids]-height[i])*w,rcond=None)
 assert rank==6
 grad[i]=c[1:3]/scale;conds.append(sv[0]/sv[-1])
edges=np.stack([xyz[tri[:,1]]-xyz[tri[:,0]],xyz[tri[:,2]]-xyz[tri[:,0]],xyz[tri[:,2]]-xyz[tri[:,1]]],axis=1)
h=np.linalg.norm(edges,axis=2).max(axis=1);cent=xy[tri].mean(axis=1)
out=Path(a.output)
with out.open('w') as f:
 f.write(f'{len(xy)} {len(tri)}\n');np.savetxt(f,np.c_[xy,height,grad],fmt='%.17g');np.savetxt(f,np.c_[cent,h],fmt='%.17g')
cross=np.cross(edges[:,0],edges[:,1]);area=.5*np.linalg.norm(cross,axis=1).sum()
info=dict(beta=a.beta,vertices=len(xy),triangles=len(tri),area=float(area),h_max=float(h.max()),h_median=float(np.median(h)),recovery_max_condition=float(max(conds)))
out.with_suffix('.json').write_text(json.dumps(info,indent=2));print(info)
