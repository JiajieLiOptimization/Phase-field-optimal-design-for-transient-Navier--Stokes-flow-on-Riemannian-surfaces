from pathlib import Path
import sys,json
import numpy as np
ROOT=Path(__file__).resolve().parent
from geometry import radius
old=ROOT/'input_coarse.npz'
data=np.load(old);cfg=json.loads((ROOT/'config.json').read_text());tri=data['triangles'].copy();phi=data['phi'].copy();x=data['vertices'].copy()
z=x[:,2].copy();theta=np.mod(np.arctan2(x[:,1],x[:,0]),2*np.pi)
target=.025
for iteration in range(4):
 h=np.maximum.reduce([np.linalg.norm(x[tri[:,a]]-x[tri[:,b]],axis=1) for a,b in [(0,1),(1,2),(2,0)]])
 near=np.zeros(len(tri),bool)
 for center in [90.,270.]:
  delta=np.abs((theta-np.deg2rad(center)+np.pi)%(2*np.pi)-np.pi)
  near|=((z>2.6)&(delta<np.deg2rad(28)))[tri].any(axis=1)
 marked=near&(h>target)
 if not marked.any():break
 edges=set(tuple(sorted((int(a),int(b)))) for face in tri[marked] for a,b in [(face[0],face[1]),(face[1],face[2]),(face[2],face[0])])
 nz=z.tolist();nt=theta.tolist();np_=phi.tolist();mid={}
 for a,b in sorted(edges):
  mid[a,b]=len(nz);nz.append((z[a]+z[b])/2)
  diff=(theta[b]-theta[a]+np.pi)%(2*np.pi)-np.pi;nt.append((theta[a]+diff/2)%(2*np.pi));np_.append((phi[a]+phi[b])/2)
 zz=np.array(nz);tt=np.array(nt);rr,_=radius(zz,cfg);xx=np.c_[rr*np.cos(tt),rr*np.sin(tt),zz]
 faces=[]
 for a,b,c in tri:
  vertices=[int(a),int(b),int(c)];m=[mid.get(tuple(sorted((vertices[j],vertices[(j+1)%3])))) for j in range(3)];n=sum(v is not None for v in m)
  if n==0:faces.append(vertices)
  elif n==3:faces.extend([[a,m[0],m[2]],[m[0],b,m[1]],[m[2],m[1],c],[m[0],m[1],m[2]]])
  elif n==1:
   j=next(j for j in range(3) if m[j] is not None);a,b,c=[vertices[(j+k)%3] for k in range(3)];q=m[j];faces.extend([[a,q,c],[q,b,c]])
  else:
   j=next(j for j in range(3) if m[j] is not None and m[(j+1)%3] is not None);a,b,c=[vertices[(j+k)%3] for k in range(3)];u,v=m[j],m[(j+1)%3];faces.append([u,b,v])
   if np.linalg.norm(xx[a]-xx[v])<np.linalg.norm(xx[u]-xx[c]):faces.extend([[a,u,v],[a,v,c]])
   else:faces.extend([[a,u,c],[u,v,c]])
 x,z,theta,phi,tri=xx,zz,tt,np.array(np_),np.array(faces,dtype=int)
 print('pass',iteration+1,'vertices',len(x),'triangles',len(tri),flush=True)
np.savez_compressed(ROOT/'mesh_refined.npz',vertices=x,triangles=tri,z=z,theta=theta,phase_seed=phi)
