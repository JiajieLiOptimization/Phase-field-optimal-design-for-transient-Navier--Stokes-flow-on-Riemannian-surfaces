"""Draw native polyhedral geometry. Display subdivision stays on each flat facet."""
from pathlib import Path
import json,csv,sys,zipfile
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.patheffects as pe
from matplotlib.colors import LinearSegmentedColormap,Normalize
from matplotlib.cm import ScalarMappable
from mpl_toolkits.mplot3d.art3d import Poly3DCollection,Line3DCollection
from mpl_toolkits.mplot3d import proj3d
BASE=Path(__file__).resolve().parent
ROOT=BASE
OUT=BASE/'figures';OUT.mkdir(exist_ok=True)
from mesh_io import readmesh
plt.rcParams.update({'font.family':'DejaVu Serif','font.size':10,'pdf.fonttype':42})
def summary(p):
 return {a:float(b) for a,b in (line.split() for line in p.read_text().splitlines())}
def subdivisions(n=3):
 weights=[];ids={};t=[]
 for i in range(n+1):
  for j in range(n+1-i):ids[i,j]=len(weights);weights.append([1-(i+j)/n,i/n,j/n])
 for i in range(n):
  for j in range(n-i):
   t.append([ids[i,j],ids[i+1,j],ids[i,j+1]])
   if i+j<n-1:t.append([ids[i+1,j],ids[i+1,j+1],ids[i,j+1]])
 return np.asarray(weights),np.asarray(t)
STAGE='final'
weights,st=subdivisions(3)
cases=[]
for c in json.loads((BASE/'cases.json').read_text()):
 stem=ROOT/f"opt_{c['tag']}"/c['prefix'];d=np.genfromtxt(str(stem)+'_'+STAGE+'_nodes.csv',delimiter=',',names=True)
 m=readmesh(BASE/c['mesh']);tri=m['Triangles'][:,:3].astype(int)-1;xyz=np.c_[d['x'],d['y'],d['z']]
 assert np.max(np.abs(xyz[:,:2]-m['Vertices'][:,:2]))<1e-9
 c.update(data=d,tri=tri,xyz=xyz,summary=summary(Path(str(stem)+'_summary.txt')))
 cases.append(c)
phasecmap=LinearSegmentedColormap.from_list('phase',[(0,'#c93232'),(.5,'#f7f7f7'),(1,'#2166c9')])
speedcmap=LinearSegmentedColormap.from_list('flow',['#e1efff','#5794d4','#225eaf','#092b68'])
maxspeed=max(np.sqrt(c['data']['u']**2+c['data']['v']**2+c['data']['uz']**2).max() for c in cases)
speednorm=Normalize(0,np.ceil(maxspeed*10)/10)
for mode in ['speed']:
 fig=plt.figure(figsize=(11.4,4.7));axes=[]
 for idx,c in enumerate(cases):
  row,col=0,idx;d=c['data'];tri=c['tri'];xyz=c['xyz'];pv=d['phi']
  ax=fig.add_axes([-.012+col*.331,-.035,.365,.91],projection='3d',computed_zorder=False);axes.append(ax)
  # Refined display triangles are affine combinations of EACH original facet.
  refined=np.einsum('ij,tjk->tik',weights,xyz[tri]);phi=np.einsum('ij,tj->ti',weights,pv[tri]);uv=np.c_[d['u'],d['v'],d['uz']]
  vel=np.einsum('ij,tjk->tik',weights,uv[tri]);display=refined[:,st,:].reshape(-1,3,3)
  phaseavg=phi[:,st].mean(axis=2).ravel()
  if mode=='speed':
   # Cut every display triangle at the exact P1 phase contour. This removes
   # threshold-color stair steps while retaining the computed interface.
   phi_vertices=phi[:,st].reshape(-1,3)
   velocity_vertices=vel[:,st,:].reshape(-1,3,3)
   fluid=np.all(phi_vertices>=.5,axis=1)
   solid=np.all(phi_vertices<.5,axis=1)
   polygons=list(display[fluid])+list(display[solid])
   mean_speed=np.linalg.norm(velocity_vertices[fluid],axis=2).mean(axis=1)
   colors=list(speedcmap(speednorm(mean_speed)))
   colors.extend([matplotlib.colors.to_rgba('#c93232')]*int(solid.sum()))
   for index in np.flatnonzero(~(fluid|solid)):
    for keep_fluid in [False,True]:
     polygon=[]
     for j in range(3):
      k=(j+1)%3
      pa,pb=phi_vertices[index,j],phi_vertices[index,k]
      inside_a=(pa>=.5) if keep_fluid else (pa<=.5)
      inside_b=(pb>=.5) if keep_fluid else (pb<=.5)
      if inside_a:polygon.append((display[index,j],velocity_vertices[index,j]))
      if inside_a != inside_b:
       weight=(.5-pa)/(pb-pa)
       polygon.append((display[index,j]+weight*(display[index,k]-display[index,j]),
                       velocity_vertices[index,j]+weight*(velocity_vertices[index,k]-velocity_vertices[index,j])))
     if len(polygon)>=3:
      polygons.append(np.array([item[0] for item in polygon]))
      if keep_fluid:
       colors.append(speedcmap(speednorm(np.mean([np.linalg.norm(item[1]) for item in polygon]))))
      else:colors.append(matplotlib.colors.to_rgba('#c93232'))
   display=polygons
  else:
   colors=phasecmap(phaseavg)
  ax.add_collection3d(Poly3DCollection(display,facecolors=colors,edgecolors='none',linewidths=0,antialiased=False,rasterized=True,zorder=1))
  seg=[]
  for ids in tri:
   roots=[]
   for a,b in [(ids[0],ids[1]),(ids[1],ids[2]),(ids[2],ids[0])]:
    if (pv[a]-.5)*(pv[b]-.5)<0:roots.append(xyz[a]+(.5-pv[a])/(pv[b]-pv[a])*(xyz[b]-xyz[a]))
   if len(roots)==2:seg.append(roots)
  ax.add_collection3d(Line3DCollection(seg,colors='#20303d',linewidths=.55,zorder=3))
  if mode=='mesh':
   edges=np.vstack([tri[:,[0,1]],tri[:,[1,2]],tri[:,[2,0]]]);edges=np.unique(np.sort(edges,axis=1),axis=0)
   ax.add_collection3d(Line3DCollection(xyz[edges],colors='#343c49',linewidths=.14,rasterized=True,zorder=2))
  if mode=='speed':
   # One native-cell centroid nearest each sampling site. Project arrows onto that facet.
   cent=xyz[tri].mean(axis=1);vc=uv[tri].mean(axis=1);pc=pv[tri].mean(axis=1)
   normal=np.cross(xyz[tri[:,1]]-xyz[tri[:,0]],xyz[tri[:,2]]-xyz[tri[:,0]]);normal/=np.linalg.norm(normal,axis=1)[:,None]
   vt=vc-(vc*normal).sum(axis=1)[:,None]*normal;mag=np.linalg.norm(vt,axis=1)
   selected=[]
   for x in np.linspace(-.92,.92,12):
    for y in np.linspace(-.92,.92,17):
     i=np.argmin(np.sum((cent[:,:2]-[x,y])**2,axis=1))
     if pc[i]>.65 and mag[i]>.04:selected.append(i)
   ids=np.asarray(np.unique(selected),dtype=int)
   direction=vt[ids]/mag[ids,None];start=cent[ids]+.004*normal[ids]
   arrows=ax.quiver(*start.T,*direction.T,length=.095,normalize=False,color='white',linewidth=.65,arrow_length_ratio=.32,zorder=4)
   arrows.set_path_effects([pe.Stroke(linewidth=1.1,foreground='#243a5b'),pe.Normal()])
  ax.set(xlim=(-1.15,1.15),ylim=(-1.12,1.12),zlim=(-.84,.8),xticks=[-1,0,1],yticks=[-1,0,1],zticks=[-.8,0,.8])
  ax.set_xlabel('$x$',labelpad=-6);ax.set_ylabel('$y$',labelpad=-6);ax.set_zlabel('$z$',labelpad=-6);ax.tick_params(labelsize=8,pad=-1)
  ax.set_box_aspect((2.30,2.24,1.64),zoom=1.08);ax.view_init(62,-105);ax.grid(False)
  for axis in [ax.xaxis,ax.yaxis,ax.zaxis]:axis.pane.fill=False
 title={'phase':'Reoptimized phase distributions on triangulated surfaces','speed':'Surface-FEM velocity fields at $t=1.2$','mesh':'Native polyhedral surface meshes'}[mode]
 cax=fig.add_axes([.32,.925,.36,.022]);cb=fig.colorbar(ScalarMappable(norm=speednorm if mode=='speed' else Normalize(0,1),cmap=speedcmap if mode=='speed' else phasecmap),cax=cax,orientation='horizontal')
 cb.ax.xaxis.set_label_position('top');cb.ax.xaxis.label.set_fontsize(12);cb.ax.xaxis.labelpad=8
 if mode=='speed':cb.set_label(r'Speed $|\bm{u}_h|$ (fluid); red: solid'.replace(r'\bm{u}',r'\mathbf{u}'))
 else:cb.set_ticks([0,.5,1]);cb.set_ticklabels(['0 (solid)','0.5','1 (fluid)']);cb.set_label(r'Phase field $\phi_h$')
 # No port labels in the manuscript figure.
 fig.savefig(OUT/'polyhedral_speed_three_compact.png',dpi=300,bbox_inches='tight',pad_inches=.06)
 plt.close(fig)

