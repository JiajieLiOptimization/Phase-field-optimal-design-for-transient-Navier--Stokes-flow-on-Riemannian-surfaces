"""Render the two velocity views and the convergence panel in Figure 5.4."""
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.patheffects as pe
from matplotlib.colors import LinearSegmentedColormap,Normalize
from matplotlib.cm import ScalarMappable
from matplotlib.collections import PolyCollection,LineCollection
from matplotlib.ticker import MaxNLocator
from mpl_toolkits.mplot3d.art3d import Poly3DCollection,Line3DCollection
ROOT=Path(__file__).resolve().parent
D=np.load(ROOT/'refined/final.npz');x=D['vertices'];tri=D['triangles'];phi=D['phi'];p=D['pressure'];U=D['velocity_mini'][-1]
plt.rcParams.update({'font.family':'DejaVu Serif','font.size':14,'axes.labelsize':15,'xtick.labelsize':13,'ytick.labelsize':13,'font.weight':'normal','axes.labelweight':'normal','axes.titleweight':'normal'})
red='#c93232';speedcmap=LinearSegmentedColormap.from_list('speed',['#e1efff','#5794d4','#225eaf','#092b68']);pcmap=plt.get_cmap('viridis')
# Four affine display subtriangles per native triangle.
W=np.array([[1.,0,0],[0,1,0],[0,0,1],[.5,.5,0],[0,.5,.5],[.5,0,.5]])
S=np.array([[0,3,5],[3,1,4],[5,4,2],[3,4,5]])
parents=np.repeat(np.arange(len(tri)),4);bary=np.tile(W[S],(len(tri),1,1))
PV=np.einsum('mij,mj->mi',bary,phi[tri[parents]])
polys=[];barys=[];owner=[];fluid=[];segments=[];flatsegments=[];all_segments=[];segment_normals=[]
angle=(np.degrees(np.arctan2(x[:,1],x[:,0]))+180)%360-180
face_normal=np.cross(x[tri[:,1]]-x[tri[:,0]],x[tri[:,2]]-x[tri[:,0]])
look_direction=np.array([np.cos(np.deg2rad(17))*np.cos(np.deg2rad(-19)),np.cos(np.deg2rad(17))*np.sin(np.deg2rad(-19)),np.sin(np.deg2rad(17))])

def clip(b,v,high):
 out=[]
 for i in range(3):
  j=(i+1)%3;inside=(v[i]>=.5) if high else (v[i]<=.5);other=(v[j]>=.5) if high else (v[j]<=.5)
  if inside:out.append(b[i])
  if inside!=other:out.append(b[i]+(.5-v[i])/(v[j]-v[i])*(b[j]-b[i]))
 return np.array(out)
for k,(b,vals) in enumerate(zip(bary,PV)):
 e=parents[k]
 if vals.min()>=.5:choices=[(b,True)]
 elif vals.max()<=.5:choices=[(b,False)]
 else:choices=[(clip(b,vals,True),True),(clip(b,vals,False),False)]
 for q,flag in choices:
  if len(q)<3:continue
  polys.append(q@x[tri[e]]);barys.append(q.mean(axis=0));owner.append(e);fluid.append(flag)
owner=np.array(owner);barys=np.array(barys);fluid=np.array(fluid)
N=np.c_[barys,27*np.prod(barys,axis=1)]
vel=np.einsum('mca,ma->mc',U[owner],N);speed=np.linalg.norm(vel,axis=1);pressure=np.einsum('mi,mi->m',barys,p[tri[owner]])
maxspeed=np.ceil(max(speed[fluid].max(),np.linalg.norm(D['velocity'],axis=1).max())*10)/10
snorm=Normalize(0,maxspeed);pnorm=Normalize(5*np.floor(p[phi>.5].min()/5),5*np.ceil(p[phi>.5].max()/5))
sc=speedcmap(snorm(speed));sc[~fluid]=matplotlib.colors.to_rgba(red)
pc=sc.copy();pc[~fluid]=matplotlib.colors.to_rgba('#b6c1cc',.12)
# Native contour segments, used on both curved views and in the chart.
for e,face in enumerate(tri):
 roots=[]
 for i,j in [(0,1),(1,2),(2,0)]:
  a,b=phi[face[i]],phi[face[j]]
  if (a-.5)*(b-.5)<0:
   w=np.zeros(3);w[i]=1-(.5-a)/(b-a);w[j]=(.5-a)/(b-a);roots.append(w)
 if len(roots)==2:
  roots=np.array(roots)
  all_segments.append(roots@x[face]);segment_normals.append(face_normal[e])
  if face_normal[e]@look_direction>0:segments.append(roots@x[face])
  an=angle[face].copy()
  if np.ptp(an)>180:an[an<0]+=360
  seg=np.c_[roots@x[face,2],roots@an]
  flatsegments.append(seg)
  if np.max(an)>180:flatsegments.append(seg-[0,360])
# Chart polygons use the same clipping and the same MINI speed samples.
flatpoly=[];flatcolors=[]
for k,(points,e) in enumerate(zip(polys,owner)):
 # Recover barycentric coordinates for clipped polygon corners on its native facet.
 face=x[tri[e]];A=np.vstack((face.T,np.ones(3)));q=np.linalg.lstsq(A,np.vstack((points.T,np.ones(len(points)))),rcond=None)[0].T
 an=angle[tri[e]].copy()
 shifts=[0]
 if np.ptp(an)>180:an[an<0]+=360;shifts=[0,-360]
 for shift in shifts:flatpoly.append(np.c_[q@face[:,2],q@an+shift]);flatcolors.append(sc[k])
fig=plt.figure(figsize=(14,5.5),facecolor='white')
a=fig.add_axes([.005,.035,.305,.78],projection='3d',computed_zorder=False)
b=fig.add_axes([.325,.035,.305,.78],projection='3d',computed_zorder=False)
c=fig.add_axes([.705,.16,.28,.60])
side_look=np.array([np.cos(np.deg2rad(17))*np.cos(np.deg2rad(55)),np.cos(np.deg2rad(17))*np.sin(np.deg2rad(55)),np.sin(np.deg2rad(17))])
side_segments=[seg for seg,n in zip(all_segments,segment_normals) if n@side_look>0]
left_colors=sc.copy();left_colors[~fluid]=matplotlib.colors.to_rgba('#b6c1cc',.12)
for ax,colors in [(a,left_colors),(b,pc)]:
 ax.add_collection3d(Poly3DCollection(polys,facecolors=colors,edgecolors='none',antialiased=False,zorder=1))
 ax.add_collection3d(Line3DCollection(side_segments if ax is b else segments,colors='#27313c',linewidths=.35,zorder=3))
 if ax is b:
  rear=[seg for seg,n in zip(all_segments,segment_normals) if n@side_look<=0]
  ax.add_collection3d(Line3DCollection(rear,colors=[(.23,.36,.49,.35)],linewidths=.3,zorder=2))
 ax.set(xlim=(-1.3,1.3),ylim=(-1.3,1.3),zlim=(0,3),xticks=[-1,0,1],yticks=[-1,0,1],zticks=[0,1.5,3])
 ax.set_xlabel('$x$',labelpad=-3);ax.set_ylabel('$y$',labelpad=-3);ax.set_zlabel('$z$',labelpad=-3);ax.tick_params(labelsize=11,pad=-1)
 ax.set_box_aspect((2.6,2.6,3),zoom=1.03);ax.view_init(17,55 if ax is b else -19);ax.grid(False)
 for axis in [ax.xaxis,ax.yaxis,ax.zaxis]:axis.pane.fill=False
# Arrows use the actual MINI field at native-cell centroids, projected tangentially.
cent=x[tri].mean(axis=1);normal=np.cross(x[tri[:,1]]-x[tri[:,0]],x[tri[:,2]]-x[tri[:,0]]);normal/=np.linalg.norm(normal,axis=1)[:,None]
vc=np.einsum('eca,a->ec',U,np.array([1/3,1/3,1/3,1.]));vt=vc-(vc*normal).sum(axis=1)[:,None]*normal
mag=np.linalg.norm(vt,axis=1);phase=phi[tri].mean(axis=1)
theta=(np.degrees(np.arctan2(cent[:,1],cent[:,0]))+180)%360-180
selected=[]
for z in np.linspace(.08,2.92,21):
 for ang in np.linspace(-145,145,25):
  da=(theta-ang+180)%360-180;i=np.argmin((cent[:,2]-z)**2+(np.deg2rad(da)*.75)**2)
  if phase[i]>.75 and mag[i]>.04:selected.append(i)
ids=np.array(sorted(set(selected)),dtype=int)
look=np.array([np.cos(np.deg2rad(17))*np.cos(np.deg2rad(-19)),np.cos(np.deg2rad(17))*np.sin(np.deg2rad(-19)),np.sin(np.deg2rad(17))])
visible=ids[(normal[ids]@look)>.12];start=cent[visible]+.005*normal[visible];direction=vt[visible]/mag[visible,None]
ar=a.quiver(*start.T,*direction.T,length=.10,color='white',linewidth=.7,arrow_length_ratio=.3,zorder=4);ar.set_path_effects([pe.Stroke(linewidth=1.05,foreground='#31445b'),pe.Normal()])
midfront=ids[(normal[ids]@side_look)>.12]
midback=ids[(normal[ids]@side_look)<=.12][::2]
for choices,alpha in [(midback,.48),(midfront,1.)]:
 start=cent[choices]+.005*normal[choices];direction=vt[choices]/mag[choices,None]
 arrow=b.quiver(*start.T,*direction.T,length=.10,color='white',alpha=alpha,linewidth=.65,arrow_length_ratio=.3,zorder=4)
 arrow.set_path_effects([pe.Stroke(linewidth=1.05,foreground='#31445b'),pe.Normal()])
# Actual accepted-iteration diagnostics from this converged run.
hist=np.genfromtxt(ROOT/'refined/optimization/history.csv',delimiter=',',names=True)
iteration=hist['iteration'];reference=hist['R_ref'];area_error=hist['area_error']
c.set_yscale('log')
line1,=c.plot(iteration,reference,color='#2166ac',lw=1.9,marker='o',mfc='white',ms=3.6,markevery=4,label=r'$R_{\mathrm{ref}}$')
c.axhline(1e-6,color='#555555',lw=1.2,ls=':')
c.text(.98,1.25e-6,r'$10^{-6}$',transform=c.get_yaxis_transform(),ha='right',va='bottom',fontsize=11,color='#555555')
c.plot(iteration[-1],reference[-1],marker='D',ms=6,color='#2166ac',mec='white',mew=.6,zorder=5)
c.set(xlim=(-1,45),ylim=(1e-7,1e-1),xticks=[0,10,20,30,40])
c.set_xlabel('Design iteration',fontsize=14,labelpad=4);c.set_ylabel('Stationarity residual',fontsize=13,labelpad=4);c.tick_params(labelsize=12)
c.grid(True,alpha=.16,lw=.6)
right=c.twinx()
line2,=right.plot(iteration,area_error,color='#d95f02',lw=1.05,ls='--',marker='s',ms=3,mfc='white',alpha=.62,label=r'$e_A$')
right.set_ylim(-.02e-12,1e-12);right.set_yticks([0,.25e-12,.5e-12,.75e-12,1e-12])
c.text(.035,.065,r'$e_A\leq 1.3\times10^{-16}$',transform=c.transAxes,color='#b34b00',fontsize=10)
right.set_ylabel('Relative area error',fontsize=13,color='#b34b00',labelpad=5)
right.tick_params(axis='y',labelsize=11,colors='#b34b00')
right.ticklabel_format(axis='y',style='sci',scilimits=(0,0),useMathText=True)
right.yaxis.get_offset_text().set_fontsize(11);right.yaxis.get_offset_text().set_color('#b34b00')
c.legend(handles=[line1,line2],loc='upper right',fontsize=12,framealpha=.95,handlelength=2,borderpad=.4)
bars=[]
for left,cmap,norm,label in [(.045,speedcmap,snorm,r'Speed $|\mathbf{u}_h|$'),(.365,speedcmap,snorm,r'Speed $|\mathbf{u}_h|$'),]:
 cb=fig.colorbar(ScalarMappable(norm=norm,cmap=cmap),cax=fig.add_axes([left,.795,.235,.025]),orientation='horizontal')
 cb.ax.xaxis.set_label_position('top');cb.set_label('');cb.ax.tick_params(labelsize=11,pad=2);cb.locator=MaxNLocator(5);cb.update_ticks();bars.append(cb.ax)
diagtitle=fig.text(.845,.81,'Convergence diagnostics',ha='center',fontsize=15)
out=ROOT/'figures';out.mkdir(exist_ok=True)
from matplotlib.transforms import Bbox
panels=[('nozzle_surface_velocity.png',[a,bars[0]],False),
        ('nozzle_side_velocity.png',[b,bars[1]],False),
        ('nozzle_convergence.png',[c,right],True)]
all_axes=list(fig.axes)
for filename,axes,with_title in panels:
 for ax in all_axes:ax.set_visible(ax in axes)
 diagtitle.set_visible(with_title)
 fig.canvas.draw();renderer=fig.canvas.get_renderer()
 boxes=[ax.get_tightbbox(renderer) for ax in axes]
 if with_title:boxes.append(diagtitle.get_window_extent(renderer))
 box=Bbox.union(boxes).transformed(fig.dpi_scale_trans.inverted()).padded(.045)
 fig.savefig(out/filename,dpi=350,bbox_inches=box)
 print('Exported',out/filename)
plt.close(fig)
