"""Fit four smooth half-elliptic fluid patches with equal physical area."""
from pathlib import Path
import json, subprocess, sys
import numpy as np
import triangle
from scipy.optimize import brentq
ROOT=Path(__file__).resolve().parent
WORK=ROOT/'regenerated_meshes'
if WORK.exists():raise FileExistsError('Remove or rename regenerated_meshes before rebuilding')
WORK.mkdir()
CENTER=7/12
RADIUS_Y=.275
CORNER_RADIUS=.03

def make_quadrant(radius_x,max_area):
    vertices=[];segments=[]
    def add(point):
        for i,p in enumerate(vertices):
            if np.linalg.norm(np.array(p)-point)<1e-12:return i
        vertices.append(tuple(point));return len(vertices)-1
    # Port endpoints and patch endpoints are explicitly fitted on the boundary.
    right_y=sorted(set([0.,CENTER-RADIUS_Y,1/3,5/6,CENTER+RADIUS_Y,1-CORNER_RADIUS]))
    # Flat exponential at each end makes the corner join smooth to all orders.
    def flat(t):
        return np.exp(1-1/t) if t > 0 else 0.

    corner=[(1-CORNER_RADIUS*flat(t),1-CORNER_RADIUS*flat(1-t))
            for t in np.linspace(0,1,13)[1:]]
    boundary=[(0.,0.),(1.,0.)]+[(1.,y) for y in right_y[1:]]+corner+[(0.,1.)]
    ids=[add(p) for p in boundary]
    segments.extend([(ids[i],ids[(i+1)%len(ids)]) for i in range(len(ids))])
    arc=[add((1-radius_x*np.sin(t),CENTER-RADIUS_Y*np.cos(t))) for t in np.linspace(0,np.pi,33)]
    segments.extend(zip(arc[:-1],arc[1:]))
    mesh=triangle.triangulate(dict(vertices=np.array(vertices),segments=np.array(segments)),f'pq28a{max_area:.8g}Q')
    qxy=mesh['vertices'];qtri=mesh['triangles']
    vertices=[];triangles=[];index={}
    for sx,sy in [(1,1),(-1,1),(-1,-1),(1,-1)]:
        local=[]
        for x,y in qxy:
            point=(sx*x,sy*y);key=tuple(np.round(point,13))
            if key not in index:index[key]=len(vertices);vertices.append(point)
            local.append(index[key])
        for t in qtri:
            ids=[local[i] for i in t]
            if sx*sy<0:ids[1],ids[2]=ids[2],ids[1]
            triangles.append(ids)
    xy=np.array(vertices);tri=np.array(triangles)
    fixed=((1-np.abs(xy[:,0]))/radius_x)**2+((np.abs(xy[:,1])-CENTER)/RADIUS_Y)**2<=1+1e-9
    patch=fixed[tri].all(axis=1)
    return xy,tri,fixed,patch

def move_width(xy,radius_x,reference_width):
    out=xy.copy();d=1-np.abs(xy[:,0]);scale=radius_x/reference_width
    blend=np.where(d<=.15,d,np.where(d<.4,.15*(.4-d)/.25,0.))
    blend *= np.clip((.94-np.abs(xy[:,1]))/.07,0.,1.)
    out[:,0]=np.sign(xy[:,0])*(1-(d+(scale-1)*blend))
    return out

def xyz_area(xy,tri,beta):
    xyz=np.c_[xy,1.35*beta*(np.sqrt(1+.9*xy[:,0]**2-.64*xy[:,1]**2)-1)]
    areas=.5*np.linalg.norm(np.cross(xyz[tri[:,1]]-xyz[tri[:,0]],xyz[tri[:,2]]-xyz[tri[:,0]]),axis=1)
    return xyz,areas

cases=[]
for beta,tag,guess in [(0,'0',.070),(1,'1',.050),(1.5,'1p5',.039)]:
    xy,tri,fixed,patch=make_quadrant(guess,.0008/(1+.25*beta))
    radius_x=brentq(lambda r:xyz_area(move_width(xy,r,guess),tri,beta)[1][patch].sum()-.12,.7*guess,1.3*guess,xtol=1e-14)
    xy=move_width(xy,radius_x,guess);xyz,areas=xyz_area(xy,tri,beta)
    signed=np.cross(xy[tri[:,1]]-xy[tri[:,0]],xy[tri[:,2]]-xy[tri[:,0]])
    assert signed.min()>0
    edges=np.vstack([tri[:,[0,1]],tri[:,[1,2]],tri[:,[2,0]]]);edges=np.sort(edges,axis=1)
    unique,count=np.unique(edges,axis=0,return_counts=True);boundary=unique[count==1]
    mesh=WORK/f'beta{tag}.mesh'
    with mesh.open('w') as f:
        f.write(f'MeshVersionFormatted 1\nDimension 2\nVertices\n{len(xy)}\n')
        for x,y in xy:f.write(f'{x:.17g} {y:.17g} 1\n')
        f.write(f'Triangles\n{len(tri)}\n')
        for a,b,c in tri:f.write(f'{a+1} {b+1} {c+1} 1\n')
        f.write(f'Edges\n{len(boundary)}\n')
        for a,b in boundary:
            x,y=xy[[a,b]].mean(axis=0);label=1
            if abs(abs(x)-1)<1e-9 and 1/3<abs(y)<5/6:
                label=(2 if y<0 else 6) if x>0 else (4 if y<0 else 5)
            f.write(f'{a+1} {b+1} {label}\n')
        f.write('End\n')
    mask=WORK/f'beta{tag}_fixed.txt'
    with mask.open('w') as f:
        f.write(str(len(xy))+'\n')
        np.savetxt(f,np.c_[xy,fixed.astype(int)],fmt=['%.17g','%.17g','%d'])
    geometry=WORK/f'beta{tag}_geometry.txt'
    subprocess.run([sys.executable,str(ROOT/'prepare_geometry.py'),str(mesh),str(beta),str(geometry)],check=True)
    cent=xy[tri].mean(axis=1)
    port_areas=[float(areas[patch&(sx*cent[:,0]>0)&(sy*cent[:,1]>0)].sum()) for sx,sy in [(-1,-1),(-1,1),(1,-1),(1,1)]]
    assert np.max(np.abs(np.array(port_areas)-.03))<1e-12
    cases.append(dict(beta=beta,tag=tag,mesh=mesh.name,geometry=geometry.name,mask=mask.name,width=radius_x,radius_y=RADIUS_Y,prescribed_fluid_area=float(areas[patch].sum()),per_port_area=port_areas,vertices=len(xy),triangles=len(tri),area=float(areas.sum()),prefix=f'rounded_beta{tag}'))
(WORK/'cases.json').write_text(json.dumps(cases,indent=2))
