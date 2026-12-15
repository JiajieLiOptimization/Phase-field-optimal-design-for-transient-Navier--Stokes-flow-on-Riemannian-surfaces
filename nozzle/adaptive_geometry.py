"""Load a conformingly refined, periodic native surface mesh."""
from pathlib import Path
import numpy as np
from geometry import make_mesh as base_mesh, radius

def make_mesh(config, mesh_config=None):
    base=base_mesh(config,mesh_config)
    data=np.load(Path(__file__).resolve().parent/config['adaptive_mesh'])
    x=data['vertices'];tri=data['triangles'];z=data['z'];theta=data['theta'];r,rp=radius(z,config)
    normal=np.c_[np.cos(theta),np.sin(theta),-rp]/np.sqrt(1+rp*rp)[:,None]
    tangent=np.c_[rp*np.cos(theta),rp*np.sin(theta),np.ones(len(z))]/np.sqrt(1+rp*rp)[:,None]
    cross=np.cross(x[tri[:,1]]-x[tri[:,0]],x[tri[:,2]]-x[tri[:,0]]);area=np.linalg.norm(cross,axis=1)/2;fn=cross/(2*area[:,None])
    assert np.all(np.einsum('ij,ij->i',fn,normal[tri].mean(axis=1))>0)
    directed=np.concatenate([tri[:,[0,1]],tri[:,[1,2]],tri[:,[2,0]]]);owners=np.tile(np.arange(len(tri)),3)
    edges,first,count=np.unique(np.sort(directed,axis=1),axis=0,return_index=True,return_counts=True)
    assert count.max()<=2
    boundary=directed[first[count==1]];faces=owners[first[count==1]]
    vec=x[boundary[:,1]]-x[boundary[:,0]];length=np.linalg.norm(vec,axis=1);mu=np.cross(vec/length[:,None],fn[faces])
    inlet=np.flatnonzero(np.isclose(z,0));outlet=np.flatnonzero(np.isclose(z,config['geometry']['L']))
    ie=np.flatnonzero(np.all(np.isclose(z[boundary],0),axis=1));oe=np.flatnonzero(np.all(np.isclose(z[boundary],config['geometry']['L']),axis=1))
    assert len(ie)+len(oe)==len(boundary)
    weights=np.bincount(tri.ravel(),weights=np.repeat(area/3,3),minlength=len(x))
    h=np.maximum.reduce([np.linalg.norm(x[tri[:,a]]-x[tri[:,b]],axis=1) for a,b in [(0,1),(1,2),(2,0)]])
    seed_path=Path(__file__).with_name('continuation_seed.npz')
    ph=np.load(seed_path)['phi'] if seed_path.exists() else data['phase_seed'];interface=(ph[tri].min(axis=1)<.99)&(ph[tri].max(axis=1)>.01)
    diag=dict(base['diagnostic']);diag.update(vertices=len(x),triangles=len(tri),area=float(area.sum()),target_fluid_area=config.get('fluid_area',config['theta']*base['diagnostic']['smooth_area_reference']),edge_length_max=float(h.max()),interface_max_triangle_diameter=float(h[interface].max()),nominal_interface_width=float(np.pi*config['epsilon']/np.sqrt(2)),interface_width_over_local_h=float(np.pi*config['epsilon']/np.sqrt(2)/h[interface].max()),area_geometry_relative_error=float(abs(area.sum()-base['diagnostic']['smooth_area_reference'])/base['diagnostic']['smooth_area_reference']))
    return dict(vertices=x,triangles=tri,z=z,theta=theta,normal=normal,meridian_tangent=tangent,fixed_mask=np.zeros(len(x),bool),boundary_edges=boundary,boundary_conormals=mu,boundary_lengths=length,boundary_face_indices=faces,inlet_nodes=inlet,outlet_nodes=outlet,inlet_edges=ie,outlet_edges=oe,triangle_areas=area,face_normals=fn,weights=weights,diagnostic=diag,phase_seed=ph)
