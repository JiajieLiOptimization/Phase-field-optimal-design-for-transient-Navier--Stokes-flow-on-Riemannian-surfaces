"""Independent checks of saved phase feasibility and six-port connectivity."""
from pathlib import Path
import json,csv
import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
ROOT=Path(__file__).resolve().parent
from paper_model import paper_mesh
from optimizer import solve_obstacle_qp
from scipy import sparse
work=ROOT/'refined';cfg=json.loads((work/'config_used.json').read_text());mesh=paper_mesh(cfg,'main')
path=work/'final.npz' if (work/'final.npz').exists() else work/'optimization/checkpoint.npz';d=np.load(path);phi=d['phi'];tri=mesh['triangles'];w=mesh['weights'];fixed=mesh['fixed_mask'];values=mesh['fixed_phase_values']
assert phi.min()>=-1e-12 and phi.max()<=1+1e-12
assert np.max(abs(phi[fixed]-values[fixed]))<1e-12
assert abs(w@phi-cfg['fluid_area'])/cfg['fluid_area']<1e-12
report={'phase_min':float(phi.min()),'phase_max':float(phi.max()),'relative_area_error':float(abs(w@phi-cfg['fluid_area'])/cfg['fluid_area']),'fixed_value_error':float(np.max(abs(phi[fixed]-values[fixed]))),'vertices':len(phi),'triangles':len(tri)}
for cutoff in [.4,.5,.6]:
 active=phi>cutoff;ids=np.flatnonzero(active);edges=np.vstack([tri[:,[0,1]],tri[:,[1,2]],tri[:,[2,0]]]);edges=edges[active[edges].all(axis=1)]
 graph=coo_matrix((np.ones(2*len(edges)),(np.r_[edges[:,0],edges[:,1]],np.r_[edges[:,1],edges[:,0]])),shape=(len(phi),len(phi))).tocsr();nc,lab=connected_components(graph[ids][:,ids],directed=False)
 full=np.full(len(phi),-1);full[ids]=lab;portsets=[set(full[p['nodes']]) - {-1} for p in mesh['ports']]
 report[str(cutoff)]={'components':int(nc),'all_ports_connected':bool(set.intersection(*portsets))}
for deg in [90,270]:
 mask=abs((mesh['theta']-np.deg2rad(deg)+np.pi)%(2*np.pi)-np.pi)<1e-10
 z=mesh['z'][mask];p=phi[mask];sort=np.argsort(z);z,p=z[sort],p[sort]
 roots=[float(a+(.5-u)/(v-u)*(b-a)) for a,b,u,v in zip(z[:-1],z[1:],p[:-1],p[1:]) if (u-.5)*(v-.5)<0 and a>2.4]
 report[f'notch_{deg}_tip_z']=max(roots) if roots else None
h=list(csv.DictReader((work/'optimization/history.csv').open()));report['maximum_area_error']=max(float(r['area_error']) for r in h)
if (work/'summary.json').exists():
 s=json.loads((work/'summary.json').read_text());report.update(converged=s['converged'],iterations=s['iterations'],R_upd=s['R_upd'],R_ref=s['R_ref'])
 if s['converged']:assert s['R_upd']<=1e-6 and s['R_ref']<=1e-6
print(json.dumps(report,indent=2))
