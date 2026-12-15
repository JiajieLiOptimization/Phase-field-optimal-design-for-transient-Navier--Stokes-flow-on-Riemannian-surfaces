"""Run the paper's full-Dirichlet, dissipation-only nozzle experiment."""
import os
for key in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','VECLIB_MAXIMUM_THREADS']:
    os.environ[key]='1'
import argparse,json,time
from pathlib import Path
import numpy as np
from geometry import initial_design
from paper_model import paper_mesh,PaperModel
from optimizer import optimize,project_feasible
from output_helpers import save_result,save_json

def check_gradient(model,phi,out):
    fixed=model.mesh['fixed_mask'];w=model.weights
    d=np.sin(np.pi*model.mesh['z']/model.config['geometry']['L'])*np.cos(3*model.mesh['theta'])
    d[fixed]=0;d[~fixed]-=(w@d)/w[~fixed].sum();d/=np.max(abs(d))
    # Use an interior feasible control on free nodes for a two-sided derivative check.
    values=model.mesh['fixed_phase_values']
    phi=np.empty_like(phi);phi[fixed]=values[fixed]
    phi[~fixed]=(model.config['fluid_area']-w[fixed]@phi[fixed])/w[~fixed].sum()
    assert 0<phi[~fixed].min() and phi[~fixed].max()<1
    initial=model.evaluate(phi,True);exact=float(initial['gradient']@d);rows=[]
    for step in [1e-3,3e-4,1e-4]:
        assert min((phi+step*d).min(),(phi-step*d).min())>=0 and max((phi+step*d).max(),(phi-step*d).max())<=1+1e-14
        plus=model.evaluate(phi+step*d,False)['objective'];minus=model.evaluate(phi-step*d,False)['objective']
        fd=(plus-minus)/(2*step)
        rows.append(dict(step=step,adjoint=exact,finite_difference=float(fd),relative_error=float(abs(fd-exact)/max(abs(fd),abs(exact),1e-8))))
    save_json(out/'gradient_check.json',dict(rows=rows,best_relative_error=min(r['relative_error'] for r in rows)))
    if rows[-1]['relative_error']>2e-5:raise AssertionError('Exact discrete adjoint check failed')
    return rows

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--mode',choices=['smoke','quick','formal'],default='formal')
    p.add_argument('--config',type=Path,default=Path(__file__).with_name('config.json'))
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--max-iter',type=int,default=None)
    p.add_argument('--check-gradient',action='store_true')
    a=p.parse_args();cfg=json.loads(a.config.read_text());a.out.mkdir(parents=True,exist_ok=True)
    if any(a.out.iterdir()):p.error('Use an empty output directory')
    cfg['optimizer']['max_iter']=a.max_iter if a.max_iter is not None else (2 if a.mode=='smoke' else cfg['optimizer']['max_iter'])
    level='main' if a.mode=='formal' else a.mode
    mesh=paper_mesh(cfg,level)
    save_json(a.out/'config_used.json',cfg)
    phase=project_feasible(mesh['phase_seed'],mesh['fixed_mask'],mesh['weights'],cfg['fluid_area'],fixed_values=mesh['fixed_phase_values'])
    np.savez_compressed(a.out/'initial.npz',phi=phase,vertices=mesh['vertices'],triangles=mesh['triangles'],fixed_mask=mesh['fixed_mask'])
    started=time.perf_counter()
    with (a.out/'progress.log').open('w',buffering=1) as log:
        def progress(s):
            msg=f'[{time.perf_counter()-started:.2f}s] {s}'
            print(msg,flush=True);print(msg,file=log)
        model=PaperModel(mesh,cfg,progress)
        if a.check_gradient:check_gradient(model,phase,a.out)
        result=optimize(model,phase,mesh['fixed_mask'],model.weights,{**cfg,**cfg['optimizer']},a.out/'optimization')
        save_result(model,result['evaluation'],result['summary'],a.out)
        info=model.diagnostics(result['evaluation'])
        assert info['relative_area_error']<1e-12
        assert info['weak_continuity_residual_linf']<1e-8
        assert abs(info['pressure_mean'])<1e-8
        assert info['max_gauge_multiplier']<1e-8
        assert info['flux_imbalance_relative']<1e-8
if __name__=='__main__':main()
