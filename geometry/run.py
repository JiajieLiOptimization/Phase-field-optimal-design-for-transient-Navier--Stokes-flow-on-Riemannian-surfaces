"""Launch one or all hyperboloid cases without modifying reference results."""
from pathlib import Path
import argparse,json,os,shutil,subprocess,sys
ROOT=Path(__file__).resolve().parent

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--beta',choices=['0','1','1.5','all'],default='all')
    p.add_argument('--mode',choices=['formal','smoke'],default='formal')
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--iterations',type=int,default=300)
    p.add_argument('--tau',type=float,default=.4)
    p.add_argument('--restart',type=Path)
    p.add_argument('--freefem',default=os.environ.get('FREEFEM'))
    a=p.parse_args()
    if a.iterations<0 or a.tau<=0:p.error('iterations must be nonnegative and tau positive')
    if a.restart and a.beta=='all':p.error('Use --restart with a single beta')
    exe=a.freefem or shutil.which('FreeFem++')
    fallback=Path('/Applications/FreeFem++.app/Contents/ff-4.15/bin/FreeFem++')
    if not exe and fallback.exists():exe=str(fallback)
    if not exe:p.error('FreeFem++ not found. Install it or use --freefem /path/to/FreeFem++')
    out=a.out.absolute()
    if out.exists() and any(out.iterdir()):p.error('Use a new or empty output directory')
    out.mkdir(parents=True,exist_ok=True)
    env=dict(os.environ,OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',VECLIB_MAXIMUM_THREADS='1')
    cases=json.loads((ROOT/'cases.json').read_text())
    if a.beta!='all':cases=[c for c in cases if c['beta']==float(a.beta)]
    if a.mode=='smoke' and a.beta=='all':cases=cases[:1]
    records=[]
    for c in cases:
        restart=a.restart.absolute() if a.restart else None
        tau=a.tau
        cmd=[str(exe),'-nw','-v','0',str(ROOT/'solver.edp'),'-mesh',str(ROOT/c['mesh']),
             '-geometry',str(ROOT/c['geometry']),'-mask',str(ROOT/c['mask']),
             '-collarwidth',str(c['width']),'-bend',str(c['beta']),'-normalpenalty','100',
             '-memory','20','-iterations',str(0 if a.mode=='smoke' else a.iterations),
             '-tol','1e-6','-samplesplit','1','-saveevery','20','-tau',str(tau),
             '-prefix',c['prefix']]
        if restart:
            if not restart.is_file():p.error(f'Missing restart: {restart}')
            cmd+=['-restart',str(restart)]
        if a.mode=='smoke':cmd+=['-steps','2']
        print(f'Running beta={c["beta"]}; log: {out/(c["prefix"]+".log")}',flush=True)
        with (out/(c['prefix']+'.log')).open('w') as log:
            result=subprocess.run(cmd,cwd=out,env=env,stdout=log,stderr=subprocess.STDOUT)
        records.append(dict(beta=c['beta'],command=cmd,exit_code=result.returncode))
        (out/'run_manifest.json').write_text(json.dumps(records,indent=2))
        if result.returncode:raise SystemExit(f'FreeFem++ failed; inspect {out}')
        print((out/(c['prefix']+'_summary.txt')).read_text(),flush=True)
if __name__=='__main__':main()
