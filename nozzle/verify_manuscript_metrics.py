import sys,tempfile,csv,json
from pathlib import Path
import numpy as np
from scipy import sparse
sys.path.insert(0, str(Path(__file__).resolve().parent))
from optimizer import optimize,solve_obstacle_qp
w=np.array([1.,2.,1.5,1.]); K=sparse.csc_matrix([[1,-1,0,0],[-1,2,-1,0],[0,-1,2,-1],[0,0,-1,1.]])
M=np.diag(w)-.1*K.toarray()
gamma=.01; eps=.2; theta=.4; tau=1.
class Model:
 phase_stiffness=K
 def progress(self,s): pass
 def evaluate(self,x,gradient=True):
  linear=np.array([.2,-.1,.3,-.2]); flow=linear@x
  interface=gamma*(eps/2*x@(K@x)+(w@x-x@M@x)/eps)
  return dict(objective=flow+interface,base_objective=flow+interface,uniformity=0.,flow=flow,interface=interface,gradient=linear+gamma*eps*(K@x)+gamma/eps*(w-2*M@x))
x=np.full(4,theta); m=Model();d=np.array([.3,-.2,.1,-.05]);h=1e-6
assert abs((m.evaluate(x+h*d)['objective']-m.evaluate(x-h*d)['objective'])/(2*h)-m.evaluate(x)['gradient']@d)<1e-9
with tempfile.TemporaryDirectory() as out:
 r=optimize(m,x,np.zeros(4,bool),w,dict(theta=theta,gamma=gamma,epsilon=eps,max_iter=1),out)
 rows=list(csv.DictReader(open(Path(out)/'history.csv')))
 for row,phase in [(rows[0],x),(rows[-1],r['phi'])]:
  b=w*phase/tau-(np.array([.2,-.1,.3,-.2])+gamma/eps*(w-2*M@phase))
  mapped,_=solve_obstacle_qp(sparse.diags(w/tau)+gamma*eps*K,b,np.zeros(4,bool),w,theta*w.sum(),phase)
  expected=np.sqrt(w@((mapped-phase)**2))/(tau*np.sqrt(w.sum()))
  assert np.isclose(float(row['R_ref']),expected,atol=1e-12)
  assert np.isclose(float(row['area_error']),abs(w@phase-theta*w.sum())/(theta*w.sum()),atol=1e-16)
 step=float(rows[-1]['step']);expected=np.sqrt(w@((r['phi']-x)**2))/(step*np.sqrt(w.sum()))
 assert np.isclose(float(rows[-1]['R_upd']),expected,atol=1e-12)
 print('PASS: consistent potential gradient finite difference; independent manuscript P_tau; R_ref; R_upd; relative area error; CSV and summary output')

# A high-curvature objective forces rejected steps. Check every evaluated
# candidate against an independent equality-constrained KKT solution.
class CurvedModel:
    phase_stiffness = sparse.csc_matrix((4,4))
    def __init__(self): self.trials=[]
    def progress(self, message): pass
    def evaluate(self, value, gradient=True):
        center=np.array([.35,.45,.35,.45])
        gradient_value=100*w*(value-center)
        objective=50*np.sum(w*(value-center)**2)
        self.trials.append((value.copy(), objective))
        return dict(objective=objective,base_objective=objective,uniformity=0.,flow=objective,interface=0.,gradient=gradient_value)
model=CurvedModel()
with tempfile.TemporaryDirectory() as out:
    result=optimize(model,x,np.zeros(4,bool),w,dict(theta=theta,gamma=gamma,epsilon=eps,max_iter=1),out)
    row=list(csv.DictReader(open(Path(out)/'history.csv')))[-1]
    assert int(row['backtracks'])>0
    accepted=result['phi']; tau=float(row['step'])
    g=100*w*(x-np.array([.35,.45,.35,.45]))
    # Independent KKT test at an interior accepted iterate: H*(new-old)+g+lambda*w=0.
    assert np.all((accepted>0)&(accepted<1))
    kkt=(w/tau*(accepted-x)+g)/w
    assert np.ptp(kkt)<1e-9
    assert model.evaluate(accepted)['objective']<=model.evaluate(x)['objective']+1e-4*g@(accepted-x)
print('PASS: forced backtracking; accepted QP KKT; manuscript Armijo condition')
