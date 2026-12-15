"""Independent dense BFGS comparison, SPD and restricted inverse checks."""
import json
import numpy as np
from scipy import sparse
from paper_metric import paper_hessian
rng=np.random.default_rng(72);n=8;w=rng.uniform(.4,1.2,n)
D=np.eye(n)-np.eye(n,k=1);K=sparse.csc_matrix(D.T@D)
A=rng.normal(size=(n,n));A=A.T@A+np.eye(n)
pairs=[]
for _ in range(3):
 s=rng.normal(size=n);y=A@s
 pairs.append((np.sqrt(w)*s,y/np.sqrt(w)))
errors=[]
for tau in [1.,.1,.01]:
 base=np.diag(w/tau)+.002*K.toarray();dense=base.copy()
 for s0,y0 in pairs:
  s,y=s0/np.sqrt(w),y0*np.sqrt(w);v=dense@s
  dense+=np.outer(y,y)/(s@y)-np.outer(v,v)/(s@v)
 h=paper_hessian(w,K,pairs,tau,.002)
 compact=np.column_stack([h@np.eye(n)[:,i] for i in range(n)])
 matrix_error=np.max(abs(compact-dense));assert matrix_error<1e-10
 assert np.linalg.eigvalsh(compact).min()>0
 ids=np.array([1,2,4,5,7]);rhs=rng.normal(size=(len(ids),2))
 solve=h.restricted_solver(ids);error=np.max(abs(dense[np.ix_(ids,ids)]@solve(rhs)-rhs));assert error<1e-10
 errors.append(dict(tau=tau,dense_bfgs_error=float(matrix_error),restricted_inverse_error=float(error)))
print(json.dumps(errors,indent=2))
