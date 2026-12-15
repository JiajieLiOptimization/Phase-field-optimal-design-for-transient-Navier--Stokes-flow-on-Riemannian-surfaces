"""Sparse lumped-mass/interface metric with exact compact BFGS updates."""
import numpy as np
from scipy import sparse
from scipy.sparse.linalg import splu

class SparseLowRank:
    def __init__(self, base, columns=None, signs=None):
        self.base = sparse.csc_matrix(base)
        self.columns = np.empty((base.shape[0],0)) if columns is None else columns
        self.signs = np.empty(0) if signs is None else np.asarray(signs)
    def __matmul__(self,x):
        return self.base@x + self.columns@(self.signs*(self.columns.T@x))
    def diag(self):
        return self.base.diagonal()+(self.columns**2)@self.signs
    def restricted_solver(self,indices):
        factor = splu(self.base[indices][:,indices].tocsc())
        u = self.columns[indices]
        if not u.shape[1]:return factor.solve
        bu = factor.solve(u)
        core = np.diag(self.signs)+u.T@bu
        def solve(rhs):
            v = factor.solve(rhs)
            return v-bu@np.linalg.solve(core,u.T@v)
        return solve


def paper_hessian(weights, stiffness, pairs, step, gamma_epsilon):
    """B0(tau)=M_lumped/tau+gamma*epsilon*K, followed by BFGS.

    Stored pairs use lumped-L2 coordinates; convert both primal and dual
    vectors to physical nodal coordinates before applying the updates.
    """
    root = np.sqrt(weights)
    base = sparse.diags(weights/step,format='csc')+gamma_epsilon*stiffness
    metric = SparseLowRank(base)
    columns,signs = [],[]
    for scaled_s,scaled_y in pairs:
        s,y = scaled_s/root,scaled_y*root
        bs = metric@s
        sbs,sy = float(s@bs),float(s@y)
        if sbs<=1e-24 or sy<=1e-24:continue
        columns.extend([bs/np.sqrt(sbs),y/np.sqrt(sy)])
        signs.extend([-1.,1.])
        metric = SparseLowRank(base,np.column_stack(columns),np.array(signs))
    return metric
