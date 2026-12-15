"""Ambient MINI surface FEM, Euler--Oseen states and exact discrete adjoints.

Element bubbles are statically condensed, including their pressure coupling.
All returned velocities are physical u, including prescribed boundary values.
The normal penalty uses continuous P1 normals recovered by local quadratic fits.
"""
from __future__ import annotations
import time
import numpy as np
from scipy import sparse
from scipy.sparse.linalg import splu


def quadrature(order=5):
    x, w = np.polynomial.legendre.leggauss(order)
    x, w = (x+1)/2, w/2
    a, b = np.meshgrid(x, x, indexing='ij')
    wa, wb = np.meshgrid(w, w, indexing='ij')
    p, q = a.ravel(), ((1-a)*b).ravel()
    return np.column_stack((1-p-q, p, q)), (2*wa*wb*(1-a)).ravel()


def recover_vertex_normals(vertices, triangles):
    """Local quadratic graph fits in PCA frames; orient by incident faces."""
    x = np.asarray(vertices, float)
    tri = np.asarray(triangles)
    face = np.cross(x[tri[:, 1]]-x[tri[:, 0]], x[tri[:, 2]]-x[tri[:, 0]])
    orientation = np.zeros_like(x)
    for j in range(3):
        np.add.at(orientation, tri[:, j], face)
    adjacency = [set() for _ in x]
    for face_nodes in tri:
        for node in face_nodes:
            adjacency[node].update(map(int, face_nodes))
    patches = []
    for i in range(len(x)):
        patch = set(adjacency[i])
        for node in list(patch):
            patch.update(adjacency[node])
        patches.append(sorted(patch))
    normals = np.empty_like(x)
    for i, patch in enumerate(patches):
        offsets = x[patch]-x[i]
        _, _, vt = np.linalg.svd(offsets, full_matrices=False)
        uv = offsets @ vt[:2].T
        scale = np.max(np.linalg.norm(uv, axis=1))
        if scale <= 0:
            raise ValueError("Degenerate normal-recovery patch")
        u, v = (uv/scale).T
        design = np.column_stack((u, v, u*u, u*v, v*v))
        coeff, _, rank, _ = np.linalg.lstsq(design, offsets @ vt[2]/scale, rcond=None)
        if rank < 5:
            raise ValueError("Quadratic normal-recovery patch is rank deficient")
        n = vt[2]-coeff[0]*vt[0]-coeff[1]*vt[1]
        if n @ orientation[i] < 0:
            n = -n
        normals[i] = n/np.linalg.norm(n)
    return normals


class SurfaceModel:
    def __init__(self, mesh, config):
        self.mesh, self.config = mesh, config
        self.x = np.asarray(mesh['vertices']); self.tri = np.asarray(mesh['triangles'])
        self.nv, self.ne = len(self.x), len(self.tri)
        self.lam, self.qw = quadrature(config.get('quadrature_order', 5))
        self.N = np.column_stack((self.lam, 27*np.prod(self.lam, axis=1)))
        xe = self.x[self.tri]
        j = np.stack((xe[:,1]-xe[:,0], xe[:,2]-xe[:,0]), axis=2)
        cross = np.cross(j[:,:,0], j[:,:,1]); self.area = np.linalg.norm(cross, axis=1)/2
        self.normal = cross/(2*self.area[:,None]); P = np.eye(3)-np.einsum('ec,ed->ecd',self.normal,self.normal)
        invg = np.linalg.inv(np.einsum('eci,ecj->eij',j,j))
        grads12 = np.einsum('eci,eij->ecj',j,invg)
        self.grad = np.stack((-grads12.sum(axis=2),grads12[:,:,0],grads12[:,:,1]),axis=1)
        nq = len(self.qw)
        self.D = np.empty((self.ne,nq,4,3)); self.D[:,:,:3,:] = self.grad[:,None,:,:]
        l = self.lam
        self.D[:,:,3,:] = 27*np.einsum('qi,eic->eqc',np.column_stack((l[:,1]*l[:,2],l[:,0]*l[:,2],l[:,0]*l[:,1])), self.grad)
        self.wq = self.area[:,None]*self.qw
        self.weights = np.bincount(self.tri.ravel(), weights=np.repeat(self.area/3,3),minlength=self.nv)
        self.surface_area = self.area.sum()
        rr = np.repeat(self.tri,3,axis=1).ravel(); cc = np.tile(self.tri,(1,3)).ravel()
        k3 = self.area[:,None,None]*np.einsum('eic,ejc->eij',self.grad,self.grad)
        m3 = self.area[:,None,None]*(np.ones((3,3))+np.eye(3))[None]/12
        self.phase_stiffness = sparse.coo_matrix((k3.ravel(),(rr,cc)),shape=(self.nv,self.nv)).tocsr()
        self.phase_mass = sparse.coo_matrix((m3.ravel(),(rr,cc)),shape=(self.nv,self.nv)).tocsr()
        self.mass = np.einsum('eq,qa,qb->eab',self.wq,self.N,self.N,optimize=True)
        gg = np.einsum('eq,eqac,eqbc->eab',self.wq,self.D,self.D,optimize=True)
        visc = config['nu']*(np.einsum('ecd,eab->ecadb',P,gg)+np.einsum('eq,eqbc,eqad->ecadb',self.wq,self.D,self.D,optimize=True))
        gd = config['delta_gd']*np.einsum('eq,eqac,eqbd->ecadb',self.wq,self.D,self.D,optimize=True)
        self.recovered_normals = recover_vertex_normals(self.x, self.tri)
        nn = np.einsum('qi,eic->eqc',self.lam,self.recovered_normals[self.tri])
        nn /= np.linalg.norm(nn,axis=2)[:,:,None]; self.smooth_normal_q = nn
        h = np.maximum.reduce([np.linalg.norm(xe[:,1]-xe[:,0],axis=1),np.linalg.norm(xe[:,2]-xe[:,1],axis=1),np.linalg.norm(xe[:,0]-xe[:,2],axis=1)])
        eta = config['c_N']*config['nu']/h**2
        penalty = np.einsum('e,eq,qa,qb,eqc,eqd->ecadb',eta,self.wq,self.N,self.N,nn,nn,optimize=True)
        self.visc = visc.reshape(self.ne,12,12)
        self.stabilization = (gd+penalty).reshape(self.ne,12,12)
        self.massvec = np.einsum('cd,eab->ecadb',np.eye(3),self.mass).reshape(self.ne,12,12)
        self.C = np.einsum('eq,qa,eic->ecai',self.wq,self.N,self.grad,optimize=True).reshape(self.ne,12,3)
        # Retain three nodal velocity components + P1 pressure; eliminate 3 bubbles.
        self.ri = np.array([0,1,2,4,5,6,8,9,10,12,13,14]); self.bi = np.array([3,7,11])
        self.rdof = np.column_stack([self.tri+c*self.nv for c in range(4)])
        self.rows = np.repeat(self.rdof,12,axis=1).ravel(); self.cols = np.tile(self.rdof,(1,12)).ravel()
        self.nret = 4*self.nv
        bnodes = mesh['dirichlet_nodes']
        self.bdof = np.concatenate([bnodes+c*self.nv for c in range(3)])
        free = np.ones(self.nret,bool); free[self.bdof]=False
        self.free=np.flatnonzero(free)
        self.nsteps = int(round(config['T']/config['dt']))
        assert abs(self.nsteps*config['dt']-config['T'])<1e-12
        self._cache = None; self.state_calls=0; self.adjoint_calls=0

    def _phase(self, phi):
        pq = np.einsum('qi,ei->eq',self.lam,phi[self.tri]); c=self.config
        alpha=c['alpha_s']*c['q']*(1-pq)/(c['q']+pq)
        ap=-c['alpha_s']*c['q']*(1+c['q'])/(c['q']+pq)**2
        bm=np.einsum('eq,eq,qa,qb->eab',self.wq,alpha,self.N,self.N,optimize=True)
        phys=self.visc+np.einsum('cd,eab->ecadb',np.eye(3),bm).reshape(self.ne,12,12)
        return phys,ap

    def _convection(self, prev):
        aq=np.einsum('qa,eca->eqc',self.N,prev)
        v=np.einsum('eqc,eqbc->eqb',aq,self.D)
        cv=np.einsum('eq,qa,eqb->eab',self.wq,self.N,v,optimize=True)
        return np.einsum('cd,eab->ecadb',np.eye(3),cv).reshape(self.ne,12,12)

    def _prev_transpose(self,current,adjoint):
        # [d R_n / d u_(n-1)]^T adjoint, including the Oseen advector derivative.
        du=np.einsum('eca,eqad->eqcd',current,self.D)
        zq=np.einsum('qa,eca->eqc',self.N,adjoint)
        val=np.einsum('eqcd,eqc->eqd',du,zq)
        ans=np.einsum('eq,qa,eqd->eda',self.wq,self.N,val,optimize=True)
        ans-=np.einsum('eab,ecb->eca',self.mass,adjoint)/self.config['dt']
        return ans

    def _local_matrix(self,phys,prev):
        L=np.zeros((self.ne,15,15))
        L[:,:12,:12]=phys+self.stabilization+self.massvec/self.config['dt']+self._convection(prev)
        L[:,:12,12:]=self.C; L[:,12:,:12]=self.C.transpose(0,2,1)
        return L

    def _factor(self,L):
        rr=L[:,self.ri][:,:,self.ri]; rb=L[:,self.ri][:,:,self.bi]
        br=L[:,self.bi][:,:,self.ri]; ib=np.linalg.inv(L[:,self.bi][:,:,self.bi])
        schur=rr-np.einsum('eik,ekl,elj->eij',rb,ib,br,optimize=True)
        S=sparse.coo_matrix((schur.ravel(),(self.rows,self.cols)),shape=(self.nret,self.nret)).tocsc()
        Sf=S[self.free][:,self.free]
        lu=splu(Sf,permc_spec=self.config.get('sparse_ordering','COLAMD'))
        return (lu,rb,br,ib,S)

    def _solve(self,factors,localrhs,boundary=None,extra=None,transpose=False):
        lu,rb,br,ib,S=factors
        fr=localrhs[:,self.ri]; fb=localrhs[:,self.bi]
        if transpose:
            bc=np.einsum('eji,ekj,ek->ei',br,ib,fb,optimize=True)
        else:
            bc=np.einsum('eij,ejk,ek->ei',rb,ib,fb,optimize=True)
        rhs=np.bincount(self.rdof.ravel(),weights=(fr-bc).ravel(),minlength=self.nret)
        if extra is not None: rhs+=extra
        ret=np.zeros(self.nret)
        if boundary is not None:
            ret[self.bdof]=boundary; rhs-=S@ret
        ret[self.free]=lu.solve(rhs[self.free],trans='T' if transpose else 'N')
        yr=ret[self.rdof]
        if transpose:
            yb=np.einsum('eji,ej->ei',ib,fb-np.einsum('eji,ej->ei',rb,yr))
        else:
            yb=np.einsum('eij,ej->ei',ib,fb-np.einsum('eij,ej->ei',br,yr))
        local=np.empty((self.ne,15)); local[:,self.ri]=yr; local[:,self.bi]=yb
        return local[:,:12].reshape(self.ne,3,4),ret[3*self.nv:],ret

    def boundary_data(self, t):
        """The concrete port model supplies its velocity and pressure loads."""
        raise NotImplementedError("Use a concrete boundary model, e.g. PaperModel in paper_model.py")

    def state_extra(self, t):
        return None

    def evaluate(self,phi,gradient=True):
        phi=np.asarray(phi,float)
        same=self._cache is not None and np.array_equal(phi,self._cache['phi'])
        if same and (not gradient or 'gradient' in self._cache): return self._cache
        started=time.time(); phys,ap=self._phase(phi); c=self.config; dt=c['dt']
        if not same:
            self.state_calls+=1
            self.progress(f"STATE {self.state_calls} start")
            states=[np.zeros((self.ne,3,4))]; factors=[]; pressures=[]; flow=0.0
            trace = np.zeros((self.nsteps + 1, self.nret))
            for n in range(1,self.nsteps+1):
                fa=self._factor(self._local_matrix(phys,states[-1])); factors.append(fa)
                rhs=np.zeros((self.ne,15)); rhs[:,:12]=np.einsum('eab,ecb->eca',self.mass,states[-1]).reshape(self.ne,12)/dt
                bd,_=self.boundary_data(n*dt)
                u,p,trace[n]=self._solve(fa,rhs,bd,extra=self.state_extra(n*dt))
                states.append(u); pressures.append(p)
                flat=u.reshape(self.ne,12); flow+=.5*dt*np.einsum('ei,eij,ej->',flat,phys,flat,optimize=True)
                if n % 4 == 0 or n == self.nsteps:
                    self.progress(f"STATE {self.state_calls} time step {n}/{self.nsteps}")
            interface=c['gamma']*(.5*c['epsilon']*phi@(self.phase_stiffness@phi)+(self.weights@phi-phi@(self.phase_mass@phi))/c['epsilon'])
            self._cache={'phi':phi.copy(),'objective':float(flow+interface),'flow':float(flow),'interface':float(interface),
                         'states':states,'factors':factors,'pressures':pressures,
                         'velocity':trace[-1,:3*self.nv].reshape(3,self.nv).T,'pressure':pressures[-1]}
            self.add_outlet_objective(self._cache, trace)
            self._cache['state_seconds'] = time.time()-started
            self.progress(f"STATE {self.state_calls} complete: J={flow+interface:.6g} "
                          f"Phi={self._cache['uniformity']:.4g} ({self._cache['state_seconds']:.2f} s)")
        result=self._cache
        if gradient and 'gradient' not in result:
            self.adjoint_calls+=1
            adjoint_started = time.perf_counter()
            self.progress(f"ADJOINT {self.adjoint_calls} start")
            rhsnext=np.zeros((self.ne,3,4)); gq=np.zeros_like(ap)
            for n in range(self.nsteps,0,-1):
                u=result['states'][n]; uf=u.reshape(self.ne,12)
                rhs=np.zeros((self.ne,15)); rhs[:,:12]=(dt*np.einsum('eij,ej->ei',phys,uf)-rhsnext.reshape(self.ne,12))
                adj,_,_=self._solve(result['factors'][n-1],rhs,
                                    extra=result['outlet_state_derivative'][n],transpose=True)
                uq=np.einsum('qa,eca->eqc',self.N,u); zq=np.einsum('qa,eca->eqc',self.N,adj)
                gq+=.5*dt*np.sum(uq*uq,axis=2)-np.sum(uq*zq,axis=2)
                if n>1: rhsnext=self._prev_transpose(u,adj)
                completed = self.nsteps - n + 1
                if completed % 4 == 0 or n == 1:
                    self.progress(f"ADJOINT {self.adjoint_calls} time layer {completed}/{self.nsteps}")
            ge=np.einsum('eq,eq,qi->ei',self.wq,ap*gq,self.lam,optimize=True)
            gr=np.bincount(self.tri.ravel(),weights=ge.ravel(),minlength=self.nv)
            gr+=c['gamma']*c['epsilon']*(self.phase_stiffness@phi)+c['gamma']/c['epsilon']*(self.weights-2*self.phase_mass@phi)
            result['gradient']=gr
            # A completed gradient needs only saved states, not 16 large LU factors.
            result['factors']=None
            result['adjoint_seconds'] = time.perf_counter()-adjoint_started
            self.progress(f"ADJOINT {self.adjoint_calls} complete ({result['adjoint_seconds']:.2f} s)")
        result['evaluation_seconds']=time.time()-started
        return result

    def clear_factors(self):
        self._cache=None

    def diagnostics(self,result):
        u=result['states'][-1]
        uq=np.einsum('qa,eca->eqc',self.N,u)
        div=np.einsum('eca,eqac->eq',u,self.D)
        speed2=np.sum(uq*uq,axis=2); l2=np.sqrt(np.sum(self.wq*speed2))
        smoothn=np.sum(uq*self.smooth_normal_q,axis=2)
        facen=np.einsum('eqc,ec->eq',uq,self.normal)
        mesh=self.mesh
        qi, qo = result['port_flux'][-1,:2].sum(), result['port_flux'][-1,2:].sum()
        _, Q = self.boundary_data(self.config["T"])
        loc=np.einsum('evi,ev->ei',self.C,u.reshape(self.ne,12))
        cont=np.bincount(self.tri.ravel(),weights=loc.ravel(),minlength=self.nv)
        phi=result['phi']; target=self.config.get('fluid_area',self.config['theta']*self.surface_area)
        return {'area':float(self.surface_area),'fluid_area':float(self.weights@phi),'fluid_fraction':float(self.weights@phi/self.surface_area),
                'relative_area_error':float(abs(self.weights@phi-target)/target),'phi_min':float(phi.min()),'phi_max':float(phi.max()),
                'inlet_flux_signed':float(qi),'outlet_flux_signed':float(qo),'flux_imbalance_relative':float(abs(qi+qo)/Q),
                'divergence_L2':float(np.sqrt(np.sum(self.wq*div**2))),'divergence_rms':float(np.sqrt(np.sum(self.wq*div**2)/self.surface_area)),
                'velocity_L2':float(l2),'normal_velocity_L2':float(np.sqrt(np.sum(self.wq*smoothn**2))),
                'normal_velocity_relative_L2':float(np.sqrt(np.sum(self.wq*smoothn**2))/l2),
                'face_normal_velocity_relative_L2':float(np.sqrt(np.sum(self.wq*facen**2))/l2),
                'weak_continuity_residual_linf':float(np.max(np.abs(cont))),
                'pressure_mean':float(self.weights@result['pressure']/self.surface_area),
                'speed_max_quadrature':float(np.sqrt(speed2.max())),'mesh':mesh.get('diagnostic',{})}

