"""Full-Dirichlet counterpart of the manuscript's discrete state and adjoint.

Both inlet and outlet profiles are prescribed and flux balanced. Pressure
has zero area mean. Outlet uniformity is diagnostic only, never an objective
or constraint. The original mixed-outlet implementation is kept separately.
"""
import numpy as np
from scipy import sparse
from port_layout import port_mesh, angular_offset
from linear_solver import ReusedLUSurfaceModel, TimeLayerSolve


def paper_mesh(config, level):
    mesh = port_mesh(config, level)
    nv = len(mesh['vertices'])
    # The existing inlet profiles each carry -1/2 of unit total flow.
    for j, port in enumerate(config['ports']['outlet']):
        center, width = np.deg2rad([port['center_deg'], port['width_deg']])
        d = np.abs(angular_offset(mesh['theta'], center))
        inside = mesh['outlet_nodes'][d[mesh['outlet_nodes']] < width/2-1e-9]
        profile = np.zeros((nv, 3))
        profile[inside] = np.cos(np.pi*d[inside]/width)[:, None]**2 * mesh['meridian_tangent'][inside]
        integral = mesh['port_flux_rows'][j+2, :3*nv] @ profile.T.ravel()
        if integral <= 0:
            raise ValueError('Unresolved or reversed outlet profile')
        mesh['unit_velocity'] += profile*(.25/integral)
    # Small positive-area rounded pads replace the previous rectangular bands.
    fixed = np.zeros(nv, dtype=bool)
    for side, entries in config['ports'].items():
        distance_z = mesh['z'] if side == 'inlet' else config['geometry']['L']-mesh['z']
        for port in entries:
            angle = np.abs(angular_offset(mesh['theta'], np.deg2rad(port['center_deg'])))
            b = np.deg2rad(port['width_deg']/2 + config['rounded_pads']['angular_margin_deg'])
            fixed |= (distance_z/config['rounded_pads']['axial_radius'])**2+(angle/b)**2 <= 1+1e-12
    solid = np.zeros(nv, dtype=bool)
    notch = config.get('solid_notches')
    if notch:
        dz = config['geometry']['L']-mesh['z']
        for center in notch['centers_deg']:
            angle = np.abs(angular_offset(mesh['theta'], np.deg2rad(center)))
            solid |= (dz/notch['axial_radius'])**2+(angle/np.deg2rad(notch['angular_radius_deg']))**2 <= 1+1e-12
    assert not np.any(fixed & solid)
    mesh['fixed_fluid_mask'] = fixed.copy()
    mesh['fixed_solid_mask'] = solid
    mesh['fixed_mask'] = fixed | solid
    mesh['fixed_phase_values'] = np.where(solid, 0., 1.)
    mesh['diagnostic']['fixed_fluid_nodal_basis_area'] = float(mesh['weights'][fixed].sum())
    mesh['diagnostic']['fixed_solid_nodal_basis_area'] = float(mesh['weights'][solid].sum())

    mesh['dirichlet_nodes'] = np.r_[mesh['inlet_nodes'], mesh['outlet_nodes']]
    assert abs((mesh['port_flux_rows'][:, :3*nv] @ mesh['unit_velocity'].T.ravel()).sum()) < 1e-12
    # Pressure RHS: integral_boundary q_h (g_h . mu_h), with exact edge P1 mass.
    load = np.zeros(nv)
    edge_mass = np.array([[2., 1.], [1., 2.]])/6.
    for nodes, length, mu in zip(mesh['boundary_edges'], mesh['boundary_lengths'], mesh['boundary_conormals']):
        np.add.at(load, nodes, length*(edge_mass @ (mesh['unit_velocity'][nodes] @ mu)))
    mesh['pressure_boundary_load'] = load
    config.setdefault('fluid_area', config['theta']*mesh['diagnostic']['smooth_area_reference'])
    mesh['diagnostic']['target_fluid_area'] = config['fluid_area']
    mesh['diagnostic']['boundary_mode'] = 'full_dirichlet'
    return mesh


class _MeanZeroFactor:
    """Solve the augmented mean constraint and expose the original free block."""
    def __init__(self, factor, owner):
        self.factor, self.owner = factor, owner
    def solve(self, rhs, trans='N'):
        extended = np.concatenate((rhs, np.zeros(1)))
        answer = self.factor.solve(extended, trans=trans)
        self.owner.max_gauge_multiplier = max(self.owner.max_gauge_multiplier, abs(float(answer[-1])))
        return answer[:-1]


class PaperModel(ReusedLUSurfaceModel):
    def __init__(self, mesh, config, progress=lambda s: None):
        super().__init__(mesh, config)
        self.progress = progress
        self.fixed_phase_values = mesh.get("fixed_phase_values", np.ones(self.nv))
        self.max_gauge_multiplier = 0.
        # C remains integral grad(q).u, exactly as in the manuscript.

    def boundary_data(self, t):
        amplitude = self.config['Q_total']*min(t/self.config['ramp_time'], 1.)
        nodal = self.mesh['unit_velocity'][self.mesh['dirichlet_nodes']]
        return amplitude*nodal.T.ravel(), amplitude

    def state_extra(self, t):
        _, amplitude = self.boundary_data(t)
        load = np.zeros(self.nret)
        load[3*self.nv:] = amplitude*self.mesh['pressure_boundary_load']
        return load

    def _factor(self, local):
        rr = local[:, self.ri][:, :, self.ri]
        rb = local[:, self.ri][:, :, self.bi]
        br = local[:, self.bi][:, :, self.ri]
        inverse = np.linalg.inv(local[:, self.bi][:, :, self.bi])
        condensed = rr-np.einsum('eik,ekl,elj->eij',rb,inverse,br,optimize=True)
        assembled = sparse.coo_matrix((condensed.ravel(),(self.rows,self.cols)),shape=(self.nret,self.nret)).tocsc()
        mean = np.r_[np.zeros(3*self.nv), self.weights][self.free]
        mean /= self.surface_area
        free_matrix = assembled[self.free][:, self.free]
        column = sparse.csc_matrix(mean[:, None])
        augmented = sparse.bmat([[free_matrix,column],[column.T,None]],format='csc')
        if self.preconditioner is None:
            self.preconditioner = self.direct_factor(augmented)
            factor = self.preconditioner
        else:
            factor = TimeLayerSolve(augmented,self.preconditioner,self)
        return _MeanZeroFactor(factor,self),rb,br,inverse,assembled

    def add_outlet_objective(self, result, trace):
        flux = trace @ self.mesh['port_flux_rows'].T
        target = self.config['Q_total']/4
        active = int(np.floor(self.config['ramp_time']/self.config['dt']+1e-9))+1
        uniformity = np.sqrt(np.mean((flux[active:,2:]/target-1.)**2))
        result.update(base_objective=result['objective'], uniformity=float(uniformity),
                      port_flux=flux, outlet_state_derivative=np.zeros_like(trace))

    def diagnostics(self, result):
        report = super().diagnostics(result)
        u = result['states'][-1]
        local = np.einsum('evi,ev->ei',self.C,u.reshape(self.ne,12))
        continuity = np.bincount(self.tri.ravel(),weights=local.ravel(),minlength=self.nv)
        continuity -= self.state_extra(self.config['T'])[3*self.nv:]
        report.update(weak_continuity_residual_linf=float(np.max(np.abs(continuity))),
                      max_gauge_multiplier=self.max_gauge_multiplier,
                      boundary_mode='full_dirichlet', outlet_uniformity_constraint=False)
        return report
