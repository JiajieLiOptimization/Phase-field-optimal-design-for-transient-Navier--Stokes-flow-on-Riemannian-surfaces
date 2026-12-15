"""C2 nozzle geometry and a periodic surface mesh for local ports."""
import numpy as np


def _geometry(config):
    return config.get("geometry", config)


def radius(z, cfg):
    """Return r(z), r'(z) using two quintic smoothstep joins (C2)."""
    g = _geometry(cfg)
    z = np.asarray(z, dtype=float)
    rin, rt, rc = g["r_in"], g["r_throat"], g["r_chamber"]
    za, zt, zc = g["z_inlet_cylinder_end"], g["z_throat"], g["z_chamber_cylinder_start"]
    r = np.full_like(z, rin)
    dr = np.zeros_like(z)
    for lo, hi, rlo, rhi in [(za, zt, rin, rt), (zt, zc, rt, rc)]:
        s = np.clip((z - lo) / (hi - lo), 0.0, 1.0)
        step = s**3 * (10.0 - 15.0*s + 6.0*s*s)
        deriv = 30.0*s*s*(1.0-s)**2 / (hi-lo)
        if g.get("profile", "quintic") == "cinfty":
            # Flat C-infinity transition: a/(a+b), a=exp(-1/s), b=exp(-1/(1-s)).
            interior = (s > 0) & (s < 1)
            safe = np.clip(s, 1e-12, 1-1e-12)
            log_ratio = 1/safe-1/(1-safe)
            value = 1/(1+np.exp(np.clip(log_ratio, -700, 700)))
            step = np.where(interior, value, np.where(s <= 0, 0., 1.))
            deriv = np.where(interior, value*(1-value)*(1/safe**2+1/(1-safe)**2)/(hi-lo), 0.)
        mask = (z >= lo) & (z <= hi)
        r = np.where(mask, rlo+(rhi-rlo)*step, r)
        dr = np.where(mask, (rhi-rlo)*deriv, dr)
    r = np.where(z >= zc, rc, r)
    return r, dr


def _axial_layers(g, nz):
    """Equidistribute meridian arclength, keeping joins and fluid bands exact."""
    length = g["L"]
    band = g["fixed_band_width"]
    knots = np.unique([0.0, band, g["z_inlet_cylinder_end"], g["z_throat"],
                       g["z_chamber_cylinder_start"], length-band, length])
    dense = np.linspace(0, length, 20001)
    _, rp = radius(dense, g)
    ds = np.sqrt(1+rp*rp)
    arc = np.r_[0.0, np.cumsum((ds[1:]+ds[:-1])*np.diff(dense)/2)]
    knot_arc = np.interp(knots, dense, arc)
    seglen = np.diff(knot_arc)
    # Two layers in each end cylinder ensure boundary-adjacent faces are cylindrical.
    minimum = np.ones(len(seglen), dtype=int)
    minimum[0] = minimum[-1] = 2
    if nz < minimum.sum():
        raise ValueError(f"nz must be at least {minimum.sum()}")
    extra = nz-minimum.sum()
    quotas = extra*seglen/seglen.sum()
    counts = minimum+np.floor(quotas).astype(int)
    for i in np.argsort(-(quotas-np.floor(quotas)))[:nz-counts.sum()]:
        counts[i] += 1
    layers = [knots[0]]
    for j, n in enumerate(counts):
        targets = np.linspace(knot_arc[j], knot_arc[j+1], n+1)[1:]
        zz = np.interp(targets, arc, dense)
        zz[-1] = knots[j+1]
        layers.extend(zz)
    return np.asarray(layers)


def make_mesh(config, mesh_config=None):
    """Build outward-oriented triangles and true face outward conormals.

    Main fields: vertices, triangles, z, theta, fixed_mask, normal,
    meridian_tangent, boundary_edges, boundary_conormals, inlet_nodes,
    outlet_nodes, inlet_edges, outlet_edges, diagnostic.
    """
    g = _geometry(config)
    mc = mesh_config if mesh_config is not None else config.get("mesh", {})
    if "main" in mc:
        mc = mc["main"]
    nz, nt = int(mc.get("nz", 32)), int(mc.get("ntheta", 64))
    if nt < 8:
        raise ValueError("ntheta must be at least 8")
    if not (0 < g["r_throat"] < min(g["r_in"],g["r_chamber"])):
        raise ValueError("An internal positive throat smaller than both end radii is required")
    if not (0 < g["z_inlet_cylinder_end"] < g["z_throat"] < g["z_chamber_cylinder_start"] < g["L"]):
        raise ValueError("Invalid order of axial geometry joins")
    layers = _axial_layers(g, nz)
    # Insert centers, endpoints and quarter points for narrow arc profiles.
    base = np.arange(nt) * (2*np.pi/nt)
    angular = list(base)
    for ports in config["ports"].values():
        for port in ports:
            center, width = np.deg2rad([port["center_deg"], port["width_deg"]])
            angular.extend(np.mod(center + width*np.linspace(-.5, .5, 5), 2*np.pi))
    grid = np.sort(np.asarray(angular))
    grid = grid[np.r_[True, np.diff(grid) > 1e-9]]
    grid = grid[grid < 2*np.pi-1e-9]
    nt = len(grid)
    theta = np.tile(grid, nz+1)
    z = np.repeat(layers, nt)
    r, rp = radius(z, g)
    cs, sn = np.cos(theta), np.sin(theta)
    xyz = np.column_stack((r*cs, r*sn, z))
    denom = np.sqrt(1+rp*rp)
    normal = np.column_stack((cs, sn, -rp))/denom[:,None]
    tangent = np.column_stack((rp*cs, rp*sn, np.ones_like(z)))/denom[:,None]
    tris = []
    for j in range(nz):
        for k in range(nt):
            a = j*nt+k
            d = j*nt+(k+1)%nt
            b = (j+1)*nt+k
            c = (j+1)*nt+(k+1)%nt
            tris.extend(([a,c,b],[a,d,c]) if j%2 == 0 else ([a,d,b],[b,d,c]))
    tris = np.asarray(tris, dtype=np.int64)
    tv = xyz[tris]
    crosses = np.cross(tv[:,1]-tv[:,0],tv[:,2]-tv[:,0])
    areas = np.linalg.norm(crosses,axis=1)/2
    face_normal = crosses/(2*areas[:,None])
    if np.any(np.einsum("ij,ij->i", face_normal, normal[tris].mean(axis=1)) <= 0):
        raise ValueError("Inconsistent triangle orientation")
    # Count edges and keep the orientation of the sole incident boundary face.
    directed = np.concatenate((tris[:,[0,1]],tris[:,[1,2]],tris[:,[2,0]]),axis=0)
    owners = np.tile(np.arange(len(tris)),3)
    keys = np.sort(directed,axis=1)
    unique_edges, first, counts = np.unique(keys,axis=0,return_index=True,return_counts=True)
    if np.any(counts > 2):
        raise ValueError("Nonmanifold mesh edge")
    boundary = directed[first[counts == 1]]
    bowners = owners[first[counts == 1]]
    bvec = xyz[boundary[:,1]]-xyz[boundary[:,0]]
    blength = np.linalg.norm(bvec,axis=1)
    bconormal = np.cross(bvec/blength[:,None],face_normal[bowners])
    inlet_edges = np.flatnonzero(np.all(np.isclose(z[boundary],0.0),axis=1))
    outlet_edges = np.flatnonzero(np.all(np.isclose(z[boundary],g["L"]),axis=1))
    if len(boundary) != 2*nt or len(inlet_edges) != nt or len(outlet_edges) != nt:
        raise ValueError("Unexpected boundary: seam may not be closed")
    if np.max(np.abs(bconormal[inlet_edges]+[0,0,1])) > 1e-10 or np.max(np.abs(bconormal[outlet_edges]-[0,0,1])) > 1e-10:
        raise ValueError("End faces must lie in their cylindrical portions")
    edge_lengths = np.linalg.norm(xyz[unique_edges[:,1]]-xyz[unique_edges[:,0]],axis=1)
    lumped_weights = np.bincount(tris.ravel(),weights=np.repeat(areas/3,3),minlength=len(xyz))
    fixed_mask = np.zeros(len(xyz), dtype=bool)
    target = config["theta"] * areas.sum()
    # Independent high-order 1D area reference, not used to redefine the FE budget.
    from numpy.polynomial.legendre import leggauss
    gx, gw = leggauss(100)
    true_area = 0.0
    joins = [0,g["z_inlet_cylinder_end"],g["z_throat"],g["z_chamber_cylinder_start"],g["L"]]
    for lo,hi in zip(joins[:-1],joins[1:]):
        zz = lo+(gx+1)*(hi-lo)/2
        rr, dr = radius(zz,g)
        true_area += np.dot(gw,2*np.pi*rr*np.sqrt(1+dr*dr))*(hi-lo)/2
    eps = config.get("epsilon",config.get("physics",{}).get("epsilon",.1))
    diag = {"nz":nz,"ntheta":nt,"vertices":len(xyz),"triangles":len(tris),
            "unique_edges":len(unique_edges),"boundary_edges":len(boundary),
            "boundary_components":2,"seam_duplicate_nodes":0,
            "euler_characteristic":int(len(xyz)-len(unique_edges)+len(tris)),
            "area":float(areas.sum()),"smooth_area_reference":float(true_area),
            "area_geometry_relative_error":float(abs(areas.sum()-true_area)/true_area),
            "edge_length_min":float(edge_lengths.min()),"edge_length_median":float(np.median(edge_lengths)),
            "edge_length_max":float(edge_lengths.max()),
            "nominal_obstacle_interface_width":float(np.pi*eps/np.sqrt(2)),
            "interface_width_over_max_edge":float(np.pi*eps/(np.sqrt(2)*edge_lengths.max())),
            "inlet_boundary_length":float(blength[inlet_edges].sum()),
            "outlet_boundary_length":float(blength[outlet_edges].sum()),
            "inlet_conormal_error":float(np.max(np.abs(bconormal[inlet_edges]+[0,0,1]))),
            "outlet_conormal_error":float(np.max(np.abs(bconormal[outlet_edges]-[0,0,1]))),
            "normal_tangent_dot_max":float(np.max(np.abs((normal*tangent).sum(axis=1)))),
            "fixed_nodal_basis_area":float(lumped_weights[fixed_mask].sum()),
            "fixed_nodal_basis_area_fraction":float(lumped_weights[fixed_mask].sum()/areas.sum()),
            "target_fluid_area":float(target)}
    inlet_nodes = np.arange(nt,dtype=np.int64)
    outlet_nodes = np.arange(nz*nt,(nz+1)*nt,dtype=np.int64)
    return dict(vertices=xyz,triangles=tris,z=z,theta=theta,nz=nz,ntheta=nt,
                axial_layers=layers,normal=normal,meridian_tangent=tangent,
                fixed_mask=fixed_mask,boundary_edges=boundary,boundary_conormals=bconormal,
                boundary_lengths=blength,boundary_face_indices=bowners,
                inlet_nodes=inlet_nodes,outlet_nodes=outlet_nodes,
                inlet_edges=inlet_edges,outlet_edges=outlet_edges,
                triangle_areas=areas,face_normals=face_normal,weights=lumped_weights,
                diagnostic=diag)


def initial_design(mesh, weights, config):
    """Feasible small modal perturbation with prescribed fluid pads."""
    weights = np.asarray(weights, dtype=float)
    fixed = mesh["fixed_mask"]
    target = config.get("fluid_area", config["theta"] * weights.sum())
    value = (target - weights[fixed].sum()) / weights[~fixed].sum()
    if not 0 < value < 1:
        raise ValueError("The local fluid pads leave no feasible uniform initial field")
    phase = np.full(len(weights), value)
    phase[fixed] = 1.0
    coordinate = mesh['z'] / config['geometry']['L']
    angles = mesh['theta']
    phase += .01 * np.sin(np.pi*coordinate) * np.cos(2*angles)
    lower, upper = -2., 2.
    for _ in range(90):
        shift = (lower+upper)/2
        trial = np.clip(phase+shift,0.,1.)
        trial[fixed] = 1.
        if weights@trial < target:
            lower = shift
        else:
            upper = shift
    phase = np.clip(phase+(lower+upper)/2,0.,1.)
    phase[fixed] = 1.
    return phase
