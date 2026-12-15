"""Port layout helper; paper_model.py replaces open nodes with prescribed profiles."""
import numpy as np

from adaptive_geometry import make_mesh


def angular_offset(angles, center):
    return (angles-center+np.pi) % (2*np.pi) - np.pi


def port_mesh(config, mesh_name):
    specs = config["ports"]
    for side, count in (("inlet", 2), ("outlet", 4)):
        entries = specs[side]
        if len(entries) != count:
            raise ValueError(f"Expected {count} {side} arcs.")
        for i, port in enumerate(entries):
            center, width = np.deg2rad([port["center_deg"], port["width_deg"]])
            if not (np.isfinite(center) and 0 < width < np.pi):
                raise ValueError("Use finite center angles and full widths in (0, 180) degrees.")
            for previous in entries[:i]:
                old_center, old_width = np.deg2rad([previous["center_deg"], previous["width_deg"]])
                if abs(angular_offset(center, old_center)) <= (width+old_width)/2+1e-9:
                    raise ValueError(f"Arcs on the {side} rim must be separated.")
    mesh = make_mesh(config, config["mesh"][mesh_name])
    boundary = mesh["boundary_edges"]
    nv = len(mesh["vertices"])
    unit_velocity = np.zeros((nv, 3))
    flux_rows = np.zeros((6, 4*nv))
    fixed = np.zeros(nv, dtype=bool)
    open_nodes = []
    records = []
    g = config["geometry"]
    for side, sign, label in (("inlet", -1, "I"), ("outlet", 1, "O")):
        rim = mesh[f"{side}_nodes"]
        rim_edges = mesh[f"{side}_edges"]
        band = mesh["z"] <= g["fixed_band_width"]+1e-10 if sign < 0 else (
            mesh["z"] >= g["L"]-g["fixed_band_width"]-1e-10)
        for i, port in enumerate(specs[side]):
            center, width = np.deg2rad([port["center_deg"], port["width_deg"]])
            distance = np.abs(angular_offset(mesh["theta"], center))
            arc = distance <= width/2+1e-9
            nodes = rim[arc[rim]]
            edges = rim_edges[arc[boundary[rim_edges]].all(axis=1)]
            inside = nodes[distance[nodes] < width/2-1e-9]
            if not len(inside) or len(edges) < 2:
                raise ValueError(f"{label}{i+1} does not resolve on the angular mesh.")
            fixed |= arc & band
            row = flux_rows[len(records)]
            conormals = mesh["boundary_conormals"][edges]
            lengths = mesh["boundary_lengths"][edges]
            for component in range(3):
                np.add.at(row, boundary[edges].ravel()+component*nv,
                          np.repeat(.5*lengths*conormals[:, component], 2))
            if sign < 0:
                profile = np.zeros_like(unit_velocity)
                profile[inside] = (np.cos(np.pi*distance[inside]/width)**2)[:, None] * (
                    mesh["meridian_tangent"][inside])
                integral = row[:3*nv] @ profile.T.ravel()
                unit_velocity += profile * (-.5/integral)
            else:
                open_nodes.extend(inside)
            records.append(dict(name=f"{label}{i+1}", center_deg=float(port["center_deg"]),
                                width_deg=float(port["width_deg"]), edges=edges, nodes=nodes))
    rim_nodes = np.r_[mesh["inlet_nodes"], mesh["outlet_nodes"]]
    mesh.update(dirichlet_nodes=np.setdiff1d(rim_nodes, open_nodes), fixed_mask=fixed,
                port_flux_rows=flux_rows, ports=records, unit_velocity=unit_velocity)
    for row in flux_rows[:2]:
        if abs(row[:3*nv] @ unit_velocity.T.ravel()+.5) > 1e-12:
            raise ValueError("Discrete inlet flux normalization failed.")
    mesh["diagnostic"]["fixed_nodal_basis_area"] = float(mesh["weights"][fixed].sum())
    mesh["diagnostic"]["fixed_nodal_basis_area_fraction"] = float(
        mesh["weights"][fixed].sum()/mesh["weights"].sum())
    return mesh

