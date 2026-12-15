"""Check the archived numerical experiments without rerunning the PDE solves."""
import json
from pathlib import Path
import subprocess
import sys

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

from geometry.mesh_io import readmesh

root = Path(__file__).resolve().parent
geometry = root / "geometry"
cases = json.loads((geometry / "cases.json").read_text())
expected = {0: (48, 2), 1: (37, 2), 1.5: (47, 1)}
assert len(cases) == 3 and {case["beta"] for case in cases} == set(expected)

for case in cases:
    beta = case["beta"]
    updates, components = expected[beta]
    folder = geometry / ("opt_" + case["tag"])
    stem = folder / case["prefix"]
    summary = dict(line.split() for line in Path(f"{stem}_summary.txt").read_text().splitlines())
    hist = np.genfromtxt(f"{stem}_history.csv", names=True, delimiter=",")
    assert summary["converged"] == "1" and int(summary["iterations"]) == updates
    assert np.array_equal(hist["iteration"], np.arange(updates + 1))
    assert np.isclose(hist["objective"][-1], float(summary["objective"]), atol=1e-12, rtol=0)
    assert 0 <= hist["stationarity"][-1] <= 1e-6
    assert 0 <= float(summary["verified_stationarity"]) <= 1e-6
    mesh = readmesh(geometry / case["mesh"])
    mask = np.loadtxt(geometry / case["mask"], skiprows=1)[:, 2].astype(bool)
    for snapshot in folder.glob("*_nodes.csv"):
        data = np.genfromtxt(snapshot, names=True, delimiter=",")
        np.testing.assert_allclose(np.c_[data["x"], data["y"]], mesh["Vertices"][:, :2], atol=1e-10)
        phi = data["phi"]
        assert phi.min() >= -1e-12 and phi.max() <= 1 + 1e-12
        assert np.max(np.abs(phi[mask] - 1)) < 1e-12
        assert abs(data["mass"] @ phi - 1.52) < 1e-12
    final = np.genfromtxt(f"{stem}_final_nodes.csv", names=True, delimiter=",")
    assert np.max(np.abs(hist["volume"] * final["mass"].sum() - 1.52)) < 1e-12
    tri = mesh["Triangles"][:, :3].astype(int) - 1
    i, j = tri.ravel(), np.roll(tri, -1, axis=1).ravel()
    graph = coo_matrix((np.ones(len(i)), (i, j)), shape=(len(final), len(final))).tocsr()
    fluid = final["phi"] > 0.5
    nc = connected_components(graph[fluid][:, fluid], directed=False, return_labels=False)
    assert nc == components
    print(f"beta={beta}: {updates} updates, {nc} fluid components", flush=True)

nozzle = root / "nozzle"
output = subprocess.check_output([sys.executable, str(nozzle / "check_final.py")], text=True)
report = json.loads(output)
assert report["converged"] and report["iterations"] == 44
assert report["maximum_area_error"] < 1e-12
for threshold in ("0.4", "0.5", "0.6"):
    assert report[threshold]["components"] == 1 and report[threshold]["all_ports_connected"]
print("Nozzle: 44 updates, all six ports connected.")
print("All reference checks passed.")
