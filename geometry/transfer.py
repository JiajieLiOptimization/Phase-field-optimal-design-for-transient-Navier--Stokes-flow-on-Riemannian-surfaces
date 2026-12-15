"""Transfer the archived phase fields to the rounded meshes as warm starts."""
from pathlib import Path
import json
import numpy as np
from matplotlib.tri import LinearTriInterpolator, Triangulation
from mesh_io import readmesh

root = Path(__file__).resolve().parent
original = root / 'square_input'
cases = json.loads((root / 'regenerated_meshes' / 'cases.json').read_text())
for case in cases:
    mesh = case['mesh']
    case.update({key: 'regenerated_meshes/' + case[key] for key in ('mesh', 'geometry', 'mask')})
    old_mesh = readmesh(original / 'meshes' / mesh)
    phase = np.loadtxt(original / 'reference' / (case['prefix'] + '_final_phase.txt'), skiprows=1)
    xy = old_mesh['Vertices'][:, :2]
    assert np.allclose(xy, phase[:, :2])
    triangulation = Triangulation(*xy.T, old_mesh['Triangles'][:, :3].astype(int)-1)
    new_xy = readmesh(root / case['mesh'])['Vertices'][:, :2]
    values = LinearTriInterpolator(triangulation, phase[:, 2])(*new_xy.T)
    assert not np.ma.getmaskarray(values).any()
    np.savetxt(root / ('seed' + case['tag'] + '.txt'), np.c_[new_xy, values],
               header=str(len(new_xy)), comments='', fmt='%.17g')
(root / 'cases.json').write_text(json.dumps(cases, indent=2))
