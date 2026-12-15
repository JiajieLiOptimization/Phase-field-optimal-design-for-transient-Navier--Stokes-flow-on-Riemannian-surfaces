# Code and data for reproducibility

**Phase-Field Optimal Design for Transient Navier-Stokes Flow on Riemannian Surfaces**

This archive contains the two numerical experiments in Sections 5.2 and 5.3.
The seven PNG files reproduce the numerical panels of Figures 5.1, 5.2 and 5.4.
Figure 5.3 is an engineering schematic and has no numerical output.

## Quick start

Run the following commands from the directory containing this README.
Use Python 3.10 or later. FreeFem++ is needed only to rerun the first
optimization experiment. The reference calculations used FreeFem++ 4.15.

```sh
python -m pip install -r requirements.txt
python check_results.py
```

The check reads the saved runs and tests phase bounds, prescribed values,
the fluid-area constraint, connectivity and stopping criteria. To verify
file integrity before regenerating plots, run `shasum -a 256 -c SHA256SUMS`
on macOS or `sha256sum -c SHA256SUMS` on Linux.

## Reproduce the figures from saved data

```sh
python geometry/plot_fields.py
python geometry/plot_diagnostics.py
python nozzle/plot_results.py
```

| Figure | Directory | Files |
| --- | --- | --- |
| 5.1 | geometry/figures | polyhedral_speed_three_compact.png |
| 5.2 | geometry/figures | phase_bounds_three_betas.png, fluid_area_error_three_betas.png, stationarity_three_betas.png |
| 5.4 | nozzle/figures | nozzle_surface_velocity.png, nozzle_side_velocity.png, nozzle_convergence.png |

These commands replace the corresponding PNG files. They read the archived
results even if additional runs exist under `runs/`. The phase boundary is
the P1 level set at 0.5. Figure 5.1 interpolates nodal velocities. The
velocity plots in Figure 5.4 include the MINI bubble coefficients. The
fixed vertical scale in the nozzle area-error panel displays the recorded
errors without smoothing. Differences in fonts and library versions may
affect rendering.

## Section 5.2. Geometry-dependent channel connectivity

The planar and saddle patches share a smoothly rounded parameter domain
with corner size 0.03. Each port has a prescribed fluid patch of discrete
area 0.03. The total phase integral is 1.52. All remaining phase nodes
are free. The solver uses 16 time steps of length 0.075 and L-BFGS
memory 20. The reference step for the stationarity check is 0.2.

Add FreeFem++ to PATH or pass its executable with `--freefem`.
Use a new output directory for each run. The commands below use the
interpolated initial designs and trial steps of the manuscript runs.

```sh
python geometry/run.py --beta 0 --tau 0.4 --restart geometry/seed0.txt --out runs/opt_0
python geometry/run.py --beta 1 --tau 2 --restart geometry/seed1.txt --out runs/opt_1
python geometry/run.py --beta 1.5 --tau 8 --restart geometry/seed1p5.txt --out runs/opt_1p5
```

For a two-step state solve without design updates, use the first command
with `--mode smoke` and a separate output directory.

- `geometry/cases.json` identifies the mesh, geometry coefficients and fixed
  nodes for each case in `regenerated_meshes/`. Keep the node order intact.
- `geometry/square_input/` contains only the square meshes and phase fields
  required by `python geometry/transfer.py`. This optional command rebuilds
  the three seed files and the case list. The solver restores feasibility.
- The supplied meshes are sufficient. To generate new meshes in a working
  copy, install the optional Python package `triangle`, move the existing
  `regenerated_meshes/` directory aside, run `python geometry/prepare_meshes.py`
  and then rerun the transfer. A different triangulation requires new solves.
- `geometry/opt_0/`, `opt_1/` and `opt_1p5/` contain the archived histories,
  summaries, nodal snapshots and final flux data used for the comparison.

## Section 5.3. Channel optimization on a nozzle surface

```sh
python nozzle/run_paper.py --mode formal --out runs/nozzle
```

The driver projects the phase seed in `nozzle/mesh_refined.npz` onto the
admissible set on the final mesh (10,464 vertices and 20,684 triangles).
The two inlet and four outlet fluxes are prescribed. The fixed phase regions
include six fluid patches and two solid patches between the outlet pairs.
The phase integral is 3.4891413270679656, based on 22 percent of the smooth
reference area. The method uses 16 physical steps, L-BFGS memory 15 and a
reference step of 0.2. See `nozzle/config.json` for all parameters.

- `nozzle/refined/` contains the archived initial and final fields, port
  fluxes, summary and optimization history. The final data include the
  velocity coefficients at all 17 time levels.
- For a single design update add `--max-iter 1` and use a new output path.
  The optional `--check-gradient` performs a centered finite-difference test.
- `nozzle/prepare_notches.py` regenerates the refined mesh from
  `input_coarse.npz`. Run it only in a working copy as it replaces the mesh.
- For additional algorithm checks, run `python nozzle/check_metric.py` and
  `python nozzle/verify_manuscript_metrics.py`.

## Archived results

| Case | Accepted updates | Final objective | R_upd | R_ref | Components at phi > 0.5 |
| --- | ---: | ---: | ---: | ---: | ---: |
| beta = 0 | 48 | 0.883788915 | 1.2341e-7 | 6.7604e-7 | 2 |
| beta = 1 | 37 | 1.489331428 | 2.7860e-7 | 4.2404e-7 | 2 |
| beta = 1.5 | 47 | 1.777237400 | 4.9399e-7 | 6.2678e-7 | 1 |
| Nozzle | 44 | 1.688757872 | 9.2371e-7 | 4.2016e-7 | 1 |

Counts refer to the final fixed-mesh runs. Both stopping residuals are
below 1e-6. They measure discrete stationarity and provide no bound on
the PDE discretization error. The nonconvex problem can have several
stationary designs. Initialization and numerical libraries can affect
the iteration history.
