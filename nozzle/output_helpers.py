"""Output utilities; uniformity is diagnostic only in the paper model."""
import csv,json
import numpy as np

def save_json(path, data):
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")

def save_result(model, evaluation, summary, out):
    cfg, mesh = model.config, model.mesh
    design, velocity = evaluation["phi"], evaluation["velocity"]
    flux = evaluation["port_flux"]
    t = cfg["dt"]*np.arange(model.nsteps+1)
    nominal = cfg["Q_total"]*np.minimum(1.,t/cfg["ramp_time"])
    flux_error = float(np.max(np.abs(flux.sum(axis=1))))
    inlet_error = float(np.max(np.abs(flux[:,:2]+nominal[:,None]/2.)))
    with (out/"port_flux.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(["t", "I1", "I2", "O1", "O2", "O3", "O4", "net_outward"])
        writer.writerows(np.c_[t, flux, flux.sum(axis=1)])
    diagnostics = model.diagnostics(evaluation)
    summary.update(diagnostics, J=evaluation["base_objective"], flow=evaluation["flow"],
                   interface=evaluation["interface"], uniformity=evaluation["uniformity"],
                   max_flux_error=flux_error, max_inlet_error=inlet_error,
                   state_seconds=evaluation["state_seconds"], adjoint_seconds=evaluation["adjoint_seconds"],
                   linear_solver=model.linear_counts)
    save_json(out/"summary.json", summary)
    np.savez_compressed(out/"final.npz", vertices=mesh["vertices"], triangles=mesh["triangles"],
                        phi=design, velocity=velocity, pressure=evaluation["pressure"],
                        velocity_mini=evaluation["states"], port_flux=flux, time=t)
    model.progress(f"END {summary['exit_reason']}: iterations={summary['iterations']} "
                   f"J={summary['J']:.6g} Phi={summary['uniformity']:.4g} "
                   f"max flux error={flux_error:.3g}")
    if flux_error > 1e-8 or inlet_error > 1e-10:
        raise RuntimeError("Check the discrete boundary fluxes in summary.json.")
