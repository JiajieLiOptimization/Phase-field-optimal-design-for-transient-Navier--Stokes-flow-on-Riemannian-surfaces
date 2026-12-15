"""Feasible L-BFGS / primal-dual active-set phase-field optimization.

The model supplies *Euclidean* reduced gradients, lumped surface weights,
and the consistent P1 phase stiffness matrix. No PDE approximation is made
in this module. The reference residual is the unaccelerated, implicit-
interface obstacle mapping stated in manuscript_NS.tex.
"""
from __future__ import annotations

import csv
import json
import os
import time
from pathlib import Path

import numpy as np
from scipy import sparse
from scipy.sparse.linalg import splu
from paper_metric import SparseLowRank, paper_hessian


class QPFailure(RuntimeError):
    pass


class DiagonalLowRank:
    """SPD limited-memory BFGS Hessian D + U diag(signs) U.T."""

    def __init__(self, diagonal, columns=None, signs=None):
        self.diagonal = np.asarray(diagonal, float)
        self.columns = np.empty((len(self.diagonal), 0)) if columns is None else columns
        self.signs = np.empty(0) if signs is None else np.asarray(signs, float)
        self.shape = (len(self.diagonal), len(self.diagonal))

    def __matmul__(self, x):
        if np.ndim(x) == 1:
            return self.diagonal * x + self.columns @ (self.signs * (self.columns.T @ x))
        return self.diagonal[:, None] * x + self.columns @ (self.signs[:, None] * (self.columns.T @ x))

    def diag(self):
        return self.diagonal + (self.columns ** 2) @ self.signs

    def restricted_solver(self, indices):
        invd = 1.0 / self.diagonal[indices]
        u = self.columns[indices, :]
        if not u.shape[1]:
            return lambda rhs: invd[:, None] * rhs if rhs.ndim == 2 else invd * rhs
        du = invd[:, None] * u
        core = np.diag(self.signs) + u.T @ du

        def solve(rhs):
            drhs = invd[:, None] * rhs if rhs.ndim == 2 else invd * rhs
            return drhs - du @ np.linalg.solve(core, u.T @ drhs)
        return solve


def _diagonal(h):
    return h.diag() if isinstance(h, (DiagonalLowRank, SparseLowRank)) else h.diagonal()


def _solver(h, indices):
    if isinstance(h, (DiagonalLowRank, SparseLowRank)):
        return h.restricted_solver(indices)
    lu = splu(h[indices][:, indices].tocsc())
    return lu.solve


def project_feasible(x, fixed, weights, target, tolerance=2e-14, fixed_values=None):
    """Lumped L2 projection onto box, fixed fluid nodes, and total area."""
    x, fixed, weights = np.asarray(x, float), np.asarray(fixed, bool), np.asarray(weights, float)
    free = ~fixed
    values = np.ones_like(x) if fixed_values is None else np.asarray(fixed_values, float)
    prescribed = float(weights[fixed] @ values[fixed])
    if target < prescribed - tolerance or target > prescribed + weights[free].sum() + tolerance:
        raise ValueError("Fixed-fluid bands make the prescribed area infeasible")
    result = np.ones_like(x)
    result[fixed] = values[fixed]
    if not free.any():
        if abs(target - prescribed) > tolerance:
            raise ValueError("No free design nodes for requested area")
        return result
    remaining = target - prescribed
    if remaining <= tolerance:
        result[free] = 0.0
        return result
    if weights[free].sum() - remaining <= tolerance:
        return result
    left, right = float(x[free].min() - 1.0), float(x[free].max())
    for _ in range(100):
        shift = 0.5 * (left + right)
        area = weights[free] @ np.clip(x[free] - shift, 0.0, 1.0)
        if area > remaining:
            left = shift
        else:
            right = shift
    result[free] = np.clip(x[free] - 0.5 * (left + right), 0.0, 1.0)
    return result


def solve_obstacle_qp(h, b, fixed, weights, target, initial, max_iter=120,
                      tolerance=2e-11, fixed_values=None):
    """PDAS solve of min .5*x'H*x-b'x, box and one weighted equality.

    A feasible primal active-set safeguard handles rare PDAS set cycles.
    Returned KKT residual is measured after diagonal scaling, with fixed
    nodes excluded. The sparse/compact Hessian remains positive definite.
    """
    b = np.asarray(b, float)
    weights = np.asarray(weights, float)
    fixed = np.asarray(fixed, bool)
    values = np.ones_like(b) if fixed_values is None else np.asarray(fixed_values, float)
    x = project_feasible(initial, fixed, weights, target, fixed_values=values)
    diagonal = np.maximum(_diagonal(h), 1e-30)
    multiplier = 0.0
    last_sets = []

    def restricted_solve(lower, upper):
        active = lower | upper | fixed
        free_indices = np.flatnonzero(~active)
        active_values = np.zeros_like(x)
        active_values[upper] = 1.0
        active_values[fixed] = values[fixed]
        remaining = target - weights @ active_values
        if not len(free_indices):
            return None
        if remaining < -1e-10 or remaining > weights[free_indices].sum() + 1e-10:
            return None
        solve = _solver(h, free_indices)
        rhs = (b - h @ active_values)[free_indices]
        # Scale the equality to keep its Schur complement well conditioned.
        wf = weights[free_indices]
        scale = np.linalg.norm(wf)
        a = wf / scale
        solutions = solve(np.column_stack([rhs, a]))
        denom = a @ solutions[:, 1]
        if not np.isfinite(denom) or denom <= 0:
            raise QPFailure("Nonpositive equality Schur complement")
        scaled_lambda = (a @ solutions[:, 0] - remaining / scale) / denom
        candidate = active_values
        candidate[free_indices] = solutions[:, 0] - scaled_lambda * solutions[:, 1]
        return candidate, scaled_lambda / scale

    def kkt(primal, lagrange):
        gradient = h @ primal - b + lagrange * weights
        mapping = primal - np.clip(primal - gradient / diagonal, 0.0, 1.0)
        mapping[fixed] = 0.0
        return max(float(np.max(np.abs(mapping))),
                   abs(float(weights @ primal - target)) / max(float(weights.sum()), 1e-30)), gradient

    def diagonal_multiplier(primal):
        # A feasible diagonal-metric projected-gradient point supplies a
        # consistent dual estimate and a volume-feasible PDAS classification.
        # Starting with lambda=0 can incorrectly activate nearly every node
        # when the true equality multiplier is large.
        available = ~fixed
        if not available.any():
            return 0.0
        residual = h @ primal - b
        v = primal[available] - residual[available] / diagonal[available]
        slope = weights[available] / diagonal[available]
        wf = weights[available]
        remaining = target - float(weights[fixed] @ values[fixed])
        left = float(np.min((v - 1.0) / slope))
        right = float(np.max(v / slope))
        for _ in range(70):
            middle = .5 * (left + right)
            if wf @ np.clip(v - middle * slope, 0.0, 1.0) > remaining:
                left = middle
            else:
                right = middle
        return .5 * (left + right)

    def finish(primal, lagrange, iterations, method):
        # Remove roundoff violations without relaxing either box or area.
        primal = project_feasible(primal, fixed, weights, target, fixed_values=values)
        error, _ = kkt(primal, lagrange)
        return primal, {"iterations": iterations, "kkt": error, "method": method}

    multiplier = diagonal_multiplier(x)
    # Semismooth Newton / primal-dual active-set classification.
    for iteration in range(max_iter):
        error, residual = kkt(x, multiplier)
        if error <= tolerance:
            x[fixed] = values[fixed]
            return finish(x, multiplier, iteration, "pdas")
        trial = x - residual / diagonal
        lower = (trial <= 0.0) & ~fixed
        upper = (trial >= 1.0) & ~fixed
        signature = (np.packbits(lower).tobytes(), np.packbits(upper).tobytes())
        if signature in last_sets[-4:]:
            break
        last_sets.append(signature)
        solved = restricted_solve(lower, upper)
        if solved is None:
            multiplier = diagonal_multiplier(x)
            _, residual = kkt(x, multiplier)
            trial = x - residual / diagonal
            lower = (trial <= 0.0) & ~fixed
            upper = (trial >= 1.0) & ~fixed
            solved = restricted_solve(lower, upper)
            if solved is None:
                break
        x, multiplier = solved
        if not np.all(np.isfinite(x)):
            raise QPFailure("Non-finite PDAS solution")

    # Feasible active-set safeguard. Fix blockers during the line to the
    # equality-constrained Newton point; release inconsistent dual nodes.
    x = project_feasible(x, fixed, weights, target, fixed_values=values)
    lower = (x <= 1e-13) & ~fixed
    upper = (x >= 1.0 - 1e-13) & ~fixed
    multiplier = diagonal_multiplier(x)
    safeguard_sets = []
    for safeguard in range(max(500, 4 * len(x))):
        solved = restricted_solve(lower, upper)
        if solved is None:
            # An overconstrained active set: release every nonfixed node.
            lower[:] = False
            upper[:] = False
            continue
        candidate, multiplier = solved
        direction = candidate - x
        free = ~(lower | upper | fixed)
        blocked_low = free & (direction < -1e-15)
        blocked_high = free & (direction > 1e-15)
        alpha = 1.0
        ratios = np.full_like(x, np.inf)
        ratios[blocked_low] = -x[blocked_low] / direction[blocked_low]
        ratios[blocked_high] = (1.0 - x[blocked_high]) / direction[blocked_high]
        alpha = min(alpha, float(ratios.min()))
        if alpha < 1.0 - 1e-12:
            x += max(0.0, alpha) * direction
            hits = ratios <= alpha + 1e-12
            lower |= hits & (direction < 0)
            upper |= hits & (direction > 0)
            x[lower] = 0.0
            x[upper] = 1.0
            x[fixed] = values[fixed]
            continue
        x = candidate
        error, residual = kkt(x, multiplier)
        if error <= max(tolerance, 5e-10):
            return finish(x, multiplier, iteration + safeguard + 1,
                          "pdas_feasible_safeguard")
        inconsistent_low = np.where(lower, residual / diagonal, np.inf)
        inconsistent_high = np.where(upper, -residual / diagonal, np.inf)
        if min(float(inconsistent_low.min()), float(inconsistent_high.min())) >= -tolerance:
            # Roundoff at a feasible stationary point, no releasable dual.
            if error < 2e-8:
                return finish(x, multiplier, iteration + safeguard + 1,
                              "pdas_roundoff")
            raise QPFailure(f"QP stalled with scaled KKT residual {error:g}")
        signature = (np.packbits(lower).tobytes(), np.packbits(upper).tobytes())
        if signature in safeguard_sets[-6:]:
            # Single release is a conservative anti-cycling fallback.
            if inconsistent_low.min() < inconsistent_high.min():
                lower[int(np.argmin(inconsistent_low))] = False
            else:
                upper[int(np.argmin(inconsistent_high))] = False
        else:
            # PDAS block release avoids thousands of individual sparse
            # factorizations when many bound multipliers change together.
            lower[inconsistent_low < -tolerance] = False
            upper[inconsistent_high < -tolerance] = False
        safeguard_sets.append(signature)
    raise QPFailure("PDAS and feasible safeguard reached their iteration limits")


def _lbfgs_hessian(weights, pairs, beta_default=1.0):
    """Rebuild the limited-memory BFGS Hessian in lumped-L2 coordinates."""
    rootw = np.sqrt(weights)
    beta = float(beta_default)
    if pairs:
        s, y = pairs[-1]
        beta = np.clip(float(y @ y) / max(float(s @ y), 1e-30), 1e-4, 1e8)
    columns, signs = [], []
    for s, y in pairs:
        bs = beta * s
        if columns:
            u = np.column_stack(columns)
            bs += u @ (np.asarray(signs) * (u.T @ s))
        sbs, sy = float(s @ bs), float(s @ y)
        if sbs <= 1e-24 or sy <= 1e-24:
            continue
        columns.extend([bs / np.sqrt(sbs), y / np.sqrt(sy)])
        signs.extend([-1.0, 1.0])
    u = np.column_stack(columns) * rootw[:, None] if columns else np.empty((len(weights), 0))
    return DiagonalLowRank(beta * weights, u, np.asarray(signs))


def _atomic_npz(path, **data):
    temp = path.with_name(path.stem + ".tmp.npz")
    np.savez_compressed(temp, **data)
    os.replace(temp, path)


def optimize(model, phi0, fixed_mask, weights, config, output_dir):
    """Run one optimization and return phi/evaluation/history/summary.

    ``config`` is a flat dict; optional optimizer settings are documented in
    DEFAULTS below. The area target is theta*sum(weights). All phase fields
    written here are physical phi (fluid=1), never a lifted variable.
    """
    defaults = dict(max_iter=150, tol=1e-6, tau_ref=1.0, memory=7,
                    initial_step=1.0, armijo=1e-4, max_backtracks=25,
                    minimum_step=1e-12, gamma=0.01, epsilon=0.1,
                    theta=0.4, qp_max_iter=120)
    settings = {**defaults, **config}
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    weights = np.asarray(weights, float)
    fixed = np.asarray(fixed_mask, bool)
    area = float(weights.sum())
    target = float(settings.get("fluid_area", float(settings["theta"]) * area))
    rootw = np.sqrt(weights)
    values = getattr(model, "fixed_phase_values", np.ones_like(weights))
    phi = project_feasible(phi0, fixed, weights, target, fixed_values=values)
    if np.max(np.abs(phi - phi0)) > 2e-10:
        raise ValueError("The supplied initial phase is not feasible")
    _atomic_npz(output_dir / "initial.npz", phi=phi, fixed_mask=fixed,
                weights=weights, target_area=target)
    phase_k = sparse.csc_matrix(model.phase_stiffness)
    reference_h = sparse.diags(weights / settings["tau_ref"], format="csc") + settings["gamma"] * settings["epsilon"] * phase_k
    pairs, history = [], []
    force_reference = False
    counts = {"evaluation_calls": 0, "gradient_evaluations": 0}
    started = time.perf_counter()

    def evaluate(current, gradient):
        result = model.evaluate(current, gradient=gradient)
        counts["evaluation_calls"] += 1
        counts["gradient_evaluations"] += int(gradient)
        if not np.isfinite(result["objective"]):
            raise FloatingPointError("Non-finite objective")
        if gradient and not np.all(np.isfinite(result["gradient"])):
            raise FloatingPointError("Non-finite reduced gradient")
        return result

    def reference(current, gradient):
        # Manuscript P_tau: implicit gradient energy, explicit remaining derivative.
        # Algebraically equivalent to reference_h @ current - gradient.
        mapped, qp_info = solve_obstacle_qp(
            reference_h, weights * current / settings["tau_ref"] - (gradient - settings["gamma"] * settings["epsilon"] * (phase_k @ current)), fixed, weights,
            target, current, max_iter=settings["qp_max_iter"], fixed_values=values)
        residual = np.sqrt(weights @ (mapped - current) ** 2) / (settings["tau_ref"] * np.sqrt(area))
        return float(residual), mapped, qp_info

    def tangent_gradient(gradient):
        result = gradient / rootw
        result[fixed] = 0.0
        a = rootw.copy()
        a[fixed] = 0.0
        result -= a * ((a @ result) / max(float(a @ a), 1e-30))
        return result

    columns = ["iteration", "total", "base_objective", "uniformity", "flow", "interface", "phase_min", "phase_max",
               "area_error", "R_upd", "R_ref", "step", "backtracks", "direction",
               "gradient_calls", "state_evaluation_calls", "qp_iterations", "qp_kkt", "seconds"]
    log_file = (output_dir / "history.csv").open("w", newline="", encoding="utf-8")
    writer = csv.DictWriter(log_file, fieldnames=columns)
    writer.writeheader()
    reason = "iteration_limit"
    result = evaluate(phi, True)
    r_ref, reference_phi, reference_info = reference(phi, result["gradient"])
    r_upd = float("nan")

    def record(iteration, step, backtracks, direction, qp_info):
        record = dict(iteration=iteration, total=float(result["objective"]),
                      base_objective=float(result["base_objective"]),
                      uniformity=float(result["uniformity"]),
                      flow=float(result["flow"]), interface=float(result["interface"]),
                      phase_min=float(phi.min()), phase_max=float(phi.max()),
                      area_error=abs(float(weights @ phi - target)) / target,
                      R_upd=r_upd, R_ref=r_ref, step=step, backtracks=backtracks,
                      direction=direction, gradient_calls=counts["gradient_evaluations"],
                      state_evaluation_calls=counts["evaluation_calls"],
                      qp_iterations=qp_info["iterations"], qp_kkt=qp_info["kkt"],
                      seconds=time.perf_counter() - started)
        history.append(record)
        writer.writerow(record)
        log_file.flush()
        _atomic_npz(output_dir / "checkpoint.npz", phi=phi,
                    gradient=result["gradient"], iteration=iteration,
                    R_upd=r_upd, R_ref=r_ref, objective=result["objective"],
                    target_area=target, weights=weights, fixed_mask=fixed,
                    lbfgs_s=np.asarray([p[0] for p in pairs]),
                    lbfgs_y=np.asarray([p[1] for p in pairs]))
        model.progress(f"OPT iter={iteration:03d} J={result['base_objective']:.10g} "
              f"flow={result['flow']:.10g} interface={result['interface']:.6g} "
              f"Phi={result['uniformity']:.4g} "
              f"e_A={record['area_error']:.6e} R_upd={r_upd:.6e} R_ref={r_ref:.6e} "
              f"step={step:.3g} bt={backtracks} direction={direction}")

    try:
        record(0, 0.0, 0, "initial", reference_info)
        # R_upd requires an accepted iteration. An initially stationary design
        # is certified with the zero update and its reference residual.
        if r_ref <= settings["tol"]:
            r_upd = 0.0
            reason = "joint_tolerance"
        else:
            for iteration in range(1, int(settings["max_iter"]) + 1):
                gradient = result["gradient"]
                accepted = False
                used_backtracks = 0
                use_reference = force_reference
                force_reference = False
                # Rebuild BFGS from M_L/tau + gamma*epsilon*K at each trial.
                # Resolve the constrained QP after every step reduction.
                for rescue in range(2):
                    step = float(settings["initial_step"])
                    for backtrack in range(int(settings["max_backtracks"]) + 1):
                        if use_reference:
                            trial_h = sparse.diags(weights / step, format="csc") + settings["gamma"] * settings["epsilon"] * phase_k
                            rhs = weights * phi / step - (gradient - settings["gamma"] * settings["epsilon"] * (phase_k @ phi))
                            direction_kind = "reference_pdas"
                        else:
                            trial_h = paper_hessian(weights, phase_k, pairs, step,
                                                    settings["gamma"] * settings["epsilon"])
                            rhs = trial_h @ phi - gradient
                            direction_kind = "lbfgs_pdas"
                        try:
                            candidate, qp_info = solve_obstacle_qp(
                                trial_h, rhs, fixed, weights, target, phi,
                                max_iter=settings["qp_max_iter"], fixed_values=values)
                        except (QPFailure, np.linalg.LinAlgError):
                            break
                        direction = candidate - phi
                        descent = float(gradient @ direction)
                        model.progress(f"LINE SEARCH iter={iteration} trial={backtrack+1} tau={step:.3g}")
                        trial_result = evaluate(candidate, False)
                        threshold = result["objective"] + settings["armijo"] * descent
                        if descent <= 0.0 and trial_result["objective"] <= threshold:
                            accepted = True
                            break
                        step *= 0.5
                        if step < settings["minimum_step"]:
                            break
                    used_backtracks += backtrack
                    if accepted or use_reference:
                        break
                    pairs.clear()
                    use_reference = True
                if not accepted:
                    reason = "armijo_backtracking_failed"
                    break
                previous_phi, previous_gradient = phi, gradient.copy()
                phi = candidate
                # Reuses the accepted forward state if the model caches it.
                result = evaluate(phi, True)
                r_upd = float(np.sqrt(weights @ (phi - previous_phi) ** 2) / (step * np.sqrt(area)))
                r_ref, reference_phi, reference_info = reference(phi, result["gradient"])
                s = rootw * (phi - previous_phi)
                y = tangent_gradient(result["gradient"]) - tangent_gradient(previous_gradient)
                sy = float(s @ y)
                if sy > 1e-10 * max(float(np.linalg.norm(s) * np.linalg.norm(y)), 1e-30):
                    pairs.append((s, y))
                    if len(pairs) > int(settings["memory"]):
                        pairs.pop(0)
                record(iteration, step, used_backtracks, direction_kind, qp_info)
                if r_upd <= settings["tol"] and r_ref <= settings["tol"]:
                    reason = "joint_tolerance"
                    break
                if r_upd <= settings["tol"] and r_ref > settings["tol"]:
                    # Small accelerated updates cannot establish stationarity.
                    # Force the reference mapping to reset a stale metric.
                    pairs.clear()
                    force_reference = True
    except Exception:
        reason = "exception"
        raise
    finally:
        log_file.close()
        summary = dict(exit_reason=reason, converged=reason == "joint_tolerance",
                       iterations=max(0, len(history) - 1), objective=float(result["objective"]),
                       flow=float(result["flow"]), interface=float(result["interface"]),
                       R_upd=float(r_upd), R_ref=float(r_ref), phase_min=float(phi.min()),
                       phase_max=float(phi.max()), area_error=abs(float(weights @ phi - target)) / target,
                       target_area=target, surface_area=area, seconds=time.perf_counter() - started,
                       **counts, settings=settings)
        (output_dir / "optimization_summary.json").write_text(
            json.dumps(summary, indent=2, ensure_ascii=False, allow_nan=True), encoding="utf-8")
        _atomic_npz(output_dir / "final_phase.npz", phi=phi, gradient=result["gradient"],
                    R_upd=r_upd, R_ref=r_ref, iteration=summary["iterations"])
    return {"phi": phi, "evaluation": result, "history": history, "summary": summary}
