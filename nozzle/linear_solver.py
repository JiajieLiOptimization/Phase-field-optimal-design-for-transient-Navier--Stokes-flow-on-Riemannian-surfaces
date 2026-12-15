"""Reuse the first time layer's LU as a preconditioner for the Oseen steps."""

import numpy as np
from scipy import sparse
from scipy.sparse.linalg import LinearOperator, gmres, splu

from surface_fem import SurfaceModel


class TimeLayerSolve:
    def __init__(self, matrix, preconditioner, owner):
        self.matrix = matrix.tocsr()
        self.preconditioner = preconditioner
        self.owner = owner
        self.direct = None

    def solve(self, rhs, trans="N"):
        if self.direct is not None:
            return self.direct.solve(rhs, trans=trans)

        matrix = self.matrix if trans == "N" else self.matrix.T
        precondition = LinearOperator(matrix.shape, dtype=matrix.dtype,
                                      matvec=lambda x: self.preconditioner.solve(x, trans=trans))
        solution, info = gmres(matrix, rhs, M=precondition, rtol=self.owner.linear_tolerance,
                               atol=0.0, restart=24, maxiter=2)
        relative_error = np.linalg.norm(matrix @ solution - rhs) / max(np.linalg.norm(rhs), 1e-30)
        if info != 0 or not np.isfinite(relative_error) or relative_error > 2*self.owner.linear_tolerance:
            self.owner.linear_counts["fallbacks"] += 1
            self.direct = self.owner.direct_factor(self.matrix.tocsc())
            return self.direct.solve(rhs, trans=trans)

        counts = self.owner.linear_counts
        counts["krylov_solves"] += 1
        counts["max_krylov_relative_residual"] = max(counts["max_krylov_relative_residual"], float(relative_error))
        return solution


class ReusedLUSurfaceModel(SurfaceModel):
    def __init__(self, mesh, config):
        super().__init__(mesh, config)
        self.linear_tolerance = float(config.get("linear_tolerance", 5e-11))
        self.preconditioner = None
        self.linear_counts = dict(factorizations=0, fallbacks=0, krylov_solves=0,
                                  max_krylov_relative_residual=0.0)

    def evaluate(self, phi, gradient=True):
        self.preconditioner = None
        return super().evaluate(phi, gradient)

    def direct_factor(self, matrix):
        self.linear_counts["factorizations"] += 1
        return splu(matrix, permc_spec=self.config.get("sparse_ordering", "COLAMD"))

    def _factor(self, local):
        # Match the parent MINI condensation. Only the linear system solver differs.
        rr = local[:, self.ri][:, :, self.ri]
        rb = local[:, self.ri][:, :, self.bi]
        br = local[:, self.bi][:, :, self.ri]
        inverse = np.linalg.inv(local[:, self.bi][:, :, self.bi])
        schur = rr - np.einsum("eik,ekl,elj->eij", rb, inverse, br, optimize=True)
        assembled = sparse.coo_matrix((schur.ravel(), (self.rows, self.cols)),
                                      shape=(self.nret, self.nret)).tocsc()
        free_matrix = assembled[self.free][:, self.free]
        if self.preconditioner is None:
            self.preconditioner = self.direct_factor(free_matrix)
            factor = self.preconditioner
        else:
            factor = TimeLayerSolve(free_matrix, self.preconditioner, self)
        return factor, rb, br, inverse, assembled
