import numpy as np
import scipy.sparse as sps

from moment.block_sparse.bath_basis import BathStringBasis, key_order, _apply_many
from moment.block_sparse.apply_iLv_blocks import apply_iLv_structured

from tqdm import tqdm
from typing import Dict, List, Optional, Tuple


class BlockLiouvillian:
    """Block-sparse representation of the iLv superoperator.

    The full vector state is x = (x_alpha), one block per bath string in the
    BathStringBasis, where x_alpha = vec_F(G_alpha) is the column-stacked
    vectorization of the system operator multiplying the bath string alpha.

    One application of iLv maps (G x beta) to
        sum_{alpha, A, B} c * (A @ G @ B) x alpha,
    so the block (alpha, beta) of L, acting on vec_F(G), is
        L_{alpha,beta} = sum_k c_k * kron(B_k^T, A_k),
    using vec_F(A G B) = (B^T kron A) vec_F(G).

    Storage
    -------
    triples : list of (a, b, A, B, c)
        Native block-triple form. matvec() applies L block-wise on arrays of
        shape (nblocks, Ns, Ns) without ever forming the kron products.
    to_sparse()
        Assembles the global scipy.sparse.csr_matrix with blocks
        c * kron(B^T, A), consistent with the vec_F flattening in
        blocks_to_vec / vec_to_blocks.
    """

    def __init__(
        self,
        basis: BathStringBasis,
        triples: List[Tuple[int, int, str, str, complex]],
        op_label_map: Dict[str, np.ndarray],
    ):
        self.basis = basis
        self.triples = triples
        self.op_label_map = op_label_map
        self.nblocks = len(basis)
        self.dim = next(iter(op_label_map.values())).shape[0]

    @classmethod
    def build(
        cls,
        K_max: int,
        Nmax: int,
        Hs: np.ndarray,
        V: np.ndarray,
        poly_coeffs: List[complex] = None,
        theta_func = None,
        apply_fn = None,
        closure: bool = False,
        progress: bool = False,
        quantum: bool = True,
        anharmon: float = 0.0,
        beta: float = 1.0,
        njobs: int = 1,
        innermax: int = 1,
    ) -> "BlockLiouvillian":
        Hs = np.asarray(Hs, dtype = np.complex128)
        V = np.asarray(V, dtype = np.complex128)
        Ns = Hs.shape[0]

        if apply_fn is None:
            from moment.block_sparse.bath_basis import key_to_poly

            def apply_fn(key):
                poly = key_to_poly(key)
                return apply_iLv_structured(
                    poly, poly_coeffs, theta_func,
                    quantum = quantum, anharmon = anharmon, beta = beta)

        # Shared memo of apply_fn results: the basis construction populates it
        # as it visits each string, and the triple assembly reuses it, so no
        # string is evaluated twice.
        cache: Dict[Tuple, Dict] = {}

        if progress:
            # Phase 1 (BFS) is level-driven. The level-capped BFS runs exactly
            # Nmax levels, so the bar has a known total and is visible from the
            # start; the closure BFS runs to a fixed point, so its level count
            # is unknown (count-only bar).
            pbar = tqdm(desc = "building block-sparse L", unit = "level",
                        total = (None if closure else Nmax))
        else:
            pbar = None

        basis = BathStringBasis(K_max, Nmax, apply_fn = apply_fn, closure = closure,
                                pbar = pbar, njobs = njobs, innermax = innermax,
                                cache = cache)
        if pbar is not None:
            # Phase 2: walk every retained string once to assemble the
            # triples, reusing the same bar with a now-known total.
            pbar.reset(total = len(basis.keys))
            pbar.unit = "string"
            pbar.set_postfix(strings = len(basis.keys))

        op_label_map = {
            "I": np.eye(Ns, dtype = np.complex128),
            "Hs": Hs,
            "V": V,
        }

        # keys added to the final frontier were not visited by the BFS
        missing = [key for key in basis.keys if key not in cache]
        if missing:
            outs = _apply_many(missing, apply_fn, njobs, innermax)
            for key, out in zip(missing, outs):
                cache[key] = out

        triples = []
        for key in basis.keys:
            b = basis.index_of(key)
            out = cache[key]
            for (akey, A, B), c in out.items():
                a = basis.index_of(akey, default = -1)
                if a == -1:
                    # restricted-space truncation: string outside the basis
                    continue
                triples.append((a, b, A, B, complex(c)))
            if pbar is not None:
                pbar.update(1)
        if pbar is not None:
            pbar.close()

        return cls(basis, triples, op_label_map)

    # ------------------------------------------------------------------
    # block-wise fast application
    # ------------------------------------------------------------------
    def matvec(self, X: np.ndarray) -> np.ndarray:
        """Apply L to block matrices X of shape (nblocks, Ns, Ns)."""
        out = np.zeros_like(X)
        label_map = self.op_label_map
        for (a, b, A, B, c) in self.triples:
            out[a] += c * (label_map[A] @ X[b] @ label_map[B])
        return out

    # ------------------------------------------------------------------
    # vector <-> blocks helpers (column-stacking vec within each block)
    # ------------------------------------------------------------------
    def vec_to_blocks(self, x: np.ndarray) -> np.ndarray:
        m = self.dim * self.dim
        X = x.reshape(self.nblocks, m)
        return np.ascontiguousarray(X.reshape(self.nblocks, self.dim, self.dim).transpose(0, 2, 1))

    def blocks_to_vec(self, X: np.ndarray) -> np.ndarray:
        return X.transpose(0, 2, 1).reshape(-1)

    # ------------------------------------------------------------------
    # global sparse matrix
    # ------------------------------------------------------------------
    def blocks(self) -> Dict[Tuple[int, int], np.ndarray]:
        """Dense superoperator blocks L_{alpha,beta} = sum c kron(B^T, A)."""
        out: Dict[Tuple[int, int], np.ndarray] = {}
        m = self.dim * self.dim
        for (a, b, A, B, c) in self.triples:
            S = c * np.kron(self.op_label_map[B].T, self.op_label_map[A])
            key = (a, b)
            if key in out:
                out[key] = out[key] + S
            else:
                out[key] = S.reshape(m, m)
        return {k: v for k, v in out.items() if not np.allclose(v, 0.0)}

    def to_sparse(self) -> sps.csr_matrix:
        """Assemble the global CSR matrix, fully vectorized.

        Each triple contributes c * kron(B^T, A) at block position (a, b).
        The label matrices come from a tiny fixed set (labels "I", "Hs", "V"),
        so we precompute the flattened kron patterns once, broadcast them
        over all triples, and let coo -> csr folding sum duplicate entries.
        """
        m = self.dim * self.dim
        total = self.nblocks * m
        T = len(self.triples)
        if T == 0:
            return sps.csr_matrix((total, total), dtype = np.complex128)

        kron_flat = {}
        for A in self.op_label_map:
            for B in self.op_label_map:
                kron_flat[(A, B)] = np.kron(
                    self.op_label_map[B].T, self.op_label_map[A]).ravel()

        a_arr = np.fromiter((t[0] for t in self.triples),
                            dtype = np.int64, count = T)
        b_arr = np.fromiter((t[1] for t in self.triples),
                            dtype = np.int64, count = T)
        c_arr = np.fromiter((t[4] for t in self.triples),
                            dtype = np.complex128, count = T)
        S = np.empty((T, m * m), dtype = np.complex128)
        for t, (a, b, A, B, _c) in enumerate(self.triples):
            S[t] = kron_flat[(A, B)]

        ii, jj = np.meshgrid(np.arange(m), np.arange(m), indexing = "ij")
        ii = ii.ravel()
        jj = jj.ravel()
        rows = (a_arr[:, None] * m + ii[None, :]).ravel()
        cols = (b_arr[:, None] * m + jj[None, :]).ravel()
        data = (c_arr[:, None] * S).ravel()
        M = sps.coo_matrix((data, (rows, cols)),
                           shape = (total, total), dtype = np.complex128)
        return M.tocsr()

    # ------------------------------------------------------------------
    def summary(self) -> str:
        pairs = {(t[0], t[1]) for t in self.triples}
        return (
            f"BlockLiouvillian: nblocks = {self.nblocks}, "
            f"triples = {len(self.triples)}, "
            f"block positions = {len(pairs)}, "
            f"dim = {self.dim}, "
            f"total size = {self.nblocks * self.dim**2}"
        )
