"""Unified MKCT solver (matrix and scalar).

One class holds the shared moment algebra (initial moments, the auxiliary-moment
recursion) and delegates the memory-kernel convolution to a pluggable engine
(``mkct_pade_matrix.convolution``):

- matrix moments ``(N, d, d)`` select ``GQMEConvolution`` (``MoriGQMESolver``);
- scalar moments ``(N,)`` select ``ScalarConvolution`` (the legacy scalar engine).

Both ``mkct_matrix.py`` and ``mkct_scalar.py`` use this same class; the engine is
chosen from the moment rank (and can be overridden with ``engine=``).
"""
# %%
import numpy as np
from numpy.typing import NDArray

from mkct_pade_matrix.core import (
    get_Kn_initial,
    tilde_Omega_from_Omega_recursive,
)
from mkct_pade_matrix.convolution import GQMEConvolution, ScalarConvolution

from dataclasses import dataclass
from typing import Tuple, Union


@dataclass
class MKCT_solver:
    Omega_n: NDArray[np.complex128]
    tilde_Omega_n: NDArray[np.complex128]
    Kn_0: NDArray[np.complex128]
    rescale: float
    engine: object
    t: NDArray[np.float64] = None
    K1t: NDArray[np.complex128] = None

    @classmethod
    def init(
        cls,
        Omega_n: NDArray[np.complex128],
        rescale: float = 1.0,
        engine: object = None,
    ) -> 'MKCT_solver':
        Omega_n = np.asarray(Omega_n)

        # the convolution engine follows the moment rank
        if engine is None:
            engine = (ScalarConvolution() if Omega_n.ndim == 1
                      else GQMEConvolution())

        # shared moment algebra
        tilde_Omega_n = tilde_Omega_from_Omega_recursive(Omega_n)
        if Omega_n.ndim == 1:
            Kn_0 = get_Kn_initial(Omega_n.reshape(-1, 1, 1))[:, 0, 0]
        else:
            Kn_0 = get_Kn_initial(Omega_n)

        return cls(Omega_n, tilde_Omega_n, Kn_0, rescale, engine)

    @property
    def scalar(self) -> bool:
        return self.Omega_n.ndim == 1

    @property
    def max_kernel_order(self) -> int:
        return self.Kn_0.shape[0]

    @property
    def max_deriv_order(self) -> int:
        return self.tilde_Omega_n.shape[0] - 1

    def max_pade_order(self, n: int = 1) -> int:
        # for any pade order (M1, M2)
        # M = M1 + M2 should be less than:
        return self.Omega_n.shape[0] - n - 1

    def print_help_info(self, ):
        info = f"""
        MKCT_solver:
            engine: {type(self.engine).__name__}
            num of Omega_n: {self.Omega_n.shape}
            rescale factor: {self.rescale}
            For Pade of K1(t), M = M1 + M2 <= {self.max_pade_order(1)}
        """
        print(info)

    def solve_pade(
        self,
        tf: float,
        dt: float,
        kernel_order: int,
        pade_order: Union[int, Tuple[int, int]],
        conv_domain: str = None,
        pade_backend: str = 'scipy',
        sc_correction: bool = True,
        tfout: float = None,
        rtol: float = 1e-5,
        post_ifft_smooth: int = 10,
        redundent_ratio: float = 0.0,
    ) -> Tuple[NDArray[np.float64], NDArray[np.complex128]]:
        # delegate to the convolution engine (each engine consumes its kwargs)
        return self.engine.solve(
            self,
            tf = tf,
            dt = dt,
            kernel_order = kernel_order,
            pade_order = pade_order,
            conv_domain = conv_domain,
            pade_backend = pade_backend,
            sc_correction = sc_correction,
            tfout = tfout,
            rtol = rtol,
            post_ifft_smooth = post_ifft_smooth,
            redundent_ratio = redundent_ratio,
        )

# %%
