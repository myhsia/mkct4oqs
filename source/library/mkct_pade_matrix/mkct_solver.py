import numpy as np
from numpy.typing import NDArray

from mkct_pade_matrix.core import (
    deriv_Kn_recursive,
    pade_approx_Knt,
    get_Kn_initial,
    tilde_Omega_from_Omega_recursive,
)
from mkct_pade_matrix.matrix_mori_gqme_solver import MoriGQMESolver

from dataclasses import dataclass
from typing import Tuple, Union

@dataclass
class MKCT_solver:
    Omega_n: NDArray[np.complex128]
    tilde_Omega_n: NDArray[np.complex128]
    Kn_0: NDArray[np.complex128]
    rescale: float
    t: NDArray[np.float64] = None
    K1t: NDArray[np.complex128] = None

    @classmethod
    def init(
        cls,
        Omega_n: NDArray[np.complex128],
        rescale: float = 1.0,
    ) -> 'MKCT_solver':
        # compute the initial condition
        Kn_0 = get_Kn_initial(Omega_n)

        tilde_Omega_n = tilde_Omega_from_Omega_recursive(Omega_n)

        return cls(Omega_n, tilde_Omega_n, Kn_0, rescale)

    @property
    def max_kernel_order(self) -> int:
        return self.Kn_0.shape[0]

    @property
    def max_deriv_order(self) -> int:
        return self.tilde_Omega_n.shape[0] - 1

    def max_pade_order(self, n:int = 1) -> int:
        # for any pade order (M1, M2)
        # M = M1 + M2 shold be less than:
        return self.Omega_n.shape[0] - n - 1

    def print_help_info(self, ):
        info = f"""
        MKCT_solver:
            num of Omega_n: {self.Omega_n.shape}
            rescale factor: {self.rescale}
            For Pade of K1(t), M = M1 + M2 <= {self.max_pade_order(1)}
        """
        print(info)


    @staticmethod
    def tab_str(
        string: str,
        N: int = 69,
        border: str = '!',
        tab: str = '=',
        fill_tab: str = ' ',
    ) -> str:
        if string == "":
            return border + tab * (N-2) + border
        else:
            left_margin = (N - len(string)) // 2
            right_margin = N - len(string) - left_margin
            return border + fill_tab * left_margin + string + fill_tab * right_margin + border + "\n"

    def solve_hardtruncation(
        self,
        tf: float,
        dt: float,
        kernel_domain: str = 'time',
        conv_domain: str = 'time',
    ) -> Tuple[NDArray[np.float64], NDArray[np.complex128]]:
        raise NotImplementedError(
            """
            At this time, the hard truncation solver is not implemented.
            """
        )

    def solve_pade(
        self,
        tf: float,
        dt: float,
        kernel_order: int,
        pade_order: Union[int, Tuple[int, int]],
        conv_domain: str = 'frequency',
        pade_backend: str = 'scipy',
        sc_correction: bool = True,
        tfout: float = None,
        rtol: float = 1e-5,
    ) -> Tuple[NDArray[np.float64], NDArray[np.complex128]]:
        # only support kernel_order = 1 for now
        if kernel_order != 1:
            raise NotImplementedError(
                "Currently, only kernel_order = 1 is supported for MKCT_solver.solve_pade()."
            )

        # only support the frequency domain convolution for now
        # if conv_domain != 'frequency':
        #     raise NotImplementedError(
        #         "Currently, only conv_domain = 'frequency' is supported for MKCT_solver.solve_pade()."
        #     )

        # assert the pade order is valid
        M = sum(pade_order) if isinstance(pade_order, tuple) else pade_order
        if M > self.max_pade_order(kernel_order):
            raise ValueError(
                f"The pade order {pade_order} is too high for the kernel order {kernel_order}. "
                f"Maximum allowed pade order is {self.max_pade_order(kernel_order)}."
            )

        # obtain the derivatives of Kn(t)
        Kn_poly = deriv_Kn_recursive(
            self.Omega_n,
            self.tilde_Omega_n,
            self.Kn_0,
            kernel_order,
            M,
        )

        # use the derivatives to do Pade approximation to Kn(t)
        t = np.arange(0, tf + dt, dt)
        t_rescaled = t / self.rescale
        Knt = pade_approx_Knt(
            t_rescaled,
            Kn_poly,
            pade_order,
            backend = pade_backend,
        )

        # solve for the correlation function
        gqme_solver = MoriGQMESolver.init(
            Omega = self.Omega_n[0].astype(np.complex128),
            t = t,
            Kt = Knt,
            rescale = self.rescale,
        )
        _t, Ct = gqme_solver.solve(
            sc_correction = sc_correction,
            print_time = False,
            conv_domain = conv_domain,
            tf = tfout,
            rtol = rtol
        )
        self.K1t = Knt
        self.t = t

        return _t, Ct











