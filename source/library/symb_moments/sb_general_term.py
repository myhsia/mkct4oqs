import numpy as np
from dataclasses import dataclass
from typing import List, Callable, Literal
from numpy.typing import NDArray
from qutils import comm
from symb_moments.bath_mode import BathMode
from symb_moments.bath_polynomial import BathPolynomial


# Classical bath (system + interaction quantum).  The Liouvillian is derived
# from the canonical detailed-balance condition L rho_eq = 0 with the classical
# equilibrium rho_eq = exp(-beta h(q)) rho_B, h = H_S + V U(q):
#   L rho = -i[h,rho] + {rho,H_B} + {rho,U(q)} V,
# whose Heisenberg counterpart acting on a system operator A is
#   iL A = i[H_S,A] + {A,H_B} + i[V,A]U + V{A,U} = i[V,A]U - V{U,A}.
# Hence the Poisson term carries V on the LEFT: -V {U,A}.


def detect_projection(
    A: np.ndarray,
    sigma_0: np.ndarray,
) -> Literal["scalar", "matrix"]:
    """Infer the projection mode from the shape of ``A`` and ``sigma_0``.

    - ``A`` and ``sigma_0`` both ``(d, d)``: ``"scalar"`` (single operator and
      single initial density matrix);
    - ``A`` ``(N, d, d)`` and ``sigma_0`` ``(N, N, d, d)``: ``"matrix"`` (an
      operator basis and the density-matrix list built from it).

    ``A`` and ``sigma_0`` must belong to the same category (both single
    matrices, or both lists); otherwise a ``ValueError`` is raised.
    """
    A = np.asarray(A)
    sigma_0 = np.asarray(sigma_0)
    A_mono, A_list = A.ndim == 2, A.ndim == 3
    s_mono, s_list = sigma_0.ndim == 2, sigma_0.ndim == 4

    if A_mono and s_mono:
        if sigma_0.shape != A.shape:
            raise ValueError(
                "A and sigma_0 must have identical matrix dimension; got "
                f"{A.shape} and {sigma_0.shape}.")
        return "scalar"

    if A_list and s_list:
        N, d, d2 = A.shape
        if d != d2:
            raise ValueError(
                "A must be a list of square operators (N, d, d); got "
                f"{A.shape}.")
        if sigma_0.shape != (N, N, d, d):
            raise ValueError(
                "A (N, d, d) and sigma_0 must be the matching pair "
                f"(N, N, d, d); got A {A.shape} and sigma_0 {sigma_0.shape}.")
        return "matrix"

    raise ValueError(
        "A and sigma_0 must be both single operators "
        "[A (d, d), sigma_0 (d, d)] or both operator lists "
        "[A (N, d, d), sigma_0 (N, N, d, d)]; got A with ndim "
        f"{A.ndim} and sigma_0 with ndim {sigma_0.ndim}.")


@dataclass
class SBGeneralTerm:
    # op: NDArray[np.complex128]
    op: List[np.ndarray]
    bathpoly: BathPolynomial

    def __str__(self):
        # get the polynomial string
        poly_str = self.bathpoly._str_poly().strip()
        op_str = f"{self.op}"
        out_str = "===\n"
        out_str += f"{poly_str}:\n"
        out_str += f"{op_str}\n"
        out_str += "===\n"
        return out_str

    def project_to_A(
        self,
        A: np.ndarray,
        sigma_0: np.ndarray,
        expval_func: Callable[[str], complex],
    ) -> complex | NDArray[np.complex128]:
        """
        Projection onto the system operator(s), with the mode inferred from the
        shape of ``A`` and ``sigma_0`` (see :func:`detect_projection`).
        - scalar: Standard MKCT projection
            Ω = (O, A) / (A, A)
          using the Mori inner product
            (X,Y) = Tr(X Y† σ0) Tr_B(...).
        - matrix: Population MKCT projection.
            Ω_ij = (O_j, A_i)
          in an operator basis {A_i}.
          No explicit denominator, since the population formulation projects
          onto an operator basis rather than a single normalized operator.
          Here, sigma_0 is absorbed into the basis definition.
        """
        projection = detect_projection(A, sigma_0)
        if projection == "scalar":
            if self.op.ndim != 2:
                raise ValueError(
                    "O must be a single operator to match a scalar A.")
            denominator = np.trace(A  @ A.conj().T @ sigma_0)
            expval_sys  = np.trace(self.op @ A.conj().T @ sigma_0)
            Omega = expval_sys / denominator
        else:  # "matrix"
            if self.op.ndim  != 3:
                raise ValueError("The shape (N, d, d) of O is expected.")
            if self.op.shape != A.shape:
                raise ValueError("A and O must have identical shape (N, d, d).")
            # Ω[j, i] = Tr(O[j] * A[i]†)
            Omega = np.einsum(
                "jab,iab->ji", self.op, np.conj(A))
        # Expectation <bath> contribution is common to both cases
        Omega *= self.bathpoly.expval(expval_func)
        return Omega

    def apply_iLS(
        self,
        Hs: np.ndarray
    ) -> List['SBGeneralTerm']:
        new_op = 1.j * comm(Hs, self.op)
        return [
            SBGeneralTerm(
                op = new_op,
                bathpoly = BathPolynomial(
                    coeff     = self.bathpoly.coeff,
                    pos_modes = self.bathpoly.pos_modes.copy(),
                    mom_modes = self.bathpoly.mom_modes.copy()
                )
            )
        ]

    def apply_iLB(
        self,
        theta_func: Callable[[int], complex],
        quantum: bool = True,
        anharmon: float = 0.0,
        beta: float = 1.0
    ) -> List['SBGeneralTerm']:
        new_bathpoly_list = self.bathpoly.apply_iLB(
            theta_func, quantum = quantum, anharmon = anharmon, beta = beta)
        new_general_list = []
        for poly in new_bathpoly_list:
            new_poly = BathPolynomial(
                coeff     = 1.0,
                pos_modes = poly.pos_modes,
                mom_modes = poly.mom_modes
            )
            new_general_list.append(
                SBGeneralTerm(op = poly.coeff*self.op, bathpoly = new_poly)
            )
        return new_general_list

    def apply_iLSB(
        self,
        poly_coeffs: List[complex],
        V: np.ndarray,
        mu_func: Callable[[int], complex],
        quantum: bool = True
    ) -> List['SBGeneralTerm']:
        # apply the iLSB superoperator to the current term
        # iLSB G
        # = i.j * [V (a_1 x + a_2 x^2 + ... + a_n x^n), op bathpoly]
        # = 1.j * [V, op] \otimes (a_1 x + a_2 x^2 + ... + a_n x^n) bathpoly + 1.j * op V \otimes [a_1 x + a_2 x^2 + ... + a_n x^n, bathpoly]
        # = 1.j * [V op - op V + op V] \otimes (a_1 x + a_2 x^2 + ... + a_n x^n) bathpoly - 1.j * op V \otimes bathpoly * (a_1 x + a_2 x^2 + ... + a_n x^n)
        new_general_list = []
        poly_terms = [
            (a, n)
            for a, n in zip(
                poly_coeffs[:-1],
                reversed(range(1, len(poly_coeffs)))
            )
            if a != 0
        ]
        orders = {n for _, n in poly_terms}
        mode_cache = {
            n: [BathMode(1, 0) for _ in range(n)]
            for n in orders | {n - 1 for n in orders if n - 1 > 0}
        }
        is_scalar = self.op.ndim == 2
        if quantum:
            # --- Quantum Term 1: 1.j * [V, op] * U(q) * bathpoly ---
            # Tensor: Using `np.einsum('ij,ajk->aik', V, self.op)` for matrix
            #         to perform a sum-of-products iteration
            #         Using `np.dot(V, self.op)` for scalar
            # Tensor:
            #   Scalar operator: use np.dot(V, self.op)
            #   Operator list:   use np.einsum('ij,ajk->aik', V, self.op)

            if is_scalar:
                _new_op1 = 1.j * np.dot(V, self.op)
            else:
                _new_op1 = 1.j * np.einsum("ij,ajk->aik", V, self.op)
            new_bathpoly1_list = []
            for a, n in poly_terms:
                poly = BathPolynomial(
                    coeff     = a,
                    pos_modes = mode_cache[n].copy(),
                    mom_modes = []
                )
                new_bathpoly1_list.extend(
                    self.bathpoly.left_multiply_poly(
                        poly, mu_func, quantum = quantum
                    )
                )

            for poly in new_bathpoly1_list:
                coeff = poly.coeff
                poly.coeff = 1.0
                new_general_list.append(
                    SBGeneralTerm(op = _new_op1 * coeff, bathpoly = poly))

            # --- Quantum Term 2 ---
            # Tensor: Using `np.einsum('ij,ajk->aik', self.op, V)` for matrix
            #         to perform a sum-of-products iteration
            #         Using `np.dot(self.op, V)` for scalar
            # new_bathpoly2_list = self.bathpoly.apply_comm_rho0(mu_func)
            if is_scalar:
                _new_op2 = -1.j * np.dot(self.op, V)
            else:
                _new_op2 = -1.j * np.einsum("aij,jk->aik", self.op, V)
            new_bathpoly2_list = []
            for a, n in poly_terms:
                poly = BathPolynomial(
                    coeff     = a,
                    pos_modes = mode_cache[n].copy(),
                    mom_modes = []
                )
                new_bathpoly2_list.extend(
                    self.bathpoly.right_multiply_poly(
                        poly, mu_func, quantum = quantum
                    )
                )

            for poly in new_bathpoly2_list:
                coeff = poly.coeff
                poly.coeff = 1.0
                new_general_list.append(
                    SBGeneralTerm(op = _new_op2 * coeff, bathpoly = poly)
                )

        else:
            # --- Classical Term 1: {O, V} U(q) bathpoly ---
            _new_op1 = 1.j * comm(V, self.op)
            base_pos_modes = self.bathpoly.pos_modes.copy()
            base_mom_modes = self.bathpoly.mom_modes.copy()
            for a, n in poly_terms:
                new_poly = BathPolynomial(
                    coeff     = self.bathpoly.coeff * a,
                    pos_modes = base_pos_modes.copy(),
                    mom_modes = base_mom_modes.copy()
                )
                new_poly.pos_modes.extend(mode_cache[n].copy())
                new_poly.sort_pos()

                coeff = new_poly.coeff
                new_poly.coeff = 1.0
                new_general_list.append(
                    SBGeneralTerm(op = _new_op1 * coeff, bathpoly = new_poly)
                )

            # --- Term 2: - (V @ op) * U'(q) * \sum_k \mu_{n_k} P_{n_k...} ---
            # Quantum-classical Liouville equation (QCLE, Moyal to first order):
            #   ∂_t rho = -i[H_S,rho] + {H_B,rho} - i[V,rho]U
            #             + 1/2 (V{U,rho} + {U,rho}V),
            # whose Heisenberg adjoint coupling term is
            #   i[V,O]U - V O U'(q) \sum_k \tilde\omega_{n_k} P_{...}.
            # Hence V multiplies on the LEFT (V @ op); keeping the order makes
            # the generator consistent with detailed balance.
            # Notice no 1.j here. The Poisson bracket naturally spits out the classical real term.
            if len(base_mom_modes) > 0:
                # V {U, A} = -V {A, U}: V multiplies on the left (see header).
                if is_scalar:
                    _new_op2 = -np.dot(V, self.op)
                else:
                    _new_op2 = -np.einsum('ij,ajk->aik', V, self.op)

                # Sum over all momenta to remove one by one and multiply by \mu_k
                # Multiply by U'(q) = \sum n * a_n * q^{n-1}
                for k, pk in enumerate(base_mom_modes):
                    mu_k = mu_func(pk.n) # mu_func computes \mu_n
                    new_mom_modes = base_mom_modes.copy()
                    del new_mom_modes[k]

                    for a, n in poly_terms:
                        new_poly = BathPolynomial(
                            coeff     = mu_k * a * n * self.bathpoly.coeff,
                            pos_modes = base_pos_modes.copy(),
                            mom_modes = new_mom_modes.copy()
                        )
                        if n - 1 > 0:
                            new_poly.pos_modes.extend(mode_cache[n - 1].copy())
                            new_poly.sort_pos()

                        coeff = new_poly.coeff
                        new_poly.coeff = 1.0

                        new_general_list.append(
                            SBGeneralTerm(
                                op = _new_op2 * coeff, bathpoly = new_poly
                            )
                        )

        return self.combine(new_general_list)

    @staticmethod
    def combine(term_list: List['SBGeneralTerm']) -> List['SBGeneralTerm']:
        # Dictionary for storing the new terms
        new_term_dict = {}

        for term in term_list:
            key = term.bathpoly._str_poly()
            # Check if the unique polynomials
            if key not in new_term_dict:
                new_term = SBGeneralTerm(
                    op = term.op.copy(),
                    bathpoly = BathPolynomial(
                        coeff     = term.bathpoly.coeff,
                        pos_modes = term.bathpoly.pos_modes.copy(),
                        mom_modes = term.bathpoly.mom_modes.copy()
                    )
                )
                new_term.op = term.op * term.bathpoly.coeff
                new_term.bathpoly.coeff = 1.0
                new_term_dict[key] = new_term
            else:
                new_term_dict[key].op += term.op * term.bathpoly.coeff
        return list(new_term_dict.values())

    @staticmethod
    def combine_pure_system(
        term_list: List['SBGeneralTerm'],
        pure_system_term: 'SBGeneralTerm'
    ) -> List['SBGeneralTerm']:
        # Assert that the pure_system_term is a pure system term
        str_pure_system = pure_system_term.bathpoly._str_poly()
        assert str_pure_system == "", f"Invalid pure system term: {str_pure_system}"

        # Traverse the term_list and combine the terms with the pure_system_term
        # change inplace
        for ii, term in enumerate(term_list):
            if not term.bathpoly.pos_modes and not term.bathpoly.mom_modes:
                # Found the pure system term
                term_list[ii].op += pure_system_term.op

                # break the for loop
                break
        return term_list

    def apply_iLv(
        self,
        poly_coeffs: List[complex],
        Hs: np.ndarray,
        V: np.ndarray,
        mu: np.ndarray,
        mu_func: Callable[[int], complex],
        quantum: bool = True,
        anharmon: float = 0.0,
        beta: float = 1.0
    ) -> List['SBGeneralTerm']:
        terms = self.apply_iLS(Hs)
        terms.extend(self.apply_iLB(
            mu_func, quantum = quantum, anharmon = anharmon, beta = beta))
        terms.extend(self.apply_iLSB(
            poly_coeffs, V, mu_func, quantum = quantum))
        return terms
