import numpy as np
from liouvillian.bath_mode import BathMode
from liouvillian.bath_polynomial import BathPolynomial
from liouvillian.utils import comm
from dataclasses import dataclass
from typing import List, Callable, Literal
from numpy.typing import NDArray
from copy import deepcopy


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

    def project_to_A_list(
        self,
        A_list: np.ndarray,
        sigma_0_list: np.ndarray,
        expval_func: Callable[[str], complex],
        projection: Literal["scalar", "matrix"] = "scalar",
    ) -> complex | NDArray[np.complex128]:
        """
        Projection onto the system operator(s).
        projection : {"scalar", "matrix"}
        - scalar: Standard MKCT projection
            Ω = (O, A) / (A, A)
          using the Mori inner product
            (X,Y) = Tr(X Y† σ0) Tr_B(...).
        - matrix: Population MKCT projection.
            Ω_ij = (O_j, A_i)
          in an operator basis {A_i}.
          No explicit denominator, since the population formulation projects
          onto an operator basis rather than a single normalized operator.
        """
        # Bath contribution is common to both cases
        expval_bath = self.bathpoly.expval(expval_func)
        if projection == "scalar":
            if A_list.ndim       != 2 or self.op.ndim != 2:
                raise ValueError("A and O must be single operators.")
            if sigma_0_list.ndim != 2:
                raise ValueError("sigma_0 must be a density matrix.")
            if sigma_0_list.shape != A_list.shape:
                raise ValueError(
                    "sigma_0 and A must have identical matrix dimension.")
            denominator = np.trace(A_list  @ A_list.conj().T @ sigma_0_list)
            expval_sys  = np.trace(self.op @ A_list.conj().T @ sigma_0_list)
            Omega = expval_sys / denominator * expval_bath
        elif projection == "matrix":
            dim = A_list.shape[0]
            if A_list.ndim      != 3:
                raise ValueError("The shape (N, d, d) of A is expected.")
            if self.op.ndim     != 3:
                raise ValueError("The shape (N, d, d) of O is expected.")
            if self.op.shape    != A_list.shape:
                raise ValueError("A and O must have identical shape (N, d, d).")
            Omega = np.zeros((dim, dim), dtype = np.complex128)
            # Omega = np.einsum(
            #     "jab,iba->ji", self.op, A_list.conj()) * expval_bath
            for i in range(dim):
                for j in range(dim):
                    expval_sys = np.trace(self.op[j] @ A_list[i].conj().T)
                    Omega[j, i] = expval_sys * expval_bath
        else:
            raise ValueError(f"Unknown projection mode: {projection}")
        return Omega

    def apply_iLS(
        self,
        Hs: np.ndarray
    ) -> List['SBGeneralTerm']:
        new_op = 1.j * comm(Hs, self.op)
        return [SBGeneralTerm(op = new_op, bathpoly = deepcopy(self.bathpoly))]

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
            coeff = poly.coeff
            new_op = coeff * self.op
            poly.coeff = 1.0
            new_general_list.append(SBGeneralTerm(op = new_op, bathpoly = poly))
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
        a_n = poly_coeffs[:-1]
        order_list = list(reversed(range(1, len(a_n) + 1)))
        if quantum:
            poly_interactions = []
            for a, n in zip(a_n, order_list):
                # if np.allclose(a, 0.0, atol=1e-10):
                #     continue
                modes = [BathMode(1, 0) for _ in range(n)]
                poly = BathPolynomial(coeff = a, pos_modes = modes, mom_modes = [])
                poly_interactions.append(poly)

        new_general_list = []
        if quantum:
            # --- Quantum Term 1: 1.j * [V, op] * U(q) * bathpoly ---
            # Tensor: Using `np.einsum('ij,ajk->aik', V, self.op)` for matrix
            #         to perform a sum-of-products iteration
            #         Using `np.dot(V, self.op)` for scalar
            if self.op.ndim == 2:
                _new_op1 = 1.j * np.dot(V, self.op)
            else:
                _new_op1 = 1.j * np.einsum('ij,ajk->aik', V, self.op)
            new_bathpoly1_list = []
            for poly in poly_interactions:
                new_bathpoly1_list += self.bathpoly.left_multiply_poly(
                    poly, mu_func, quantum = quantum)

            for poly in new_bathpoly1_list:
                new_op1 = _new_op1 * poly.coeff
                poly.coeff = 1.0
                new_general_list.append(
                    SBGeneralTerm(op = new_op1, bathpoly = poly))

            # --- Quantum Term 2 ---
            # Tensor: Using `np.einsum('ij,ajk->aik', self.op, V)` for matrix
            #         to perform a sum-of-products iteration
            #         Using `np.dot(self.op, V)` for scalar
            # new_bathpoly2_list = self.bathpoly.apply_comm_rho0(mu_func)
            if self.op.ndim == 2:
                _new_op2 = -1.j * np.dot(self.op, V)
            else:
                _new_op2 = -1.j * np.einsum('aij,jk->aik', self.op, V)
            new_bathpoly2_list = []
            for poly in poly_interactions:
                new_bathpoly2_list += self.bathpoly.right_multiply_poly(
                    poly, mu_func, quantum = quantum)

            for poly in new_bathpoly2_list:
                new_op2 = _new_op2 * poly.coeff
                poly.coeff = 1.0
                new_general_list.append(
                    SBGeneralTerm(op = new_op2, bathpoly = poly))

        else:
            # --- Classical Term 1: {O, V} U(q) bathpoly ---
            _new_op1 = 1.j * comm(V, self.op)
            for a, n in zip(a_n, order_list):
                new_poly = deepcopy(self.bathpoly)
                new_poly.coeff *= a
                new_poly.pos_modes += [BathMode(1, 0) for _ in range(n)]
                new_poly.sort_pos()

                new_op1 = _new_op1 * new_poly.coeff
                new_poly.coeff = 1.0
                new_general_list.append(SBGeneralTerm(
                    op = new_op1, bathpoly = new_poly))

            # --- Term 2: - (op @ V) * U'(q) * \sum_k \mu_{n_k} P_{n_k...} ---
            # Notice no 1.j here. The Poisson bracket naturally spits out the classical real term.
            if len(self.bathpoly.mom_modes) > 0:
                if self.op.ndim == 2:
                    _new_op2 = -np.dot(self.op, V)
                else:
                    _new_op2 = -np.einsum('aij,jk->aik', self.op, V)

                # Sum over all momenta to remove one by one and multiply by \mu_k
                for k, pk in enumerate(self.bathpoly.mom_modes):
                    mu_k = mu_func(pk.n) # mu_func computes \mu_n
                    new_mom_modes = self.bathpoly.mom_modes[:k] + self.bathpoly.mom_modes[k+1:]

                    # Multiply by U'(q) = \sum n * a_n * q^{n-1}
                    for a, n in zip(a_n, order_list):
                        new_poly = BathPolynomial(
                            coeff = mu_k * a * n * self.bathpoly.coeff,
                            pos_modes = deepcopy(self.bathpoly.pos_modes),
                            mom_modes = new_mom_modes
                        )
                        if n - 1 > 0:
                            new_poly.pos_modes += [BathMode(1, 0) for _ in range(n - 1)]
                            new_poly.sort_pos()

                        new_op2 = _new_op2 * new_poly.coeff
                        new_poly.coeff = 1.0
                        new_general_list.append(SBGeneralTerm(
                            op = new_op2, bathpoly = new_poly))

        return self.combine(new_general_list)

    @staticmethod
    def combine(term_list: List['SBGeneralTerm']) -> List['SBGeneralTerm']:
        # get the unique polynomials
        poly_str_list = [str(term.bathpoly) for term in term_list]
        unique_str_list = list(set(poly_str_list))

        # use a dictionary to store the new terms
        new_term_dict = {s: None for s in unique_str_list}

        for term in term_list:
            s = str(term.bathpoly)
            if new_term_dict[s] is None:
                new_term_dict[s] = deepcopy(term)
                new_term_dict[s].op = term.op * term.bathpoly.coeff
                new_term_dict[s].bathpoly.coeff = 1.0
            else:
                new_term_dict[s].op += term.op * term.bathpoly.coeff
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
            str_term = term.bathpoly._str_poly()
            if str_term == "":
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
        terms = []
        terms += self.apply_iLS(Hs)
        terms += self.apply_iLB(
            mu_func, quantum = quantum, anharmon = anharmon, beta = beta)
        terms += self.apply_iLSB(poly_coeffs, V, mu_func, quantum = quantum)
        return terms
