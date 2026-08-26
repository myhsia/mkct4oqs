import numpy as np
from scipy.linalg import expm
from numba import njit, prange

import time
from dataclasses import dataclass, field

@njit
def Cw(s, Omega, Ks, C0, ):
    # the fourier laplace transform of the GQME correlation function
    # tilde_C(s) = (s * I - Omega - Ks)^(-1) * C0
    # deno = s * np.identity(Omega.shape[0], dtype=np.complex128) - Omega - Ks
    # return np.dot(np.linalg.pinv(deno), C0)

    # use more robust method to compute the inverse
    epsilon = 1e-12
    deno = (s + epsilon) * np.identity(Omega.shape[0], dtype = np.complex128) - Omega - Ks
    # use np.linalg.solve to solve the linear system
    Cw_val = np.linalg.solve(deno, C0)
    return Cw_val


# @njit(parallel=True)
@njit
def eval_Cw(Omega, s_arr, Ks_arr, C0):
    # evaluate the fourier-lapace transform at the sampled s grids

    # allocate the output array
    Cw_vals = np.zeros((s_arr.shape[0], Omega.shape[0], Omega.shape[0]), dtype = np.complex128)

    # evaluate Cw for each frequency
    # for i in prange(s_arr.shape[0]):
    for i in range(s_arr.shape[0]):
        Cw_vals[i] = Cw(s_arr[i], Omega, Ks_arr[i], C0)
    return Cw_vals


@njit
def rectangular_convolution(C_history, K, dt):
    conv = np.zeros_like(C_history[0], dtype = np.complex128)
    for j in range(len(C_history)):
        conv += np.dot(K[j], C_history[-j-1])
    return conv * dt


def get_transfer_tensors(Omega_1, K1t, dt, mem_len: int = 100):
    """
    Obtain the transfer tensors from the memory kernel K1t.
    and the frequency matrix Omega_1.
    """
    # get the memory length of the TTM
    mem_len = min(mem_len, K1t.shape[0])

    # get the dimension of the frequency matrix
    dim = Omega_1.shape[0]

    # allocate the TTs
    T = np.zeros((mem_len, dim, dim), dtype = np.complex128)

    # the first tensor is related to the frequency matrix
    # see the Left-RectangleRule in
    # J. Chem. Theory Comput. 2025,21,5037−5048
    # https://doi.org/10.1021/acs.jctc.5c00396
    T[0] = np.identity(dim, dtype = np.complex128) + dt * Omega_1

    for i in range(1, mem_len):
        # get the i-th memory kernel
        K1t_i = K1t[i-1, :, :]

        # get the transfer tensor
        T[i] = dt**2 * K1t_i
    return T

def get_TTM_1(Omega_1, K1t, dt, mem_len: int = 100):
    # unpublished result from  L. P. Lindoy and J. Lee
    """
    Obtain the transfer tensors from the memory kernel K1t.
    and the frequency matrix Omega_1.
    """
    # get the memory length of the TTM
    mem_len = min(mem_len, K1t.shape[0])

    # get the dimension of the frequency matrix
    dim = Omega_1.shape[0]

    # allocate the TTs
    T = np.zeros((mem_len, dim, dim), dtype = np.complex128)

    # initialize the values
    # T[:, :, :] = dt**2 * K1t[:mem_len, :, :]
    # T[0, :, :] += 0.5 * dt**2 * np.dot(Omega_1, Omega_1) + (np.identity(dim) + Omega_1 * dt)


    # the first tensor is
    T[0] = np.identity(dim, dtype = np.complex128) + dt * Omega_1
    T[0] += 0.5 * dt**2 * (Omega_1 @ Omega_1 + K1t[0, :, :])

    # the rest of the transfer tensors are related to the memory kernel
    for i in range(1, mem_len):
        # get the i-th memory kernel
        K1t_i = K1t[i, :, :]

        # get the transfer tensor
        T[i] = dt**2 * K1t_i


    return T


def get_ttm_euler(Omega_1, K1t, dt, mem_len: int = 100):
    """
    Obtain the transfer tensors from the memory kernel K1t.
    and the frequency matrix Omega_1.
    """
    # get the memory length of the TTM
    mem_len = min(mem_len, K1t.shape[0])

    # get the dimension of the frequency matrix
    dim = Omega_1.shape[0]

    # allocate the TTs
    T = np.zeros((mem_len, dim, dim), dtype = np.complex128)

    # the first tensor is related to the frequency matrix
    # see the Left-RectangleRule in
    # J. Chem. Theory Comput. 2025,21,5037−5048
    # https://doi.org/10.1021/acs.jctc.5c00396
    T[0] = np.identity(dim, dtype = np.complex128) + dt * Omega_1

    for i in range(mem_len):
        # get the i-th memory kernel
        K1t_i = K1t[i, :, :]

        # get the transfer tensor
        T[i] += dt**2 * K1t_i
    return T

def get_ttm_mpi(Omega_1, K1t, dt, mem_len: int = 100):
    # the mid point integration (MPI) method
    mem_len = min(mem_len, K1t.shape[0])
    if mem_len == K1t.shape[0]:
        mem_len -= 1  # avoid out of bounds error

    # evaluate the system propagation matrix for dt and half dt
    G = expm(Omega_1 * dt)
    Gh = expm(Omega_1 * dt / 2)

    # obtain the middle point kernel values
    K1t_mp = 0.5 * (K1t[:-1, :, :] + K1t[1:, :, :])

    # allocate the TTs
    T = np.zeros((mem_len, Omega_1.shape[0], Omega_1.shape[0]), dtype = np.complex128)

    # the first tensor
    T[0] = G + dt**2 * np.dot(Gh, K1t_mp[0])

    # the rest
    for i in range(1, mem_len):
        # get the i-th memory kernel
        T[i] = dt**2 * np.dot(Gh, K1t_mp[i])
    return T



# jit parallelized function to evolve the TTM
# @njit(parallel=True)
@njit
def ttm_evolve_step(C, T, m, n, dim):
    # allocate the partial result
    kmax = min(m, n + 1)
    partial_results = np.zeros((kmax, dim, dim), dtype = np.complex128)

    # transfer tensor propagation
    # for k in prange(kmax):
    for k in range(kmax):
        partial_results[k] = np.dot(T[k], C[n - k])

    # reduce the partial results to get the next state
    return np.sum(partial_results, axis = 0)

@njit(fastmath = True, parallel = False)
def ttm_evolve_step_fast(C, T, n, dim):
    """
    Optimized step function.
    1. Removes 'partial_results' allocation (Huge Speedup).
    2. Accumulates matrix products directly into result.
    3. Uses fastmath for vectorization hints.
    """
    # Allocate only the result matrix (dim x dim), not (kmax x dim x dim)
    res = np.zeros((dim, dim), dtype = np.complex128)

    kmax = min(len(T), n + 1)

    # We iterate backwards through C history corresponding to forward T
    # Convolution: Sum( T[k] @ C[n-k] )

    # Note: parallel=True can be used here using prange if 'dim' is very large (>100),
    # but for typical open quantum systems (dim < 50), serial execution
    # avoids thread overhead inside the inner loop.
    for k in range(kmax):
        # In-place accumulation of matrix product
        # Numba handles `+= dot()` efficiently without large temp arrays
        res += np.dot(T[k], C[n - k])

    return res

def ttm_evolve(C0, T, dt, tf):
    m = T.shape[0]
    dim0, dim1 = C0.shape
    n_steps = int(tf / dt)

    t = np.zeros(n_steps + 1, dtype = np.float64)
    C = np.zeros((n_steps + 1, dim0, dim1), dtype = np.complex128)
    C[0] = C0

    T_rev = np.ascontiguousarray(T[::-1])
    AXES_SPEC = ([0, 2], [0, 1])

    VERBOSITY = 20

    start_time = time.perf_counter()
    for n in range(n_steps):
        t[n + 1] = t[n] + dt
        C[n + 1] = ttm_evolve_step(C[:n+1], T, m, n, dim0)

        # every 1/20 percentage of the total time done, print the progress
        if n_steps // VERBOSITY > 5:
            if n % (n_steps // VERBOSITY) == 0:
                time_elapsed = time.perf_counter() - start_time
                print(f"Progress: {n / n_steps * 100:.2f}%. Time elapsed: {time_elapsed:.2f}s")
    return t, C

def estimate_memory_length(K1t, threshold = 1e-5):
    if threshold==None:
        return K1t.shape[0]

    # allocate the Euclidean norm of the kernel
    norm = np.zeros(K1t.shape[0], dtype = np.float64)

    # evaluate the norm
    for i in range(K1t.shape[0]):
        norm[i] = np.linalg.norm(K1t[i, :, :])

    # since the norm monotonically decreases, we can find the first index
    # where the norm is less than the threshold
    n_mem = np.sum(norm / norm[0] > threshold)
    return n_mem



@dataclass
class MoriGQMESolver:
    Omega: np.ndarray
    t: np.ndarray
    Kt: np.ndarray
    # take into account of the zero-frequency artifact of
    # FFT solution of convolution ivt
    N_artifact: int = 50
    # A few snapshots in the time-domain to correct the
    # zero-frequency artifact
    C_history: list = field(default_factory = list)
    N_time_domain_correction: int = 300
    tmem: float = field(init = False, repr = False)


    @classmethod
    def init(cls, Omega, t, Kt, rescale = 1.0):
        # rescale the Kt matrix
        Kt /= rescale**2

        # rescale the Omega matrix
        Omega = Omega / rescale

        # create an instance of the class
        return cls(Omega, t, Kt)


    def solve(self, sc_correction = False, print_time = True, conv_domain = 'frequency', tf = None, rtol = 1e-5, time_domain_algorithm = 'middle_point'):
        if conv_domain == 'frequency':
            # efficiently solve the problem in the frequency domain
            time_freq = time.perf_counter()
            Ct_mkct = self._solve_freq()
            time_freq = time.perf_counter() - time_freq

            if sc_correction:
                # short time-domain evolution
                time_time = time.perf_counter()
                tf_sc_correction = self.t[self.N_time_domain_correction]
                _, Ct_mkct_initial = self._solve_time_domain(tfout = tf_sc_correction, rtol = rtol, algorithm = time_domain_algorithm)
                time_time = time.perf_counter() - time_time

                # compute the global correction
                ref = Ct_mkct_initial[self.N_artifact:, :, :]
                size = ref.shape[0]
                dat = Ct_mkct[self.N_artifact-1:self.N_artifact-1+size, :, :]
                corr = np.mean(ref - dat, axis = 0)

                # apply the correction to the frequency-domain solution
                Ct_mkct[:, :, :] += corr[None, :, :]

            # print the time taken for each step
            if print_time:
                print(f"Time taken for frequency-domain solution: {time_freq:.2f} seconds")
                if sc_correction:
                    print(f"Time taken for time-domain correction: {time_time:.2f} seconds")
        elif conv_domain == 'time':
            if tf is None:
                raise ValueError("For time-domain convolution, tf must be specified.")

            # solve the problem in the time domain
            time_time = time.perf_counter()
            tout, Ct_mkct = self._solve_time_domain(tfout = tf, rtol = rtol, algorithm = time_domain_algorithm)
            time_time = time.perf_counter() - time_time

            # tout = self.t[:Ct_mkct.shape[0]]

            # print(f"{Ct_mkct.shape=} {self.t.shape=}")


            return tout, Ct_mkct

            if print_time:
                print(f"Time taken for time-domain solution: {time_time:.2f} seconds")
        else:
            raise ValueError(f"Unknown convolution domain: {conv_domain}. Use 'frequency' or 'time'.")

        return self.t, Ct_mkct


    def _solve_freq(self, epsilon = None, N_time_domain = 100):
        dt = self.t[1] - self.t[0]
        N = self.t.shape[0]
        N_pad = int(1.2 * N)
        t_pad = np.arange(N_pad) * dt

        if epsilon is None:
            epsilon = 5.0 / self.t[-1]

        # frequency axis
        # w = np.fft.fftfreq(self.t.shape[0], self.t[1] - self.t[0]) * 2 * np.pi
        # s = 1.j * w

        # w = np.fft.fftfreq(N, dt) * 2 * np.pi
        # s = epsilon + 1.j * w

        w_pad = np.fft.fftfreq(N_pad, dt) * 2 * np.pi
        # s_pad = epsilon + 1.j * w_pad
        s_pad = 1.j * w_pad


        # do the fft along the time axis
        # Ks = np.fft.fft(self.Kt, axis=0) * (self.t[1] - self.t[0])

        Kt_damped = self.Kt # * np.exp(-epsilon * self.t)[:, np.newaxis, np.newaxis]
        # Ks = np.fft.fft(Kt_damped, axis=0) * dt

        shape = list(Kt_damped.shape)
        shape[0] = N_pad
        Kt_padded = np.zeros(shape, dtype = np.complex128)
        Kt_padded[:N, :, :] = Kt_damped
        t_pad_region = t_pad[N:] - t_pad[N-1]
        gamma = 5.0 / (t_pad[-1] - t_pad[N])
        decay_curve = np.exp(-gamma * t_pad_region)[:, np.newaxis, np.newaxis]
        Kt_padded[N:, :, :] = Kt_damped[-1] * decay_curve
        Ks_pad = np.fft.fft(Kt_padded, axis = 0) * dt


        # compute the frequency-domain correlation function
        C0 = np.identity(self.Omega.shape[0], dtype = np.complex128)
        # Cw_vals = eval_Cw(self.Omega, s, Ks, C0)
        Cw_padded = eval_Cw(self.Omega, s_pad, Ks_pad, C0)


        # inverse fft to get the correlation function in the time domain
        # Ct_mkct = np.fft.ifft(Cw_vals, axis=0) / (self.t[1] - self.t[0])

        # Ct_raw = np.fft.ifft(Cw_vals, axis=0) / dt
        # Ct_mkct = Ct_raw * np.exp(epsilon * self.t)[:, np.newaxis, np.newaxis]

        Ct_raw_padded = np.fft.ifft(Cw_padded, axis = 0) / dt
        Ct_truncated = Ct_raw_padded[:N, :, :]
        # exp_factor = np.exp(epsilon * self.t)[:, np.newaxis, np.newaxis]
        Ct_mkct = Ct_truncated # * exp_factor

        # ensure the initial condition (to remove gibbs phenomenon)
        tfout = (N_time_domain - 1) * dt
        Ct_mkct[:N_time_domain] = self._solve_time_domain(tfout, rtol = 1e-8, algorithm = 'middle_point')[1]
        return Ct_mkct

    def _solve_time_domain(self, tfout, rtol = 1e-5, algorithm = 'left_rectangle'):
        # the initial condition
        C0 = np.identity(self.Omega.shape[0], dtype = np.complex128)


        # estimate the memory length
        nmem = estimate_memory_length(self.Kt, threshold = rtol)


        # evaluate the transfer tensors
        dt = self.t[1] - self.t[0]
        if algorithm == 'left_rectangle':
            T = get_transfer_tensors(self.Omega, self.Kt, dt, mem_len = nmem)
        elif algorithm == 'ttm1':
            T = get_TTM_1(self.Omega, self.Kt, dt, mem_len = nmem)
        elif algorithm == 'euler':
            T = get_ttm_euler(self.Omega, self.Kt, dt, mem_len = nmem)
        elif algorithm == 'middle_point':
            T = get_ttm_mpi(self.Omega, self.Kt, dt, mem_len = nmem)
        else:
            raise ValueError(f"Unknown algorithm: {algorithm}. Use 'left_rectangle' or 'ttm1'.")

        # evolve the system using the TTM
        tf = tfout
        t, Ct = ttm_evolve(C0, T, dt, tf)

        return t, Ct

