import numpy as np
import os

def _inv_series(c, n):
    c = np.asarray(c, complex)
    d = np.zeros(n, complex); d[0] = 1 / c[0]
    for k in range(1, n):
        d[k] = -np.dot(c[1:k+1], d[k-1::-1]) / c[0]
    return d

def _cf_coeffs(Omega, levels = None):
    O   = np.asarray(Omega, complex)
    inv = _inv_series(O, len(O))
    u   = -O[0] * inv; u[0] += 1
    q   = u[1:]; q[0] -= O[1]
    mu  = q[1:] # K1(s) = mu[0]/s + mu[1]/s^2 + ...

    L = len(mu)//2 if levels is None else min(levels, len(mu)//2)
    D, a = [], []
    for _ in range(L):
        D.append(mu[0])
        a.append(mu[1] / mu[0])
        inv = _inv_series(mu, len(mu))
        u   = -mu[0] * inv; u[0] += 1
        mu  = u[2:] # 下一层尾函数的矩系数
    return np.array(D), np.array(a)

def K1_cf(w, Omega, levels = None, eta = 5e-3):
    D, a = _cf_coeffs(Omega, levels)
    s = eta + 1j * np.asarray(w, complex)
    F = D[-1] / (s - a[-1])
    for dn, an in zip(D[-2::-1], a[-2::-1]):
        F = dn / (s - an - F)
    return F
# TADF: \frac1{S - A_1 - \frac{\Delta_1}{S - A_2 - \frac{\Delta_2}{S - \ldots}}}

def CF_solver(moments_path, tilde_moments_path):
    k1t = np.load(os.path.join(os.path.dirname(
                  os.path.abspath(__file__)), "k_suyu_2.npy"))
    t1  = np.load(os.path.join(os.path.dirname(
                  os.path.abspath(__file__)), "t_suyu_2.npy"))
    re, im = np.loadtxt(moments_path, unpack = True)
    Omega = np.concatenate(([1.0 + 0j], re + 1j * im))
    # Omega = np.delete(Omega, 4)
    # re, im = np.loadtxt(tilde_moments_path, unpack = True)
    # tilde_Omega = np.concatenate(([Omega[1]], re + 1j * im))
    # cf_Omega = np.zeros((Omega.size), complex)
    # cf_Omega[0] = Omega[0]
    # for i in range(1, Omega.size):
    #     for j in range (0, i):
    #         cf_Omega[i] += tilde_Omega[i - j - 1] * Omega[j]
    # print(cf_Omega)
    # print(Omega)
    # Omega = cf_Omega[:]

    # 正向 (连续傅里叶变换的数值近似)
    N = len(t1)
    dt = t1[1] - t1[0]
    w = np.fft.fftshift(np.fft.fftfreq(N, dt)) * 2 * np.pi

    # 方法1: 用 fft 并乘以 dt
    # K1w = K1_cf(w, Omega[:25]) #np.fft.fftshift(np.fft.fft(k1t)) * dt
    K1w_case = K1_cf(w, Omega)
    # K1w_o    = np.fft.fftshift(np.fft.fft(k1t)) * dt

    # 逆变换（恢复 k1t）
    rescale = 1
    k1t_restored_case = np.fft.ifft(np.fft.ifftshift(K1w_case)) / dt
    # k1t_restored_o    = np.fft.ifft(np.fft.ifftshift(K1w_o))    / dt
    CF_outputs = [K1w_case / rescale, k1t_restored_case / rescale]
    return CF_outputs, t1
