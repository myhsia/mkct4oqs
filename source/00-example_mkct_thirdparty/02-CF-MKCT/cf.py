#%%
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages


def _inv_series(c, n):
    c = np.asarray(c, complex)
    d = np.zeros(n, complex); d[0] = 1 / c[0]
    for k in range(1, n):
        d[k] = -np.dot(c[1:k+1], d[k-1::-1]) / c[0]
    return d

def _cf_coeffs(Omega, levels = None):
    O = np.asarray(Omega, complex)
    inv = _inv_series(O, len(O))
    u = -O[0] * inv; u[0] += 1
    q = u[1:]; q[0] -= O[1]
    mu = q[1:]                              # K1(s)=mu[0]/s+mu[1]/s^2+...

    L = len(mu)//2 if levels is None else min(levels, len(mu)//2)
    D, a = [], []
    for _ in range(L):
        D.append(mu[0])
        a.append(mu[1] / mu[0])
        inv = _inv_series(mu, len(mu))
        u = -mu[0] * inv; u[0] += 1
        mu = u[2:]                         # 下一层尾函数的矩系数
    return np.array(D), np.array(a)

def K1_cf(w, Omega, levels = None, eta = 0.0):
    D, a = _cf_coeffs(Omega, levels)
    s = eta + 1j * np.asarray(w, complex)
    F = D[-1] / (s - a[-1])
    for dn, an in zip(D[-2::-1], a[-2::-1]):
        F = dn / (s - an - F)
    return F

# # 例子
Omega = np.array([1 + 0j,
        0.00000000e+00+2.00000000e-01j,
       -4.00351198e-02+0.00000000e+00j,
        3.45670977e-08-8.02107190e-03j,
        1.60844227e-03+2.76536781e-08j,
       -1.21985830e-08+3.22823100e-04j,
       -6.48512357e-05-3.57682834e-09j,
        5.86063969e-10-1.30401413e-05j,
        2.62472925e-06-8.11497663e-11j,
        1.16463618e-10+5.28895703e-07j,
       -1.06710499e-07+6.09272073e-11j,
       -2.40610193e-11-2.15621737e-08j,
        4.36470796e-09-8.07598838e-12j,
        2.39434351e-12+8.85436955e-10j,
       -1.80091635e-10+6.32149466e-13j,
       -1.45920495e-13-3.67434830e-11j,
        7.52396017e-12-2.73328988e-14j,
        2.88334218e-15+1.54708280e-12j,
       -3.19575758e-13-6.85692737e-16j,
        6.21655816e-16-6.63385513e-14j,
        1.38404754e-14+2.89661123e-16j,
       -1.10417471e-16+2.90195137e-15j,
       -6.11258157e-16-3.79405254e-17j,
        1.22094446e-17-1.29257109e-16j,
        2.74099252e-17+3.75270180e-18j,
       -1.11462636e-18+5.81959591e-18j,
       -1.23427887e-18-3.22363976e-19j,
        9.12440852e-20-2.60631855e-19j,
        5.45260042e-20+2.53602608e-20j,
       -6.93497552e-21+1.12168802e-20j,
       -2.24135790e-21-1.86727917e-21j,
        4.94854993e-22-4.25580322e-22j,
        7.33095803e-23+1.28866542e-22j,
       -3.28700152e-23+1.00298139e-23j,
       -3.94479615e-25-8.16673874e-24j,
        1.95774738e-24+4.43395819e-25j,
       -2.49482842e-25+4.45078182e-25j,
       -9.26389851e-26-9.72457963e-26j,
        3.27661866e-26-1.61213384e-26j,
        1.54024511e-27+1.00972859e-26j,
       -2.89203054e-27-4.53203792e-28j])


k1t = np.load(r'../../library/cf_mkct/k_suyu_2.npy')
t1  = np.load(r'../../library/cf_mkct/t_suyu_2.npy')

# 正向（连续傅里叶变换的数值近似）
N = len(k1t)
dt = t1[1] - t1[0]
dw = 2 * np.pi / (N * dt)
w = np.fft.fftshift(np.fft.fftfreq(N, dt)) * 2 * np.pi

# 方法1：用 fft 并乘以 dt
K1w = K1_cf(w, Omega[:15]) #np.fft.fftshift(np.fft.fft(k1t)) * dt
K1w_o = np.fft.fftshift(np.fft.fft(k1t)) * dt

# 逆变换（恢复 k1t）
k1t_restored = np.fft.ifft(np.fft.ifftshift(K1w)) / dt

k1t_restored_o = np.fft.ifft(np.fft.ifftshift(K1w_o)) / dt

with PdfPages('./CF-MKCT@example.pdf') as pdf:
    fig = plt.figure()
    plt.plot(t1, k1t_restored)
    plt.plot(t1, k1t_restored_o,'--')
    plt.xlim(0,500)
    pdf.savefig()
    plt.close()

# %%
