"""Fewest-switches surface hopping (FSSH) for the two-level spin-boson model.

Hamiltonian (dimensionless bath coordinates, ``hbar = 1``)::

    H = (ws sigz + Om sigx) + sum_j (w_j/2)(p_j^2 + q_j^2)
        + sum_j (a^2 w_j/4) q_j^4
        + V * q,   V = sigz,   q = sum_j c_j q_j

The electronic (2-level) subsystem is quantum; the bath modes are classical
nuclei.  The electronic problem is solved in the diabatic basis (exact 2x2
propagator for frozen ``H_el``), while the hopping probabilities use the
adiabatic representation.

Adiabatic decomposition of ``H_el = w sigz + Om sigx`` (``w = ws + Q``)::

    R = hypot(w, Om),   phi = atan2(Om, w)
    |+> = ( cos(phi/2),  sin(phi/2)),   E_+ = +R
    |-> = (-sin(phi/2),  cos(phi/2)),   E_- = -R
    <+|sigz|+> =  cos(phi),   <-|sigz|-> = -cos(phi),
    <+|sigz|-> = -sin(phi)
"""

import numpy as np


def _initial_active(psi, phi, rng):
    """Sample the initial active surface from the adiabatic populations."""
    hp = 0.5 * phi
    v0 = np.array([np.cos(hp), np.sin(hp)])
    p0 = abs(v0 @ psi) ** 2
    return 0 if p0 >= rng.random() else 1


def fssh_trajectory(ws, Om, omega, c, q, p, psi, tlist,
                    anharmon = 0.0, rng = None, record_active = False):
    """Propagate one FSSH trajectory.

    Parameters
    ----------
    ws, Om : float
        System bias and tunneling.
    omega, c : (N,) ndarray
        Bath frequencies and couplings.
    q, p : (N,) ndarray
        Initial bath coordinates/momenta (dimensionless).
    psi : (2,) complex ndarray
        Initial *diabatic* electronic wavefunction (normalised).
    tlist : (nT,) ndarray
        Uniform output time grid.
    anharmon : float
        Physical quartic coefficient ``a`` (0 for the harmonic branch).

    Returns
    -------
    rho : (nT, 2, 2) complex ndarray
        Diabatic electronic density matrix ``|psi(t)><psi(t)|`` per step.
    active : (nT,) int ndarray  (only if ``record_active``)
    n_frustrated : int
    """
    if rng is None:
        rng = np.random.default_rng()
    omega = np.asarray(omega, dtype = float)
    c = np.asarray(c, dtype = float)
    nT = len(tlist)
    dt = tlist[1] - tlist[0]
    a2 = float(anharmon) ** 2

    q = np.array(q, dtype = float, copy = True)
    p = np.array(p, dtype = float, copy = True)
    psi = np.array(psi, dtype = complex, copy = True)

    # mass-weighted projection data for momentum rescaling (m_j = 1/w_j)
    chat = c / np.sqrt(np.sum(c * c))
    chat_norm_M = np.sum(chat * chat / omega)          # <chat,chat>_M
    n_frustrated = 0

    rho = np.empty((nT, 2, 2), dtype = complex)
    active_hist = np.empty(nT, dtype = int) if record_active else None

    Q = float(np.dot(c, q))
    phi = np.arctan2(Om, ws + Q)
    active = _initial_active(psi, phi, rng)

    for it in range(nT):
        rho[it] = np.outer(psi, psi.conj())
        if record_active:
            active_hist[it] = active
        if it == nT - 1:
            break

        Q = float(np.dot(c, q))
        w = ws + Q
        R = np.hypot(w, Om)
        phi = np.arctan2(Om, w)
        hp = 0.5 * phi
        ch, sh = np.cos(hp), np.sin(hp)
        v0 = np.array([ch, sh])
        v1 = np.array([-sh, ch])
        chi0 = v0 @ psi
        chi1 = v1 @ psi

        # --- electronic step: exact propagator for frozen H_el at q ---
        H = np.array([[w, Om], [Om, -w]], dtype = complex)
        cd, sd = np.cos(R * dt), np.sin(R * dt)
        psi = cd * psi - 1j * sd * (H @ psi) / R
        # wavefunction after the electronic step (for the hopping decision)
        chi0 = v0 @ psi
        chi1 = v1 @ psi

        # --- fewest-switches hopping ---
        Qdot = float(np.dot(c, omega * p))
        D01 = np.sin(phi) * Qdot / (2.0 * R)           # d_{+-} . dq/dt
        if active == 0 and abs(chi0) > 0:
            prob = -2.0 * np.real(chi0 * np.conj(chi1) * D01) * dt / abs(chi0) ** 2
        elif active == 1 and abs(chi1) > 0:
            prob = -2.0 * np.real(chi1 * np.conj(chi0) * (-D01)) * dt / abs(chi1) ** 2
        else:
            prob = 0.0
        if prob > rng.random():
            new_active = 1 - active
            dE = -2.0 * R if new_active == 1 else 2.0 * R
            if _rescale_momentum(p, omega, chat, chat_norm_M, dE):
                active = new_active
            else:
                n_frustrated += 1

        # --- nuclear velocity-Verlet step on the active surface ---
        Vexp = np.cos(phi) if active == 0 else -np.cos(phi)
        F = -omega * (q + a2 * q ** 3) - c * Vexp
        p = p + 0.5 * dt * F
        q = q + dt * (omega * p)
        Q = float(np.dot(c, q))
        w = ws + Q
        phi = np.arctan2(Om, w)
        Vexp = np.cos(phi) if active == 0 else -np.cos(phi)
        F = -omega * (q + a2 * q ** 3) - c * Vexp
        p = p + 0.5 * dt * F

    if record_active:
        return rho, active_hist, n_frustrated
    return rho, n_frustrated


def _rescale_momentum(p, omega, chat, chat_norm_M, dE):
    """Rescale the momentum component along the NAC direction ``chat`` to
    conserve energy (mass-weighted, ``m_j = 1/w_j``).  Returns False if the
    available kinetic energy is insufficient (frustrated hop)."""
    u = omega * p                                   # physical velocity dq/dt
    kin = np.sum(u * u / (2.0 * omega))
    coef = np.sum(chat * u / omega) / chat_norm_M   # M-projection of u on chat
    u_par = coef * chat
    kin_par = np.sum(u_par * u_par / (2.0 * omega))
    kin_perp = kin - kin_par
    target = kin - dE
    if kin_par <= 0.0:
        return False
    kappa2 = (target - kin_perp) / kin_par
    if kappa2 < 0.0:
        return False
    kappa = np.sqrt(kappa2)
    u = (u - u_par) + kappa * u_par
    p[:] = u / omega
    return True


def run_observables(ws, Om, omega, c, beta, tlist, psi0,
                    quantum = True, anharmon = 0.0, n_traj = 500, chunk = 100,
                    rng = None, seed = None):
    """FSSH single-time observables from a pure initial diabatic state.

    Returns a dict with ``pop`` (nT,2 real), ``cohe_p``, ``cohe_m`` (nT complex).
    Correlations with non-Hermitian time-zero operators are not supported by
    the pure-state FSSH propagation (see ``mash`` for those).
    """
    rho_avg, n_frustrated = run_trajectories(
        ws, Om, omega, c, beta, tlist, psi0,
        quantum = quantum, anharmon = anharmon, n_traj = n_traj, chunk = chunk,
        rng = rng, seed = seed)
    return {
        "pop": np.column_stack((rho_avg[:, 0, 0].real, rho_avg[:, 1, 1].real)),
        "cohe_p": rho_avg[:, 1, 0],      # Tr[sigma_+ rho] = rho_10
        "cohe_m": rho_avg[:, 0, 1],      # Tr[sigma_- rho] = rho_01
        "n_frustrated": n_frustrated,
    }


def run_trajectories(ws, Om, omega, c, beta, tlist, psi0,
                     quantum = True, anharmon = 0.0, n_traj = 500, chunk = 100,
                     rng = None, seed = None):
    """Run an FSSH ensemble and return the averaged diabatic density matrix.

    Returns
    -------
    rho_avg : (nT, 2, 2) complex ndarray
    n_frustrated : int
    """
    from surface_hopping.bath import sample_bath
    if rng is None:
        rng = np.random.default_rng(seed)
    nT = len(tlist)
    rho_sum = np.zeros((nT, 2, 2), dtype = complex)
    n_frustrated = 0
    done = 0
    while done < n_traj:
        m = min(chunk, n_traj - done)
        q_all, p_all = sample_bath(omega, beta, quantum = quantum,
                                   n_traj = m, rng = rng)
        for i in range(m):
            rho, nf = fssh_trajectory(ws, Om, omega, c, q_all[i], p_all[i],
                                      psi0, tlist, anharmon = anharmon, rng = rng)
            rho_sum += rho
            n_frustrated += nf
        done += m
    return rho_sum / n_traj, n_frustrated
