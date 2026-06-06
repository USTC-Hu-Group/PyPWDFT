# -*- coding: utf-8 -*-
"""
Created on Mon Oct  2 12:27:56 2023

@author: Jun Gao
"""

import time
import numpy as np
from src.base.wavefun import dot_w, horzcat_w, qr_w, copy_w
from src.scf.iteraux import genX0
from settings import kss


def chebyfilt_cpu(mol, H, X, ncol, degree, laninter):
    """
    CPU: lanczos + chebyfilt
    """

    stime = time.time()

    if kss.lanczos is None or (kss.scf_inner_iter - 1) % laninter == 0:
        v0 = genX0(mol, 1)

        beta = np.linalg.norm(v0.psi)
        v = v0 / beta
        V = copy_w(v)
        Hv = H * v
        h = dot_w(V.T, Hv)
        T = h
        f = Hv - V * h

        # ONE STEP OF REORTHOGONALIZATION
        s = dot_w(V.T, f)
        h = h + s
        f = f - V * s

        """
            --- M A I N    L O O P ---
        """
        for j in range(1, ncol * 2):
            beta = np.linalg.norm(f.psi)
            T = np.insert(T, j, 0, axis=0)
            T[j, j - 1] = beta
            v = f / beta
            V = horzcat_w(V, v)
            Hv = H * v
            h = dot_w(V.T, Hv)
            f = Hv - dot_w(V, h)

            # ONE STEP OF REORTHOGONALIZATION
            s = dot_w(V.T, f)
            h = h + s
            f = f - dot_w(V, s)
            T = np.hstack((T, h))
            d = np.sort(np.real(np.linalg.eigvalsh(T)))
        kss.lanczos = d
    else:
        d = kss.lanczos

    lb = d[ncol]
    ub = 1.01 * d[2 * ncol - 1]
    print(f"lb = {lb:.4f}, ub = {ub:.4f}, degree = {degree}")
    etime_lanczos = time.time()
    print(f"Time for lanczos is {(etime_lanczos - stime):.4f} s")

    # ---------------------------------------------------------------
    stime_chebyfilt = time.time()
    """
        chebyfilt function
    """
    e = (ub - lb) / 2
    c = (ub + lb) / 2
    sigma = e / (lb - ub)
    sigma1 = sigma
    Y = H * X - dot_w(X, c)
    Y = dot_w(Y, sigma1 / e)
    for i in range(1, degree):
        sigma2 = 1 / (2 / sigma1 - sigma)
        Y1 = dot_w((H * Y - dot_w(Y, c)), 2 * sigma2 / e) - dot_w(
            X, (sigma * sigma2)
        )
        X = Y
        Y = Y1
        sigma = sigma2
    etime_chebyfilt = time.time()
    print(f"Time for chebyfilt is {(etime_chebyfilt - stime_chebyfilt):.4f} s")
    # ---------------------------------------------------------------

    X, _ = qr_w(Y, 0)
    HX = H * X
    G = dot_w(X.T, HX)

    # ---------------------------------------------------------------
    stime_eigvalsh = time.time()
    vals = np.linalg.eigvalsh(G)
    etime_eigvalsh = time.time()
    print(f"Time for eigvalsh is {(etime_eigvalsh - stime_eigvalsh):.4f} s")
    # ---------------------------------------------------------------

    ev = np.sort(np.real(vals))

    etime = time.time()
    kss.kseigs_time[-1] += etime - stime
    print(f"!!! Time for {kss.kseigs_name} is {(etime-stime):.4f} s")
    return X, ev


def chebyfilt_gpu(mol, H, X, ncol, degree, laninter):
    """
    GPU: lanczos + chebyfilt
    """

    import cupy as cp

    stime = time.time()

    if kss.lanczos is None or (kss.scf_inner_iter - 1) % laninter == 0:
        v0 = genX0(mol, 1)

        beta = cp.linalg.norm(v0.psi)
        v = v0 / beta
        V = copy_w(v)
        Hv = H * v
        h = dot_w(V.T, Hv)
        T = h
        f = Hv - V * h

        # ONE STEP OF REORTHOGONALIZATION
        s = dot_w(V.T, f)
        h = h + s
        f = f - V * s

        """
            --- M A I N    L O O P ---
        """
        for j in range(1, 2 * ncol):
            beta = cp.linalg.norm(f.psi)
            # T = cp.insert(T, j, 0,axis=0)
            T = cp.vstack((T, cp.zeros((1, T.shape[0]), dtype=cp.complex128)))
            T[j, j - 1] = beta
            v = f / beta
            V = horzcat_w(V, v)
            Hv = H * v
            h = dot_w(V.T, Hv)
            f = Hv - dot_w(V, h)
            #% ONE STEP OF REORTHOGONALIZATION
            s = dot_w(V.T, f)
            h = h + s
            f = f - dot_w(V, s)
            T = cp.hstack((T, h))
            d = cp.sort(cp.real(cp.linalg.eigvalsh(T)))
        kss.lanczos = d
    else:
        d = kss.lanczos

    lb = d[ncol]
    ub = 1.01 * d[2 * ncol - 1]
    print(f"lb = {lb:.4f}, ub = {ub:.4f}, degree = {degree}")
    etime_lanczos = time.time()
    print(f"Time for lanczos is {(etime_lanczos - stime):.4f} s")

    # ---------------------------------------------------------------
    stime_chebyfilt = time.time()
    """
        chebyfilt function
    """
    e = (ub - lb) / 2
    c = (ub + lb) / 2
    sigma = e / (lb - ub)
    sigma1 = sigma
    Y = H * X - dot_w(X, c)
    Y = dot_w(Y, sigma1 / e)
    for i in range(1, degree):
        sigma2 = 1 / (2 / sigma1 - sigma)
        Y1 = dot_w((H * Y - dot_w(Y, c)), 2 * sigma2 / e) - dot_w(
            X, (sigma * sigma2)
        )
        X = Y
        Y = Y1
        sigma = sigma2
    etime_chebyfilt = time.time()
    print(f"Time for chebyfilt is {(etime_chebyfilt - stime_chebyfilt):.4f} s")
    # ---------------------------------------------------------------

    X, _ = qr_w(Y, 0)
    HX = H * X
    G = dot_w(X.T, HX)
    print(f"G.shape: {G.shape}")

    # ---------------------------------------------------------------

    stime_eigvalsh = time.time()
    # start_event = cp.cuda.Event()
    # end_event = cp.cuda.Event()
    # start_event.record()

    vals = cp.linalg.eigvalsh(G)

    # end_event.record()
    # end_event.synchronize()
    etime_eigvalsh = time.time()

    # 计算GPU操作的实际时间间隔（毫秒）
    # elapsed_time_s = cp.cuda.get_elapsed_time(start_event, end_event) / 1000
    # del start_event, end_event
    print(
        f"Time[time.time] for eigvalsh is {(etime_eigvalsh - stime_eigvalsh):.4f} s"
    )
    # print(f"Time[cp.cuda.Event] for eigvalsh is {elapsed_time_s:.4f} s")
    # ---------------------------------------------------------------

    ev = cp.sort(cp.real(vals))

    etime = time.time()
    kss.kseigs_time[-1] += etime - stime
    print(f"!!! Time for {kss.kseigs_name} is {(etime-stime):.4f} s")
    return X, ev


def lanczos(H, v0, k):
    """
    Perform k-step Lanczos iterations.
    This version of Lanzos performs full (re)orthogonalization
    instead of using a 3-term recurrence. It doesn't check
    for early convergence (i.e., an invariant subspace is found
    before the kth step of Lanczos is completed.)

    Parameters
    ----------
    H : Ham
        Hamiltonian.
    v0 : Wavefun
        Wavefunction.
    k : int
        The number of Lanczos iterations.

    Returns
    -------
    T : array_like
        The projection of H in the Krylov subspace spanned by columns of V.
    V : Wavefun
        Stores the Lanczos vectors.
    f : Wavefun
        Stores the residual vector.

    """

    beta = np.linalg.norm(v0.psi)
    v = v0 / beta
    V = copy_w(v)
    Hv = H * v
    h = dot_w(V.T, Hv)
    T = h
    f = Hv - V * h

    # ONE STEP OF REORTHOGONALIZATION
    s = dot_w(V.T, f)
    h = h + s
    f = f - V * s

    """
        --- M A I N    L O O P ---
    """
    for j in range(1, k):
        beta = np.linalg.norm(f.psi)
        T = np.insert(T, j, 0, axis=0)
        T[j, j - 1] = beta
        v = f / beta
        V = horzcat_w(V, v)
        Hv = H * v
        h = dot_w(V.T, Hv)
        f = Hv - dot_w(V, h)
        # ONE STEP OF REORTHOGONALIZATION
        s = dot_w(V.T, f)
        h = h + s
        f = f - dot_w(V, s)
        T = np.hstack((T, h))

    return T, V, f


def chebyfilt(H, X, degree, lb, ub):
    """
    Apply p(H) to X to obtain Y = p(H)*X, where p(lambda) is a shifted
    and scaled Chebyshev polynomial of degree 'degree'.  The polynomial
    is bounded between -1 and 1 within [lb,ub].

    Parameters
    ----------
    H : Ham
        Hamiltonian.
    X : Wavefun
        Wavefunction.
    degree : int
        The degree of the Chebyshev polynomial.
    lb : folat
        The lower bound of the interval in which the
        polynomial is bounded between -1 and 1.
    ub : float
        The upper bound of the interval in which the
        polynomial is bounded between -1 and 1.

    Returns
    -------
    Y : Wavefun
        Wavefunction Y = p(H)*X.

    """

    e = (ub - lb) / 2
    c = (ub + lb) / 2
    sigma = e / (lb - ub)
    sigma1 = sigma
    Y = H * X - dot_w(X, c)
    Y = dot_w(Y, sigma1 / e)
    for i in range(1, degree):
        sigma2 = 1 / (2 / sigma1 - sigma)
        Y1 = dot_w((H * Y - dot_w(Y, c)), 2 * sigma2 / e) - dot_w(
            X, (sigma * sigma2)
        )
        X = Y
        Y = Y1
        sigma = sigma2

    return Y
