# -*- coding: utf-8 -*-
"""
Created on Tue Jun 11 21:25:01 2024

@author: Jun Gao
"""

import time
import numpy as np
from src.base.wavefun import (
    ncols,
    qr_w,
    norm_w,
    dot_w,
    div_w,
    horzcat_w,
    copy_w,
)
from src.util.tools import n2c
from src.util.pypwdft_math import ges, cholesky
from settings import kss


def ppcg_cpu(H, X0, prec, maxit, block_size):
    """
    Compute the smallest eigenvalue and eigenvector of the Kohn-Sham
    Hamiltonian using the projected preconditioned conjugate
    gradient (PPCG) algorithm.

    Parameters
    ----------
    H : Ham
        a Hamiltonian object.
    X0 : Wavefun
        the initial guess of the wave function in Fourier space (Wavefun object).
    prec : Wavefun
        preconditioner.
    maxit : int
        maximum eigmethod iterations allowed.

    Returns
    -------
    X : Wavefun
        S corresponding to the smallest D of H (Wavefun object).
    lambda0 : array_like
        approximations to the smallest D of H.

    """

    stime = time.time()

    X = None
    lambda0 = None

    # get size info
    ncol = ncols(X0)
    if ncol <= 0:
        raise Exception(
            f"{kss.kseigs_name} requires at least one initial wave function!"
        )
        return

    X, _ = qr_w(X0, 0)
    del X0

    HX = H * X

    P = None
    HP = None

    nconv = 0

    iter0 = 1
    resnrm = np.ones((ncol, 1))  # initialize residual norm
    bsize = min(block_size, ncol)
    nb = int(ncol / bsize)

    """
        --- M A I N    L O O P ---
    """
    while iter0 <= maxit and nconv < ncol:
        if kss.DETAIL_LEVEL >= 3:
            print(f"{iter0}th {kss.kseigs_name}")

        R = HX - dot_w(X, dot_w(X.T, HX))

        # apply the preconditioner prec
        W = copy_w(R)
        for j in range(ncol):
            W[:, j] = prec * R[:, j]

        # orth against X, W = (I-X*X')W
        W = W - dot_w(X, dot_w(X.T, W))
        HW = H * W

        # construct subspaces in blocks
        for jb in range(nb):
            jbeg = jb * bsize
            jend = (jb + 1) * bsize

            # orth sub columns of W
            C = dot_w(W[:, jbeg:jend].T, W[:, jbeg:jend])
            C = (C + C.conj().T) / 2
            Rmat = cholesky(C, lower=False)
            Q = div_w(W[:, jbeg:jend], Rmat)
            HQ = div_w(HW[:, jbeg:jend], Rmat)
            Y = horzcat_w(X[:, jbeg:jend], Q)
            HY = horzcat_w(HX[:, jbeg:jend], HQ)

            if iter0 > 1:
                Y = horzcat_w(Y, P)
                HY = horzcat_w(HY, HP)

            T = dot_w(Y.T, HY)
            T = (T + T.conj().T) / 2

            G = dot_w(Y.T, Y)
            G = (G + G.conj().T) / 2

            conG = np.linalg.cond(G)
            if conG > 1.0e12:
                print(f"cond(G) = {conG: .4f}")
                break

            # GEP
            D, S = ges(a=T, b=G)

            id0 = np.argsort(np.real(D))
            U = S[:, id0[0:bsize]]
            X[:, jbeg:jend] = dot_w(Y, U)
            HX[:, jbeg:jend] = dot_w(HY, U)

            if iter0 > 1:
                P[:, jbeg:jend] = dot_w(
                    W[:, jbeg:jend], U[bsize : 2 * bsize, :]
                ) + dot_w(P[:, jbeg:jend], U[2 * bsize : 3 * bsize, :])
                HP[:, jbeg:jend] = dot_w(
                    HW[:, jbeg:jend], U[bsize : 2 * bsize, :]
                ) + dot_w(HP[:, jbeg:jend], U[2 * bsize : 3 * bsize, :])

        if iter0 == 1:
            # initialize previous search direction

            P = copy_w(W)
            HP = copy_w(HW)

            for jb in range(nb):
                C = dot_w(P[:, jbeg:jend].T, P[:, jbeg:jend])
                C = (C + C.conj().T) / 2
                Rmat = cholesky(C, lower=False)
                P[:, jbeg:jend] = div_w(P[:, jbeg:jend], Rmat)
                HP[:, jbeg:jend] = div_w(HP[:, jbeg:jend], Rmat)

        # perform Cholesky QR on X (may choose to do it every few iterations)
        C = dot_w(X.T, X)
        C = (C + C.conj().T) / 2
        Rmat = cholesky(C, lower=False)

        X = div_w(X, Rmat)
        HX = div_w(HX, Rmat)

        iter0 += 1

    # global Rayleigh-Ritz
    S = dot_w(X.T, HX)
    S = (S + S.conj().T) / 2
    D, Q = np.linalg.eigh(S)
    id0 = np.argsort(np.real(D))
    lambda0 = np.sort(np.real(D))
    X = dot_w(X, Q[:, id0])
    HX = dot_w(HX, Q[:, id0])

    # check eigenvalue and residuals
    R = HX - dot_w(X, np.diag(D[id0]))
    for j in range(ncol):
        resnrm[j] = norm_w(R[:, j : j + 1])
        if kss.DETAIL_LEVEL >= 3:
            print(
                f"eigval[{j}] = {(lambda0[j]):> 11.4f}, resnrm = {(resnrm[j][0]):> 11.4f}"
            )

    etime = time.time()
    kss.kseigs_time[-1] += etime - stime

    print(f"!!! Time for {kss.kseigs_name} is {(etime-stime):.4f} s")

    return X, lambda0





def ppcg_gpu(H, X0, prec, maxit, block_size):
    """
    Compute the smallest eigenvalue and eigenvector of the Kohn-Sham
    Hamiltonian using the projected preconditioned conjugate
    gradient (PPCG) algorithm.

    Parameters
    ----------
    H : Ham
        a Hamiltonian object.
    X0 : Wavefun
        the initial guess of the wave function in Fourier space (Wavefun object).
    prec : Wavefun
        preconditioner.
    maxit : int
        maximum eigmethod iterations allowed.

    Returns
    -------
    X : Wavefun
        S corresponding to the smallest D of H (Wavefun object).
    lambda0 : array_like
        approximations to the smallest D of H.

    """

    stime = time.time()
    import cupy as cp

    X = None
    lambda0 = None

    # get size info
    ncol = ncols(X0)
    if ncol <= 0:
        raise Exception(
            f"{kss.kseigs_name} requires at least one initial wave function!"
        )
        return
    
    # NumPy --> CuPy
    # ----------------------------------
    X0.psi = n2c(X0.psi)
    X0.idxnz = n2c(X0.idxnz)
    H.gkin = n2c(H.gkin)
    H.vtot = n2c(H.vtot)
    H.vnlsign = n2c(H.vnlsign)
    H.vnlmat = n2c(H.vnlmat)
    H.vexx = n2c(H.vexx)
    prec.psi = n2c(prec.psi)
    prec.idxnz = n2c(prec.idxnz)
    # ----------------------------------
    
    X, _ = qr_w(X0, 0)
    del X0

    HX = H * X

    P = None
    HP = None

    nconv = 0

    iter0 = 1
    resnrm = cp.ones((ncol, 1))  # initialize residual norm
    bsize = min(block_size, ncol)
    nb = int(ncol / bsize)

    """
        --- M A I N    L O O P ---
    """
    while iter0 <= maxit and nconv < ncol:
        if kss.DETAIL_LEVEL >= 3:
            print(f"{iter0}th {kss.kseigs_name}")

        R = HX - dot_w(X, dot_w(X.T, HX))

        # apply the preconditioner prec
        W = copy_w(R)
        for j in range(ncol):
            W[:, j] = prec * R[:, j]

        # orth against X, W = (I-X*X')W
        W = W - dot_w(X, dot_w(X.T, W))
        HW = H * W

        # construct subspaces in blocks
        for jb in range(nb):
            jbeg = jb * bsize
            jend = (jb + 1) * bsize

            # orth sub columns of W
            C = dot_w(W[:, jbeg:jend].T, W[:, jbeg:jend])
            C = (C + C.conj().T) / 2
            Rmat = cholesky(C, lower=False)
            Q = div_w(W[:, jbeg:jend], Rmat)
            HQ = div_w(HW[:, jbeg:jend], Rmat)
            Y = horzcat_w(X[:, jbeg:jend], Q)
            HY = horzcat_w(HX[:, jbeg:jend], HQ)

            if iter0 > 1:
                Y = horzcat_w(Y, P)
                HY = horzcat_w(HY, HP)

            T = dot_w(Y.T, HY)
            T = (T + T.conj().T) / 2

            G = dot_w(Y.T, Y)
            G = (G + G.conj().T) / 2

            # GEP
            D, S = ges(a=T, b=G)

            id0 = cp.argsort(cp.real(D))
            U = S[:, id0[0:bsize]]
            X[:, jbeg:jend] = dot_w(Y, U)
            HX[:, jbeg:jend] = dot_w(HY, U)

            if iter0 > 1:
                P[:, jbeg:jend] = dot_w(
                    W[:, jbeg:jend], U[bsize : 2 * bsize, :]
                ) + dot_w(P[:, jbeg:jend], U[2 * bsize : 3 * bsize, :])
                HP[:, jbeg:jend] = dot_w(
                    HW[:, jbeg:jend], U[bsize : 2 * bsize, :]
                ) + dot_w(HP[:, jbeg:jend], U[2 * bsize : 3 * bsize, :])

        if iter0 == 1:
            # initialize previous search direction

            P = copy_w(W)
            HP = copy_w(HW)

            for jb in range(nb):
                C = dot_w(P[:, jbeg:jend].T, P[:, jbeg:jend])
                C = (C + C.conj().T) / 2
                Rmat = cholesky(C, lower=False)
                P[:, jbeg:jend] = div_w(P[:, jbeg:jend], Rmat)
                HP[:, jbeg:jend] = div_w(HP[:, jbeg:jend], Rmat)

        # perform Cholesky QR on X (may choose to do it every few iterations)
        C = dot_w(X.T, X)
        C = (C + C.conj().T) / 2
        Rmat = cholesky(C, lower=False)

        X = div_w(X, Rmat)
        HX = div_w(HX, Rmat)

        iter0 += 1

    # global Rayleigh-Ritz
    S = dot_w(X.T, HX)
    S = (S + S.conj().T) / 2
    D, Q = cp.linalg.eigh(S)
    id0 = cp.argsort(cp.real(D))
    lambda0 = cp.sort(cp.real(D))
    X = dot_w(X, Q[:, id0])
    HX = dot_w(HX, Q[:, id0])

    # check eigenvalue and residuals
    R = HX - dot_w(X, cp.diag(D[id0]))
    for j in range(ncol):
        resnrm[j] = norm_w(R[:, j : j + 1])
        if kss.DETAIL_LEVEL >= 3:
            print(
                f"eigval[{j}] = {(lambda0[j]):> 11.4f}, resnrm = {(resnrm[j][0]):> 11.4f}"
            )
    
    # CuPy --> NumPy
    # -----------------------------
    # X.psi = c2n(X.psi)
    # X.idxnz = c2n(X.idxnz)
    # lambda0 = c2n(lambda0)
    # LVEC = c2n(LVEC)
    # RVEC = c2n(RVEC)
    # H.gkin = c2n(H.gkin)
    # H.vtot = c2n(H.vtot)
    # H.vnlsign = c2n(H.vnlsign)
    # H.vnlmat = c2n(H.vnlmat)
    # H.vexx = c2n(H.vexx)
    # -----------------------------
    
    etime = time.time()
    kss.kseigs_time[-1] += etime - stime

    print(f"!!! Time for {kss.kseigs_name} is {(etime-stime):.4f} s")

    return X, lambda0