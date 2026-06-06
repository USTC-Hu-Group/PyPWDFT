# -*- coding: utf-8 -*-
"""
Created on Sat Jun 22 13:33:58 2024

@author: Jun Gao
"""
import time
import numpy as np
from src.base.wavefun import (
    ncols,
    qr_w,
    norm_w,
    bsxfun,
    dot_w,
    horzcat_w,
)
from src.util.pypwdft_math import ges
from settings import kss


def sd_cpu(H, X0, prec, tol, maxit):
    """
    Compute the smallest eigenvalue and eigenvector of the Kohn-Sham
    Hamiltonian using Steepest Descent (SD).

    Parameters
    ----------
    H : Ham
        a Hamiltonian object.
    X0 : Wavefun
        the initial guess of the wave function in Fourier space (Wavefun object).
    prec : Wavefun
        preconditioner.
    tol : float
        convergence tolerance for eigmethod.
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
    ncol = ncols(X0)  # number of wavefunctions;
    if ncol <= 0:
        print(
            f"{kss.kseigs_name} requires at least one initial wave function!"
        )
        return

    # orthonormalize the initial wave functions
    X, _ = qr_w(X0, 0)
    del X0

    HX = H * X

    nconv = 0

    iter0 = 1
    resnrm = np.ones((ncol, 1))  # initialize residual norm

    """
        --- M A I N    L O O P ---
    """

    etol = np.zeros((ncol, 1))
    eold = np.zeros((ncol, 1))
    etol[:ncol] = max((tol * 5.0), 1e-5)
    # etol[X.occ == 1] = tol

    if kss.ISTQDM:
        from tqdm import tqdm

        pbar = tqdm(
            total=maxit,
            desc=f"{kss.kseigs_name} SCF iter: {kss.scf_inner_iter}th",
        )

    while iter0 <= maxit and nconv < ncol:
        # Rayleigh quotient (approximate eigenvalue, obj func)
        if iter0 == 1:
            S = dot_w(X.T, HX)

        lambda0, _ = np.linalg.eigh(S, UPLO="U")
        lambda0 = np.sort(np.real(lambda0))

        R = HX - dot_w(X, S)

        # Check for convergence
        for j in range(ncol):
            resnrm[j] = norm_w(R[:, j : j + 1])

        iconv = np.nonzero(
            np.abs(lambda0[:ncol].reshape(-1, 1) - eold[:ncol].reshape(-1, 1))
            <= etol
        )[0]
        iact = np.nonzero(
            np.abs(lambda0[:ncol].reshape(-1, 1) - eold[:ncol].reshape(-1, 1))
            > etol
        )[0]

        nconv = len(iconv)
        nact = len(iact)
        if kss.DETAIL_LEVEL >= 3:
            print(f"nact = {nact}, nconv = {nconv}")

        # test for convergence
        if nconv >= ncol:
            break

        eold = lambda0

        # apply the preconditioner prec
        W = bsxfun(prec, R[:, iact])
        W = W - dot_w(X, dot_w(X.T, W))
        for j in range(nact):
            W[:, j] = W[:, j] / norm_w(W[:, j])

        HW = H * W
        Q = horzcat_w(X, W)
        HQ = horzcat_w(HX, HW)

        T1 = np.diag(np.real(lambda0[:ncol]))
        T2 = dot_w(W.T, HX)
        T3 = dot_w(W.T, HW)
        T = np.vstack((np.hstack((T1, T2.conj().T)), np.hstack((T2, T3))))
        T = (T + T.conj().T) / 2
        G1 = np.eye(ncol)
        G2 = dot_w(W.T, X)
        G3 = dot_w(W.T, W)
        G = np.vstack((np.hstack((G1, G2.conj().T)), np.hstack((G2, G3))))
        G = (G + G.conj().T) / 2

        conG = np.linalg.cond(G)

        if conG > 1.0e12:
            print(f"cond(G) = {conG:.4f}")
            break

        # GEP
        D, S = ges(a=T, b=G)

        id0 = np.argsort(np.real(D))
        U = S[:, id0[:ncol]]
        X = dot_w(Q, U)
        HX = dot_w(HQ, U)
        S = np.dot(U.conj().T, np.dot(T, U))

        iter0 += 1
        if kss.ISTQDM:
            pbar.update(1)

    S = dot_w(X.T, HX)
    S = (S + S.conj().T) / 2
    D, Q = np.linalg.eigh(S)
    id0 = np.argsort(np.real(D))
    lambda0 = np.sort(np.real(D))
    X = dot_w(X, Q[:, id0])

    etime = time.time()
    kss.kseigs_time[-1] += etime - stime

    if kss.ISTQDM:
        pbar.close()
        print("")

    print(f"!!! Time for {kss.kseigs_name} is {(etime-stime):.4f} s")

    return X, lambda0


def sd_gpu(H, X0, prec, tol, maxit):
    """
    Compute the smallest eigenvalue and eigenvector of the Kohn-Sham
    Hamiltonian using Steepest Descent (SD).

    Parameters
    ----------
    H : Ham
        a Hamiltonian object.
    X0 : Wavefun
        the initial guess of the wave function in Fourier space (Wavefun object).
    prec : Wavefun
        preconditioner.
    tol : float
        convergence tolerance for eigmethod.
    maxit : int
        maximum eigmethod iterations allowed.

    Returns
    -------
    X : Wavefun
        S corresponding to the smallest D of H (Wavefun object).
    lambda0 : array_like
        approximations to the smallest D of H.

    """

    import cupy as cp

    stime = time.time()

    X = None
    lambda0 = None

    # get size info
    ncol = ncols(X0)  # number of wavefunctions;
    if ncol <= 0:
        print(
            f"{kss.kseigs_name} requires at least one initial wave function!"
        )
        return

    # orthonormalize the initial wave functions
    X, _ = qr_w(X0, 0)
    del X0

    HX = H * X

    nconv = 0

    iter0 = 1
    resnrm = cp.ones((ncol, 1))  # initialize residual norm

    """
        --- M A I N    L O O P ---
    """

    etol = cp.zeros((ncol, 1))
    eold = cp.zeros((ncol, 1))
    etol[:ncol] = max((tol * 5.0), 1e-5)
    # TODO(Jun Gao): 这里和 CPU 版本代码不一致 需要检查 这里 X.occ 为 None

    if kss.ISTQDM:
        from tqdm import tqdm

        pbar = tqdm(
            total=maxit,
            desc=f"{kss.kseigs_name} SCF iter: {kss.scf_inner_iter}th",
        )

    while iter0 <= maxit and nconv < ncol:
        # Rayleigh quotient (approximate eigenvalue, obj func)
        if iter0 == 1:
            S = dot_w(X.T, HX)

        lambda0, _ = cp.linalg.eigh(S, UPLO="U")
        lambda0 = cp.sort(cp.real(lambda0))

        R = HX - dot_w(X, S)

        # Check for convergence
        for j in range(ncol):
            resnrm[j] = norm_w(R[:, j : j + 1])

        iconv = cp.nonzero(
            cp.abs(lambda0[:ncol].reshape(-1, 1) - eold[:ncol].reshape(-1, 1))
            <= etol
        )[0]
        iact = cp.nonzero(
            cp.abs(lambda0[:ncol].reshape(-1, 1) - eold[:ncol].reshape(-1, 1))
            > etol
        )[0]

        nconv = len(iconv)
        nact = len(iact)
        if kss.DETAIL_LEVEL >= 3:
            print(f"nact = {nact}, nconv = {nconv}")

        # test for convergence
        if nconv >= ncol:
            break

        eold = lambda0

        # apply the preconditioner prec
        W = bsxfun(prec, R[:, iact])
        W = W - dot_w(X, dot_w(X.T, W))
        for j in range(nact):
            W[:, j] = W[:, j] / norm_w(W[:, j])

        HW = H * W
        Q = horzcat_w(X, W)
        HQ = horzcat_w(HX, HW)

        T1 = cp.diag(cp.real(lambda0[:ncol]))
        T2 = dot_w(W.T, HX)
        T3 = dot_w(W.T, HW)
        T = cp.vstack((cp.hstack((T1, T2.conj().T)), cp.hstack((T2, T3))))
        T = (T + T.conj().T) / 2
        G1 = cp.eye(ncol)
        G2 = dot_w(W.T, X)
        G3 = dot_w(W.T, W)
        G = cp.vstack((cp.hstack((G1, G2.conj().T)), cp.hstack((G2, G3))))
        G = (G + G.conj().T) / 2

        # GEP
        D, S = ges(a=T, b=G)

        id0 = cp.argsort(cp.real(D))
        U = S[:, id0[:ncol]]
        X = dot_w(Q, U)
        HX = dot_w(HQ, U)
        S = cp.dot(U.conj().T, cp.dot(T, U))

        iter0 += 1
        if kss.ISTQDM:
            pbar.update(1)

    S = dot_w(X.T, HX)
    S = (S + S.conj().T) / 2
    D, Q = cp.linalg.eigh(S)
    id0 = cp.argsort(cp.real(D))
    lambda0 = cp.sort(cp.real(D))
    X = dot_w(X, Q[:, id0])

    etime = time.time()
    kss.kseigs_time[-1] += etime - stime

    if kss.ISTQDM:
        pbar.close()
        print("")

    print(f"!!! Time for {kss.kseigs_name} is {(etime-stime):.4f} s")

    return X, lambda0
