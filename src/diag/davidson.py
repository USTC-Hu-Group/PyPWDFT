# -*- coding: utf-8 -*-
"""
Created on Wed Sep 27 14:44:31 2023

@author: Jun Gao
"""

import time
import numpy as np
from src.base.wavefun import (
    ncols,
    qr_w,
    bsxfun,
    dot_w,
    copy_w,
)
from src.scf.iteraux import genX0
from src.util.pypwdft_math import ges
from settings import kss


"""
    旧版的 DAVIDSON 对角化方法
"""
# ------------------------------------------------------------------
def davidson2_cpu(mol, H, X0, prec, tol, nsteps, maxcyc):
    """
    Compute the smallest eigenvalue and eigenvector of the Kohn-Sham
    Hamiltonian using Davidson iterative algorithm.

    Incremental deflation against converged eigenvectors.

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
    nsteps : int
        number of Davidson steps before restart.
    maxcyc : int
        maximum number of restart cycles.

    Returns
    -------
    X : Wavefun
        S corresponding to the smallest D of H (Wavefun object).
    lambda0 : array_like
        approximations to the smallest D of H.
    LVEC : array_like
        eigenvalue history (matrix of size m by ncols, where m is the
        total number of iterations and ncols is the number of D computed).
    RVEC : array_like
        residual norm history (matrix of size m by ncols).

    """

    stime = time.time()

    X = None
    LVEC = None
    RVEC = None
    locktol = min(1e-5, tol)

    ncol = ncols(X0)  # number of wavefunctions;
    if ncol <= 0:
        print(
            f"{kss.kseigs_name} requires at least one initial wave function!"
        )
        return

    # orthonormalize the initial wave functions.
    HX = H * X0
    T = dot_w(X0.T, HX)
    T = (T + T.conj().T) / 2
    G = dot_w(X0.T, X0)
    G = (G + G.conj().T) / 2
    if np.linalg.norm(G - np.eye(G.shape[0]), ord="fro") / G.shape[0] < 1e-15:
        L, S = np.linalg.eigh(T)
    else:
        # GEP
        L, S = ges(a=T, b=G)

    X = dot_w(X0, S)
    HX = dot_w(HX, S)
    del X0
    nconv = 0

    # create some objects to hold Davidson subspace
    V = genX0(mol, ncol * (nsteps + 1))
    HV = copy_w(V)
    V[:, :ncol] = X
    HV[:, :ncol] = HX
    nv = ncol
    W = copy_w(X)

    iiter = 1
    resnrm = np.ones(ncol)  ## initialize residual norm

    """
        --- M A I N    L O O P ---
    """
    while iiter <= maxcyc and nconv < ncol:
        if kss.DETAIL_LEVEL >= 3:
            print(f"{kss.kseigs_name} restart cycle: {iiter}th")

        for itd in range(nsteps):
            if kss.DETAIL_LEVEL >= 3:
                print(f"{kss.kseigs_name} step: {itd}")

            # Rayleigh quotient (approximate eigenvalue, obj func)
            D = np.diag(L[:ncol])
            R = HX - dot_w(X, D[:ncol, :ncol])

            # Check for convergence
            for j in range(ncol):
                resnrm[j] = np.linalg.norm(R.psi[:, j]) / np.abs(L[j])
                if kss.DETAIL_LEVEL >= 3:
                    print(
                        f"eigval[{j}] = {(L[j]):> 11.4f}, resnrm = {(resnrm[j][0]):> 11.4f}"
                    )

            iconv = np.argwhere(np.abs(resnrm) <= tol).flatten()

            # lock Ritz vectors that satisfy a more stringent convergence tolerance
            ilock = np.argwhere(np.abs(resnrm) <= locktol).flatten()
            iact = np.argwhere(np.abs(resnrm) > locktol).flatten()

            # nconv is generally larger than nlock
            nconv = iconv.size
            nlock = ilock.size
            nact = iact.size

            if kss.DETAIL_LEVEL >= 3:
                print(f"nlock = {nlock}, nconv = {nconv}")

            # test for convergence
            if nconv >= ncol and itd > 1:
                break

            if kss.KSEIGS_VEC_HISTORY:
                LVEC.append(L.conj().T)
                RVEC.append(np.abs(resnrm).conj().T)

            # apply the preconditioner prec
            if prec is None:
                W[:, iact] = bsxfun(prec, R[:, iact])
            else:
                W[:, iact] = R[:, iact]

            b1 = np.arange(nv)
            b2 = np.arange(nv, nv + nact)
            W[:, iact] = W[:, iact] - np.dot(
                V[:, b1].psi, (dot_w((V[:, b1]).T, W[:, iact]))
            )
            V[:, b2], R = qr_w(W[:, iact], 0)  # can be replaced by Cholesky QR

            if b2.shape[0] == 0:
                pass
            else:
                HV[:, b2] = H * V[:, b2]

            # TODO(Jun Gao): 这几个可能严重影响速度，需要想办法改
            T = np.pad(T, (0, nact), "constant")
            T[nv : nv + nact, nv : nv + nact] = dot_w((V[:, b2]).T, HV[:, b2])
            T[:nv, nv : nv + nact] = dot_w((V[:, b1]).T, HV[:, b2])
            T[nv : nv + nact, :nv] = T[:nv, nv : nv + nact].conj().T
            nv = nv + nact
            T[:nv, :nv] = (T[:nv, :nv] + T[:nv, :nv].conj().T) / 2
            L, S = np.linalg.eigh(T[:nv, :nv])
            X = dot_w(V[:, :nv], S[:, :ncol])
            HX = dot_w(HV[:, :nv], S[:, :ncol])

        V[:, :ncol] = X
        HV[:, :ncol] = HX
        nv = ncol
        T[:nv, :nv] = dot_w(X.T, HX)
        T[:nv, :nv] = (T[:nv, :nv] + T[:nv, :nv].conj().T) / 2
        iiter = iiter + 1

    T = dot_w(X.T, HX)
    T = (T + T.conj().T) / 2
    L, S = np.linalg.eigh(T)
    id0 = np.argsort(np.real(L))
    L = np.sort(np.real(L))
    X = dot_w(X, S[:, id0])

    etime = time.time()
    kss.kseigs_time[-1] += etime - stime
    print(f"!!! Time for {kss.kseigs_name} is {(etime-stime):.4f} s")

    return X, L, LVEC, RVEC


def davidson2_gpu(mol, H, X0, prec, tol, nsteps, maxcyc):
    """
    Compute the smallest eigenvalue and eigenvector of the Kohn-Sham
    Hamiltonian using Davidson iterative algorithm.

    Incremental deflation against converged eigenvectors.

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
    nsteps : int
        number of Davidson steps before restart.
    maxcyc : int
        maximum number of restart cycles.

    Returns
    -------
    X : Wavefun
        S corresponding to the smallest D of H (Wavefun object).
    lambda0 : array_like
        approximations to the smallest D of H.
    LVEC : array_like
        eigenvalue history (matrix of size m by ncols, where m is the
        total number of iterations and ncols is the number of D computed).
    RVEC : array_like
        residual norm history (matrix of size m by ncols).

    """

    import cupy as cp

    stime = time.time()

    X = None
    LVEC = None
    RVEC = None
    locktol = min(1e-5, tol)

    ncol = ncols(X0)  # number of wavefunctions;
    if ncol <= 0:
        print(
            f"{kss.kseigs_name} requires at least one initial wave function!"
        )
        return

    # orthonormalize the initial wave functions.
    HX = H * X0
    T = dot_w(X0.T, HX)
    T = (T + T.conj().T) / 2
    G = dot_w(X0.T, X0)
    G = (G + G.conj().T) / 2
    if cp.linalg.norm(G - cp.eye(G.shape[0]), ord="fro") / G.shape[0] < 1e-15:
        L, S = cp.linalg.eigh(T)
    else:
        # GEP
        L, S = ges(a=T, b=G)

    X = dot_w(X0, S)
    HX = dot_w(HX, S)
    del X0
    nconv = 0

    # create some objects to hold Davidson subspace
    V = genX0(mol, ncol * (nsteps + 1))
    HV = copy_w(V)
    V[:, :ncol] = X
    HV[:, :ncol] = HX
    nv = ncol
    W = copy_w(X)

    iiter = 1
    resnrm = cp.ones(ncol)  ## initialize residual norm

    """
        --- M A I N    L O O P ---
    """
    while iiter <= maxcyc and nconv < ncol:
        if kss.DETAIL_LEVEL >= 3:
            print(f"{kss.kseigs_name} restart cycle: {iiter}th")

        for itd in range(nsteps):
            if kss.DETAIL_LEVEL >= 3:
                print(f"{kss.kseigs_name} step: {itd}")

            # Rayleigh quotient (approximate eigenvalue, obj func)
            D = cp.diag(L[:ncol])
            R = HX - dot_w(X, D[:ncol, :ncol])

            # Check for convergence
            for j in range(ncol):
                resnrm[j] = cp.linalg.norm(R.psi[:, j]) / cp.abs(L[j])
                if kss.DETAIL_LEVEL >= 3:
                    print(
                        f"eigval[{j}] = {(L[j]):> 11.4f}, resnrm = {(resnrm[j][0]):> 11.4f}"
                    )

            iconv = cp.argwhere(cp.abs(resnrm) <= tol).flatten()

            # lock Ritz vectors that satisfy a more stringent convergence tolerance
            ilock = cp.argwhere(cp.abs(resnrm) <= locktol).flatten()
            iact = cp.argwhere(cp.abs(resnrm) > locktol).flatten()

            # nconv is generally larger than nlock
            nconv = iconv.size
            nlock = ilock.size
            nact = iact.size

            if kss.DETAIL_LEVEL >= 3:
                print(f"nlock = {nlock}, nconv = {nconv}")

            # test for convergence
            if nconv >= ncol and itd > 1:
                break

            if kss.KSEIGS_VEC_HISTORY:
                LVEC.append(L.conj().T)
                RVEC.append(cp.abs(resnrm).conj().T)

            # apply the preconditioner prec
            if prec is None:
                W[:, iact] = bsxfun(prec, R[:, iact])
            else:
                W[:, iact] = R[:, iact]

            b1 = cp.arange(nv)
            b2 = cp.arange(nv, nv + nact)
            W[:, iact] = W[:, iact] - cp.dot(
                V[:, b1].psi, (dot_w((V[:, b1]).T, W[:, iact]))
            )
            V[:, b2], R = qr_w(W[:, iact], 0)  # can be replaced by Cholesky QR

            if b2.shape[0] == 0:
                pass
            else:
                HV[:, b2] = H * V[:, b2]

            # TODO(Jun Gao): 这几个可能严重影响速度，需要想办法改
            T = cp.pad(T, (0, nact), "constant")
            T[nv : nv + nact, nv : nv + nact] = dot_w((V[:, b2]).T, HV[:, b2])
            T[:nv, nv : nv + nact] = dot_w((V[:, b1]).T, HV[:, b2])
            T[nv : nv + nact, :nv] = T[:nv, nv : nv + nact].conj().T
            nv = nv + nact
            T[:nv, :nv] = (T[:nv, :nv] + T[:nv, :nv].conj().T) / 2
            L, S = cp.linalg.eigh(T[:nv, :nv])
            X = dot_w(V[:, :nv], S[:, :ncol])
            HX = dot_w(HV[:, :nv], S[:, :ncol])

        V[:, :ncol] = X
        HV[:, :ncol] = HX
        nv = ncol
        T[:nv, :nv] = dot_w(X.T, HX)
        T[:nv, :nv] = (T[:nv, :nv] + T[:nv, :nv].conj().T) / 2
        iiter = iiter + 1

    T = dot_w(X.T, HX)
    T = (T + T.conj().T) / 2
    L, S = cp.linalg.eigh(T)
    id0 = cp.argsort(cp.real(L))
    L = cp.sort(cp.real(L))
    X = dot_w(X, S[:, id0])

    etime = time.time()
    kss.kseigs_time[-1] += etime - stime
    print(f"!!! Time for {kss.kseigs_name} is {(etime-stime):.4f} s")

    return X, L, LVEC, RVEC
