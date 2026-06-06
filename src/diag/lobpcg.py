# -*- coding: utf-8 -*-
"""
Created on Sun Sep 24 22:33:01 2023

@author: Jun Gao
"""

import time
import numpy as np
from src.base.wavefun import (
    ncols,
    qr_w,
    norm_w,
    abs_w,
    bsxfun,
    dot_w,
    div_w,
    horzcat_w,
    copy_w,
)
from src.scf.iteraux import genX0
from src.util.tools import n2c, cupy_free_all_blocks
from src.util.pypwdft_math import ges, cholesky
from settings import kss


def lobpcg_cpu(H, X0, prec, tol, maxit):
    """
    Compute the smallest eigenvalue and eigenvector of the Kohn-Sham
    Hamiltonian using Knyazav's locally optimal preconditioned conjugate
    gradient (LOBPCG) algorithm.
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
    maxit : int
        maximum eigmethod iterations allowed.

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
    lambda0 = None
    LVEC = None
    RVEC = None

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

    """
        --- M A I N    L O O P ---
    """
    if kss.ISTQDM:
        from tqdm import tqdm

        pbar = tqdm(
            total=maxit,
            desc=f"{kss.kseigs_name} SCF iter: {kss.scf_inner_iter}th",
        )

    while iter0 <= maxit and nconv < ncol:
        if kss.DETAIL_LEVEL >= 3:
            print(f"{iter0}th {kss.kseigs_name}")

        # Rayleigh quotient (approximate eigenvalue, obj func)
        S = dot_w(X.T, HX)

        lambda0, _ = np.linalg.eigh(S, UPLO="U")
        lambda0 = np.sort(np.real(lambda0))
        R = HX - dot_w(X, S)

        # Check for convergence
        for j in range(ncol):
            resnrm[j] = norm_w(R[:, j : j + 1])
            if kss.DETAIL_LEVEL >= 3:
                print(
                    f"eigval[{j}] = {(lambda0[j]):> 11.4f}, resnrm = {(resnrm[j][0]):> 11.4f}"
                )

        iconv = np.nonzero(abs_w(resnrm) <= tol)[0]

        # lock Ritz vectors that satisfy a more stringent convergence tolerance
        tfudge = 1e10
        ilock = np.nonzero(abs_w(resnrm) <= tol / tfudge)[0]
        iact = np.nonzero(abs_w(resnrm) > tol / tfudge)[0]

        # nconv is generally larger than nlock
        nconv = len(iconv)
        nlock = len(ilock)
        nact = len(iact)

        # test for convergence
        if nconv >= ncol:
            break

        if kss.KSEIGS_VEC_HISTORY:
            if iter0 == 1:
                LVEC = lambda0.T
                RVEC = abs_w(resnrm).conj().T
            else:
                LVEC = np.vstack((LVEC, lambda0.T))
                RVEC = np.vstack((RVEC, abs_w(resnrm).conj().T))

        # apply the preconditioner prec
        W = copy_w(R)
        for j in range(ncol):
            W[:, j] = prec * R[:, j]

        del R

        if nlock > 0:
            # TODO(Jun Gao): 在目前的测试体系中都没有运行到该代码块，是否存在问题未检查
            # TODO(Jun Gao): 只有残差小于 tol / tfudge 才会更改子空间大小 这是否过于严格
            # TODO(Jun Gao): 看起来为了少算部分能带 多了很多额外的操作 是否真的能加速需要测试
            # apply delated preconditioner
            Ylock = X[:, ilock]
            for j in range(nlock):
                Ylock[:, j] = prec * Ylock[:, j]
            Xlock = X[:, ilock]
            Slock = dot_w(Xlock.T, Ylock)
            for j in range(nact):
                W[:, iact[j]] += -dot_w(
                    Ylock,
                    (np.linalg.solve(Slock, (dot_w(Xlock, W[:, iact[j]])).T)),
                )

            # project the deflated Hamiltonian (I-Xlock*Xlock')*H*(I-Xlock*Xlock')
            X[:, iact] += -dot_w(Xlock, dot_w(Xlock.T, X[:, iact]))
            W[:, iact] += -dot_w(Xlock, dot_w(Xlock.T, W[:, iact]))
            HX[:, iact] = H * X[:, iact]
            HW = H * W[:, iact]
            HX[:, iact] += -dot_w(Xlock, dot_w(Xlock.T, HX[:, iact]))
            HW += -dot_w(Xlock, dot_w(Xlock.T, HW))
            C = dot_w((W[:, iact]).T, W[:, iact])
            C = (C + C.conj().T) / 2
            R = cholesky(C, lower=False)
            W[:, iact] = div_w(W[:, iact], R)
            HW = div_w(HW, R)
            Q = horzcat_w(X[:, iact], W[:, iact])
            HQ = horzcat_w(HX[:, iact], HW)
        else:
            HW = H * W
            C = dot_w(W.T, W)
            C = (C + C.conj().T) / 2
            R = cholesky(C, lower=False)
            W = div_w(W, R)
            HW = div_w(HW, R)

            if iter0 == 1:
                Q = horzcat_w(X, W)
                del X
                HQ = horzcat_w(HX, HW)
                del HX
            else:
                Q = horzcat_w(X, W, P)
                del X
                del W
                del P
                HQ = horzcat_w(HX, HW, HP)
                del HX
                del HW
                del HP

        T = dot_w(Q.T, HQ)
        T = (T + T.conj().T) / 2

        G = dot_w(Q.T, Q)
        G = (G + G.conj().T) / 2

        conG = np.linalg.cond(G)

        if conG > 1.0e12:
            print(f"cond(G) = {conG: .4f}")
            break

        # GEP
        D, S = ges(a=T, b=G)

        id0 = np.argsort(np.real(D))
        if nlock > 0:
            # TODO(Jun Gao): 在目前的测试体系中都没有运行到该代码块，是否存在问题未检查
            U = S[:, id0[0:nact]]
            Xact = dot_w(Q, U)
            X = horzcat_w(Xlock, Xact)
            T = dot_w(X.T, H * X)
            T = (T + T.conj().T) / 2
            D, S = np.linalg.eigh(T, UPLO="U")
            id0 = np.argsort(np.real(D))
            X = dot_w(X, S[:, id0])
            HX = H * X
        else:
            U = S[:, id0[0:ncol]]

            if iter0 == 1:
                X = dot_w(Q, U)
                del Q
                HX = dot_w(HQ, U)
                del HQ
                P = copy_w(W)
                HP = copy_w(HW)
            else:
                set2 = np.arange(ncol, ncol * 2)
                set3 = np.arange(2 * ncol, ncol * 3)

                P = dot_w(Q[:, ncol * 1 : ncol * 2], U[set2, :]) + dot_w(
                    Q[:, ncol * 2 : ncol * 3], U[set3, :]
                )
                X = dot_w(Q, U)
                del Q

                HP = dot_w(HQ[:, ncol * 1 : ncol * 2], U[set2, :]) + dot_w(
                    HQ[:, ncol * 2 : ncol * 3], U[set3, :]
                )
                HX = dot_w(HQ, U)
                del HQ

                C = dot_w(P.T, P)
                C = (C + C.conj().T) / 2
                R = cholesky(C, lower=False)
                P = div_w(P, R)
                HP = div_w(HP, R)

            iter0 = iter0 + 1

            if kss.ISTQDM:
                pbar.update(1)

    S = dot_w(X.T, HX)
    S = np.diag(np.real(np.diag(S)))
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

    return X, lambda0, LVEC, RVEC


def lobpcg_gpu(H, X0, prec, tol, maxit):
    """
    Compute the smallest eigenvalue and eigenvector of the Kohn-Sham
    Hamiltonian using Knyazav's locally optimal preconditioned conjugate
    gradient (LOBPCG) algorithm.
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
    maxit : int
        maximum eigmethod iterations allowed.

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
    import cupy as cp

    X = None
    lambda0 = None
    LVEC = None
    RVEC = None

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

    X, R = qr_w(X0, 0)
    del X0.psi
    del R
    if kss.MANUAL_CUPY_FREE:
        cupy_free_all_blocks()

    HX = H * X
    if kss.MANUAL_CUPY_FREE:
        cupy_free_all_blocks()

    P = None
    HP = None

    nconv = 0

    iter0 = 1
    resnrm = cp.ones((ncol, 1))  # initialize residual norm

    """
        --- M A I N    L O O P ---
    """
    if kss.ISTQDM:
        from tqdm import tqdm

        pbar = tqdm(
            total=maxit,
            desc=f"{kss.kseigs_name} SCF iter: {kss.scf_inner_iter}th",
        )

    while iter0 <= maxit and nconv < ncol:
        if kss.MANUAL_CUPY_FREE:
            cupy_free_all_blocks()

        if kss.DETAIL_LEVEL >= 3:
            print(f"{iter0}th {kss.kseigs_name}")

        # Rayleigh quotient (approximate eigenvalue, obj func)
        S = dot_w(X.T, HX)

        lambda0, _ = cp.linalg.eigh(S, UPLO="U")
        lambda0 = cp.sort(cp.real(lambda0))
        R = HX - dot_w(X, S)

        if kss.MANUAL_CUPY_FREE:
            cupy_free_all_blocks()

        # Check for convergence
        for j in range(ncol):
            resnrm[j] = norm_w(R[:, j : j + 1])
            if kss.DETAIL_LEVEL >= 3:
                print(
                    f"eigval[{j}] = {(lambda0[j]):> 11.4f}, resnrm = {(resnrm[j][0]):> 11.4f}"
                )

        iconv = cp.nonzero(abs_w(resnrm) <= tol)[0]

        # lock Ritz vectors that satisfy a more stringent convergence tolerance
        tfudge = 1e10
        ilock = cp.nonzero(abs_w(resnrm) <= tol / tfudge)[0]
        iact = cp.nonzero(abs_w(resnrm) > tol / tfudge)[0]

        # nconv is generally larger than nlock
        nconv = len(iconv)
        nlock = len(ilock)
        nact = len(iact)

        # test for convergence
        if nconv >= ncol:
            break

        if kss.KSEIGS_VEC_HISTORY:
            if iter0 == 1:
                LVEC = lambda0.T
                RVEC = abs_w(resnrm).conj().T
            else:
                LVEC = cp.vstack((LVEC, lambda0.T))
                RVEC = cp.vstack((RVEC, abs_w(resnrm).conj().T))

        # apply the preconditioner prec
        W = copy_w(R)
        for j in range(ncol):
            W[:, j] = prec * R[:, j]

        del R.psi
        if kss.MANUAL_CUPY_FREE:
            cupy_free_all_blocks()

        if nlock > 0:
            # TODO(Jun Gao): 在目前的测试体系中都没有运行到该代码块，是否存在问题未检查
            # apply delated preconditioner
            Ylock = X[:, ilock]
            for j in range(nlock):
                Ylock[:, j] = prec * Ylock[:, j]
            Xlock = X[:, ilock]
            Slock = dot_w(Xlock.T, Ylock)
            for j in range(nact):
                W[:, iact[j]] += -dot_w(
                    Ylock,
                    (cp.linalg.solve(Slock, (dot_w(Xlock, W[:, iact[j]])).T)),
                )

            # project the deflated Hamiltonian (I-Xlock*Xlock')*H*(I-Xlock*Xlock')
            X[:, iact] += -dot_w(Xlock, dot_w(Xlock.T, X[:, iact]))
            W[:, iact] += -dot_w(Xlock, dot_w(Xlock.T, W[:, iact]))
            HX[:, iact] = H * X[:, iact]
            HW = H * W[:, iact]
            HX[:, iact] += -dot_w(Xlock, dot_w(Xlock.T, HX[:, iact]))
            HW += -dot_w(Xlock, dot_w(Xlock.T, HW))
            C = dot_w((W[:, iact]).T, W[:, iact])
            C = (C + C.conj().T) / 2
            R = cholesky(C, lower=False)
            W[:, iact] = div_w(W[:, iact], R)
            HW = div_w(HW, R)
            Q = horzcat_w(X[:, iact], W[:, iact])
            HQ = horzcat_w(HX[:, iact], HW)
        else:
            HW = H * W
            if kss.MANUAL_CUPY_FREE:
                cupy_free_all_blocks()
            C = dot_w(W.T, W)
            C = (C + C.conj().T) / 2
            R = cholesky(C, lower=False)
            W = div_w(W, R)
            HW = div_w(HW, R)

            if iter0 == 1:
                Q = horzcat_w(X, W)
                del X
                if kss.MANUAL_CUPY_FREE:
                    cupy_free_all_blocks()

                HQ = horzcat_w(HX, HW)
                del HX
                if kss.MANUAL_CUPY_FREE:
                    cupy_free_all_blocks()
            else:
                Q = horzcat_w(X, W, P)
                del X
                del W
                del P
                if kss.MANUAL_CUPY_FREE:
                    cupy_free_all_blocks()

                HQ = horzcat_w(HX, HW, HP)
                del HX
                del HW
                del HP
                if kss.MANUAL_CUPY_FREE:
                    cupy_free_all_blocks()

        T = dot_w(Q.T, HQ)
        if kss.MANUAL_CUPY_FREE:
            cupy_free_all_blocks()
        T = (T + T.conj().T) / 2

        G = dot_w(Q.T, Q)
        kss.max_gpu_usage = max(
            cp.get_default_memory_pool().total_bytes(), kss.max_gpu_usage
        )
        if kss.MANUAL_CUPY_FREE:
            cupy_free_all_blocks()
        G = (G + G.conj().T) / 2

        # GEP
        D, S = ges(a=T, b=G)
        if kss.MANUAL_CUPY_FREE:
            cupy_free_all_blocks()

        id0 = cp.argsort(cp.real(D))
        if nlock > 0:
            # TODO(Jun Gao): 在目前的测试体系中都没有运行到该代码块，是否存在问题未检查
            U = S[:, id0[0:nact]]
            Xact = dot_w(Q, U)
            X = horzcat_w(Xlock, Xact)
            T = dot_w(X.T, H * X)
            T = (T + T.conj().T) / 2
            D, S = cp.linalg.eigh(T, UPLO="U")
            id0 = cp.argsort(cp.real(D))
            X = dot_w(X, S[:, id0])
            HX = H * X
        else:
            U = S[:, id0[0:ncol]]

            if iter0 == 1:
                X = dot_w(Q, U)
                del Q
                if kss.MANUAL_CUPY_FREE:
                    cupy_free_all_blocks()

                HX = dot_w(HQ, U)
                del HQ
                if kss.MANUAL_CUPY_FREE:
                    cupy_free_all_blocks()

                P = copy_w(W)
                HP = copy_w(HW)
            else:
                set2 = np.arange(ncol, ncol * 2)
                set3 = np.arange(2 * ncol, ncol * 3)

                P = dot_w(Q[:, ncol * 1 : ncol * 2], U[set2, :]) + dot_w(
                    Q[:, ncol * 2 : ncol * 3], U[set3, :]
                )
                if kss.MANUAL_CUPY_FREE:
                    cupy_free_all_blocks()

                X = dot_w(Q, U)
                del Q
                if kss.MANUAL_CUPY_FREE:
                    cupy_free_all_blocks()

                HP = dot_w(HQ[:, ncol * 1 : ncol * 2], U[set2, :]) + dot_w(
                    HQ[:, ncol * 2 : ncol * 3], U[set3, :]
                )
                if kss.MANUAL_CUPY_FREE:
                    cupy_free_all_blocks()
                HX = dot_w(HQ, U)
                del HQ
                if kss.MANUAL_CUPY_FREE:
                    cupy_free_all_blocks()

                C = dot_w(P.T, P)
                C = (C + C.conj().T) / 2
                R = cholesky(C, lower=False)
                P = div_w(P, R)
                HP = div_w(HP, R)

            iter0 = iter0 + 1

            if kss.ISTQDM:
                pbar.update(1)

    S = dot_w(X.T, HX)
    S = cp.diag(cp.real(cp.diag(S)))
    D, Q = cp.linalg.eigh(S)
    id0 = cp.argsort(cp.real(D))
    lambda0 = cp.sort(cp.real(D))
    X = dot_w(X, Q[:, id0])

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

    if kss.ISTQDM:
        pbar.close()
        print("")

    print(f"!!! Time for {kss.kseigs_name} is {(etime-stime):.4f} s")

    return X, lambda0, LVEC, RVEC


"""
    旧版的 LOBPCG 对角化方法
"""
# ------------------------------------------------------------------
def lobpcg2_cpu(mol, H, X0, prec, tol, maxit):
    """
    Compute the smallest eigenvalue and eigenvector of the Kohn-Sham
    Hamiltonian using Knyazav's locally optimal preconditioned conjugate
    gradient (LOBPCG) algorithm.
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
    maxit : int
        maximum eigmethod iterations allowed.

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
    lambda0 = None
    LVEC = None
    RVEC = None
    locktol = min(1e-8, tol)

    # get size info
    ncol = ncols(X0)
    if ncol <= 0:
        raise Exception(
            f"{kss.kseigs_name} requires at least one initial wave function!"
        )
        return

    # orthonormalize the initial wave functions.
    X, _ = qr_w(X0, 0)
    del X0

    HX = H * X

    # some initialization merely to allocate space for W, HW, V, HV
    W = copy_w(X)
    HW = copy_w(X)
    V = genX0(mol, ncol * 3)
    HV = copy_w(V)
    P = None
    HP = None

    nconv = 0

    iter0 = 1
    resnrm = np.ones((ncol, 1))  # initialize residual norm

    """
        --- M A I N    L O O P ---
    """

    if kss.ISTQDM:
        from tqdm import tqdm

        pbar = tqdm(
            total=maxit,
            desc=f"{kss.kseigs_name} SCF iter: {kss.scf_inner_iter}th",
        )

    while iter0 <= maxit and nconv < ncol:
        if kss.DETAIL_LEVEL >= 3:
            print(f"{iter0}th {kss.kseigs_name}")

        # Rayleigh quotient (approximate eigenvalue, obj func)
        S = dot_w(X.T, HX)
        S = (S + S.conj().T) / 2

        D, Q = np.linalg.eigh(S, UPLO="U")
        lambda0 = D
        D = np.diag(D)

        X = dot_w(X, Q)
        HX = dot_w(HX, Q)

        if iter0 % 10 == 0:
            HX = H * X

        V[:, 0:ncol] = X
        HV[:, 0:ncol] = HX

        R = HX - dot_w(X, D)

        # Check for convergence
        nconv = 0
        for j in range(ncol):
            resnrm[j] = norm_w(R[:, j : j + 1]) / abs_w(lambda0[j])
            if kss.DETAIL_LEVEL >= 3:
                print(
                    f"eigval[{j}] = {(lambda0[j]):> 11.4f}, resnrm = {(resnrm[j][0]):> 11.4f}"
                )
            if resnrm[j][0] < tol:
                nconv = nconv + 1

        # lock Ritz vectors that satisfy a more stringent convergence tolerance
        ilock = np.nonzero(abs_w(resnrm) <= locktol)[0]
        iact = np.nonzero(abs_w(resnrm) > locktol)[0]

        nact = len(iact)
        if kss.DETAIL_LEVEL >= 3:
            print(f"nconv = {nconv}, nlock = {len(ilock)}")

        # test for convergence
        if nconv >= ncol and iter0 > 1:
            break

        if kss.KSEIGS_VEC_HISTORY:
            if iter0 == 1:
                LVEC = lambda0.T
                RVEC = abs_w(resnrm).conj().T
            else:
                LVEC = np.vstack((LVEC, lambda0.T))
                RVEC = np.vstack((RVEC, abs_w(resnrm).conj().T))

        # apply the preconditioner prec
        if prec is not None:
            W[:, iact] = bsxfun(prec, R[:, iact])
        else:
            W[:, iact] = R[:, iact]

        set2 = np.arange(ncol, ncol + nact)
        W[:, iact] = W[:, iact] - dot_w(X, dot_w(X.T, W[:, iact]))
        V[:, set2] = W[:, iact]

        HW[:, iact] = H * W[:, iact]
        HV[:, set2] = HW[:, iact]
        seta = np.arange(ncol + nact)

        if iter0 > 1:
            set3 = np.arange(ncol + nact, ncol + 2 * nact)
            V[:, set3] = P[:, iact]
            HV[:, set3] = HP[:, iact]
            seta = np.arange(ncol + 2 * nact)

        # Solving Rayleigh-Ritz
        T = dot_w((V[:, seta]).T, HV[:, seta])
        T = (T + T.conj().T) / 2
        G = dot_w((V[:, seta]).T, V[:, seta])
        G = (G + G.conj().T) / 2

        if kss.DETAIL_LEVEL >= 3:
            condG = np.linalg.cond(G)
            print(f"rcondG = {condG: .4f}")

        # GEP
        D, S = ges(a=T, b=G)

        D = np.diag(D)
        U = S[:, 0:ncol]
        X = dot_w(V[:, seta], U)
        HX = dot_w(HV[:, seta], U)

        if iter0 > 1:
            setp = np.arange(ncol, ncol + 2 * nact)
            P = dot_w(V[:, setp], U[setp, :])
            HP = dot_w(HV[:, setp], U[setp, :])
        else:
            P = copy_w(W)
            HP = copy_w(HW)

        iter0 = iter0 + 1

        if kss.ISTQDM:
            pbar.update(1)

    etime = time.time()
    kss.kseigs_time[-1] += etime - stime

    if kss.ISTQDM:
        pbar.close()
        print("")

    print(f"!!! Time for {kss.kseigs_name} is {(etime-stime):.4f} s")

    return X, lambda0, LVEC, RVEC


def lobpcg2_gpu(mol, H, X0, prec, tol, maxit):
    """
    Compute the smallest eigenvalue and eigenvector of the Kohn-Sham
    Hamiltonian using Knyazav's locally optimal preconditioned conjugate
    gradient (LOBPCG) algorithm.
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
    maxit : int
        maximum eigmethod iterations allowed.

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
    import cupy as cp

    X = None
    lambda0 = None
    LVEC = None
    RVEC = None
    locktol = min(1e-8, tol)

    # get size info
    ncol = ncols(X0)
    if ncol <= 0:
        raise Exception(
            f"{kss.kseigs_name} requires at least one initial wave function!"
        )
        return

    # numpy --> cupy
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

    # orthonormalize the initial wave functions.
    X, _ = qr_w(X0, 0)
    del X0

    HX = H * X

    # some initialization merely to allocate space for W, HW, V, HV
    W = copy_w(X)
    HW = copy_w(X)
    V = genX0(mol, ncol * 3)
    HV = copy_w(V)
    P = None
    HP = None

    nconv = 0

    iter0 = 1
    resnrm = cp.ones((ncol, 1))  # initialize residual norm

    """
        --- M A I N    L O O P ---
    """

    if kss.ISTQDM:
        from tqdm import tqdm

        pbar = tqdm(
            total=maxit,
            desc=f"{kss.kseigs_name} SCF iter: {kss.scf_inner_iter}th",
        )

    while iter0 <= maxit and nconv < ncol:
        if kss.DETAIL_LEVEL >= 3:
            print(f"{iter0}th {kss.kseigs_name}")

        # Rayleigh quotient (approximate eigenvalue, obj func)
        S = dot_w(X.T, HX)
        S = (S + S.conj().T) / 2

        D, Q = cp.linalg.eigh(S, UPLO="U")
        lambda0 = D
        D = cp.diag(D)

        X = dot_w(X, Q)
        HX = dot_w(HX, Q)

        if iter0 % 10 == 0:
            HX = H * X

        V[:, 0:ncol] = X
        HV[:, 0:ncol] = HX

        R = HX - dot_w(X, D)

        # Check for convergence
        nconv = 0
        for j in range(ncol):
            resnrm[j] = norm_w(R[:, j : j + 1]) / abs_w(lambda0[j])
            if kss.DETAIL_LEVEL >= 3:
                print(
                    f"eigval[{j}] = {(lambda0[j]):> 11.4f}, resnrm = {(resnrm[j][0]):> 11.4f}"
                )
            if resnrm[j][0] < tol:
                nconv = nconv + 1

        # lock Ritz vectors that satisfy a more stringent convergence tolerance
        ilock = cp.nonzero(abs_w(resnrm) <= locktol)[0]
        iact = cp.nonzero(abs_w(resnrm) > locktol)[0]

        nact = len(iact)
        if kss.DETAIL_LEVEL >= 3:
            print(f"nconv = {nconv}, nlock = {len(ilock)}")

        # test for convergence
        if nconv >= ncol and iter0 > 1:
            break

        if kss.KSEIGS_VEC_HISTORY:
            if iter0 == 1:
                LVEC = lambda0.T
                RVEC = abs_w(resnrm).conj().T
            else:
                LVEC = cp.vstack((LVEC, lambda0.T))
                RVEC = cp.vstack((RVEC, abs_w(resnrm).conj().T))

        # apply the preconditioner prec
        if prec is not None:
            W[:, iact] = bsxfun(prec, R[:, iact])
        else:
            W[:, iact] = R[:, iact]

        set2 = cp.arange(ncol, ncol + nact)
        W[:, iact] = W[:, iact] - dot_w(X, dot_w(X.T, W[:, iact]))
        V[:, set2] = W[:, iact]

        HW[:, iact] = H * W[:, iact]
        HV[:, set2] = HW[:, iact]
        seta = cp.arange(ncol + nact)

        if iter0 > 1:
            set3 = cp.arange(ncol + nact, ncol + 2 * nact)
            V[:, set3] = P[:, iact]
            HV[:, set3] = HP[:, iact]
            seta = cp.arange(ncol + 2 * nact)

        # Solving Rayleigh-Ritz
        T = dot_w((V[:, seta]).T, HV[:, seta])
        T = (T + T.conj().T) / 2
        G = dot_w((V[:, seta]).T, V[:, seta])
        G = (G + G.conj().T) / 2

        # GEP
        D, S = ges(a=T, b=G)

        D = cp.diag(D)
        U = S[:, 0:ncol]
        X = dot_w(V[:, seta], U)
        HX = dot_w(HV[:, seta], U)

        if iter0 > 1:
            setp = cp.arange(ncol, ncol + 2 * nact)
            P = dot_w(V[:, setp], U[setp, :])
            HP = dot_w(HV[:, setp], U[setp, :])
        else:
            P = copy_w(W)
            HP = copy_w(HW)

        iter0 = iter0 + 1

        if kss.ISTQDM:
            pbar.update(1)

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

    if kss.ISTQDM:
        pbar.close()
        print("")

    print(f"!!! Time for {kss.kseigs_name} is {(etime-stime):.4f} s")

    return X, lambda0, LVEC, RVEC
