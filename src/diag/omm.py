# -*- coding: utf-8 -*-
"""
Created on Fri Oct  6 20:30:25 2023

@author: Jun Gao
"""
import numpy as np
from src.base.wavefun import (
    ncols,
    qr_w,
    norm_w,
    abs_w,
    bsxfun,
    dot_w,
    horzcat_w,
    conj_w,
    sum_w,
    copy_w,
)
from settings import kss
from src.scf.iteraux import genX0
from src.util.tools import array_reshape
import time


def omm_cpu(mol, H, X0, prec, tol, maxit, maxlan, laninter):
    """
    Compute the invariant subspace associated with the k smallest
    eigenvalues of the Hamiltonian H using Orbital Minimization,
    where k is the number of columns in X0

    Parameters
    ----------
    mol : Molecule
        a Molecule object.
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
    maxlan : int
        The number of Lanczos iterations.

    Raises
    ------
    Exception
        DESCRIPTION.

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

    stime_lanczos = time.time()
    if kss.lanczos is None or (kss.scf_inner_iter - 1) % laninter == 0:
        v0 = genX0(mol, 1)

        beta = norm_w(v0)
        v = v0 / beta
        V = copy_w(v)
        Hv = H * v
        h = dot_w(V[:,0:1].T, Hv)
        T = h
        f = Hv - V[:,0:1] * h

        # ONE STEP OF REORTHOGONALIZATION
        s = dot_w(V[:,0:1].T, f)
        h = h + s
        f = f - V[:,0:1] * s

        """
            --- M A I N    L O O P ---
        """
        for j in range(1, maxlan):
            beta = norm_w(f)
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

        T = (T + T.conj().T) / 2
        D, S = np.linalg.eigh(T)
        z = dot_w(V, S[:, maxlan - 1])
        z.psi = array_reshape(z.psi, "1dto2d")
        eigub = D[maxlan - 1]
        eigub += norm_w(H * z - dot_w(z, eigub, 1))

        kss.lanczos = eigub
    else:
        eigub = kss.lanczos

    print(f"upper bound of the spectrum = {eigub:.4f}")
    etime_lanczos = time.time()
    print(f"Time for lanczos is {(etime_lanczos - stime_lanczos):.4f} s")

    stime = time.time()

    X = None
    lambda0 = None
    LVEC = None
    RVEC = None
    W0 = None

    # get size info

    ncol = ncols(X0)
    if ncol <= 0:
        raise Exception(
            "{kss.kseigs_name} requires at least one initial wave function!"
        )
        return

    X, _ = qr_w(X0, 0)
    del X0

    # HX = H * X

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
        XTX = dot_w(X.T, X)
        HX = H * X
        S = dot_w(X.T, HX)
        R = HX - dot_w(X, S)
        HX = HX - dot_w(X, eigub, 1)
        S = S - eigub * XTX
        Grad = dot_w(HX, 2, 1) - dot_w(X, S) - dot_w(HX, XTX)

        # Check for convergence
        for j in range(ncol):
            resnrm[j] = norm_w(R[:, j])

        iconv = np.nonzero(abs_w(resnrm) <= tol)[0]
        nconv = len(iconv)

        if nconv >= ncol:
            break

        if kss.KSEIGS_VEC_HISTORY:
            if iter0 == 1:
                LVEC = np.diag(S).conj().T
                RVEC = abs_w(resnrm).conj().T
            else:
                LVEC = np.vstack((LVEC, np.diag(S).conj().T))
                RVEC = np.vstack((RVEC, abs_w(resnrm).conj().T))

        # apply the preconditioner prec
        W = dot_w(Grad, -1, 1)
        if prec is not None:
            for j in range(ncol):
                W[:, j] = prec * W[:, j]

        if iter0 == 1:
            # exact line search and update
            _, X, _, _, _, HX = linsearchOMM(H, X, W, None, XTX, S, HX, eigub)
        else:
            # update the search direction
            beta = np.real(
                sum_w(conj_w(W) * (W - W0)) / sum_w(conj_w(W0) * W0)
            )
            W = W + bsxfun(W0, beta)

            # line search along the updated search direction
            _, X, _, _, _, HX = linsearchOMM(H, X, W, None, XTX, S, HX, eigub)

        W0 = copy_w(W)

        iter0 += 1
        if kss.ISTQDM:
            pbar.update(1)

    etime = time.time()

    # Rayleigh-Ritz for now (can be removed later)
    S = dot_w(X.T, HX)
    S = (S + S.conj().T) / 2
    D, Q = np.linalg.eigh(S)
    D_real = np.real(D)
    id0 = np.argsort(D_real)
    lambda0 = np.sort(D_real)
    X = dot_w(X, Q[:, id0])

    kss.kseigs_time[-1] += etime - stime

    if kss.ISTQDM:
        pbar.close()
        print("")

    print(f"!!! Time for {kss.kseigs_name} is {(etime-stime):.4f} s")
    print(f"{kss.kseigs_name}_cycle-index: {iter0 - 1}")

    return X, lambda0, LVEC, RVEC


def omm_gpu(mol, H, X0, prec, tol, maxit, maxlan, laninter):
    """
    Compute the invariant subspace associated with the k smallest
    eigenvalues of the Hamiltonian H using Orbital Minimization,
    where k is the number of columns in X0

    Parameters
    ----------
    mol : Molecule
        a Molecule object.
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
    maxlan : int
        The number of Lanczos iterations.

    Raises
    ------
    Exception
        DESCRIPTION.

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

    stime_lanczos = time.time()
    if kss.lanczos is None or (kss.scf_inner_iter - 1) % laninter == 0:
        v0 = genX0(mol, 1)

        beta = norm_w(v0)
        v = v0 / beta
        V = copy_w(v)
        Hv = H * v
        h = dot_w(V[:,0:1].T, Hv)
        T = h
        f = Hv - V[:,0:1] * h

        # ONE STEP OF REORTHOGONALIZATION
        s = dot_w(V[:,0:1].T, f)
        h = h + s
        f = f - V[:,0:1] * s

        """
            --- M A I N    L O O P ---
        """
        for j in range(1, maxlan):
            beta = norm_w(f)
            # T = cp.insert(T, j, 0, axis=0)
            T = cp.vstack((T,cp.zeros((1,T.shape[0]),dtype=cp.complex128)))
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
            T = cp.hstack((T, h))

        T = (T + T.conj().T) / 2
        D, S = cp.linalg.eigh(T)
        z = dot_w(V, S[:, maxlan - 1])
        z.psi = array_reshape(z.psi, "1dto2d")
        eigub = D[maxlan - 1]
        eigub += norm_w(H * z - dot_w(z, eigub, 1))

        kss.lanczos = eigub
    else:
        eigub = kss.lanczos

    print(f"upper bound of the spectrum = {eigub:.4f}")
    etime_lanczos = time.time()
    print(f"Time for lanczos is {(etime_lanczos - stime_lanczos):.4f} s")

    stime = time.time()

    X = None
    lambda0 = None
    LVEC = None
    RVEC = None
    W0 = None

    # get size info

    ncol = ncols(X0)
    if ncol <= 0:
        raise Exception(
            "{kss.kseigs_name} requires at least one initial wave function!"
        )
        return

    X, _ = qr_w(X0, 0)
    del X0

    HX = H * X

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
        XTX = dot_w(X.T, X)
        HX = H * X
        S = dot_w(X.T, HX)
        R = HX - dot_w(X, S)
        HX = HX - dot_w(X, eigub, 1)
        S = S - eigub * XTX
        Grad = dot_w(HX, 2, 1) - dot_w(X, S) - dot_w(HX, XTX)

        # Check for convergence
        for j in range(ncol):
            resnrm[j] = norm_w(R[:, j])

        iconv = cp.nonzero(abs_w(resnrm) <= tol)[0]
        nconv = len(iconv)

        if nconv >= ncol:
            break

        if kss.KSEIGS_VEC_HISTORY:
            if iter0 == 1:
                LVEC = cp.diag(S).conj().T
                RVEC = abs_w(resnrm).conj().T
            else:
                LVEC = cp.vstack((LVEC, cp.diag(S).conj().T))
                RVEC = cp.vstack((RVEC, abs_w(resnrm).conj().T))

        # apply the preconditioner prec
        W = dot_w(Grad, -1, 1)
        if prec is not None:
            for j in range(ncol):
                W[:, j] = prec * W[:, j]

        if iter0 == 1:
            # exact line search and update
            _, X, _, _, _, HX = linsearchOMM(H, X, W, None, XTX, S, HX, eigub)
        else:
            # update the search direction
            beta = cp.real(
                sum_w(conj_w(W) * (W - W0)) / sum_w(conj_w(W0) * W0)
            )
            W = W + bsxfun(W0, beta)

            # line search along the updated search direction
            _, X, _, _, _, HX = linsearchOMM(H, X, W, None, XTX, S, HX, eigub)

        W0 = copy_w(W)

        iter0 += 1
        if kss.ISTQDM:
            pbar.update(1)

    etime = time.time()

    # Rayleigh-Ritz for now (can be removed later)
    S = dot_w(X.T, HX)
    S = (S + S.conj().T) / 2
    D, Q = cp.linalg.eigh(S)
    D_real = cp.real(D)
    id0 = cp.argsort(D_real)
    lambda0 = cp.sort(D_real)
    X = dot_w(X, Q[:, id0])

    kss.kseigs_time[-1] += etime - stime

    if kss.ISTQDM:
        pbar.close()
        print("")

    print(f"!!! Time for {kss.kseigs_name} is {(etime-stime):.4f} s")
    print(f"{kss.kseigs_name}_cycle-index: {iter0 - 1}")

    return X, lambda0, LVEC, RVEC


def linsearchOMM(H, Psi, D, opt, Sw, Hw, HPsi, shift):
    """
    function [x,Psi,Hw,Sw, Enew] = linMinOMM(H,Psi,D,opt)
    D is the line search direction
    E3 is the energy at the starting point
    """

    if kss.ISCUPY:
        import cupy as np
    else:
        import numpy as np

    E3 = OMMenergy(Sw, Hw)
    Hw2 = dot_w(D.T, HPsi)
    HD = H * D
    Hw3 = dot_w(D.T, (HD - dot_w(D, shift, 1)))

    Sw2 = dot_w(D.T, Psi)
    Sw3 = dot_w(D.T, D)

    c0 = E3
    c1 = (
        8 * np.trace(Hw2)
        - 4 * np.trace(np.dot(Sw2, Hw))
        - 4 * np.trace(np.dot(Sw, Hw2))
    )
    c2 = (
        4 * np.trace(Hw3)
        - 2 * np.trace(np.dot(Sw3, Hw))
        - 2 * np.trace(np.dot(Sw, Hw3))
        - 4 * np.trace(np.dot(Sw2, Hw2))
        - 4 * np.trace(np.dot(Sw2.conj().T, Hw2))
    )
    c3 = -4 * np.trace(np.dot(Sw3, Hw2)) - 4 * np.trace(np.dot(Sw2, Hw3))
    c4 = -2 * np.trace(np.dot(Sw3, Hw3))

    # Important, need to take the real part when the Hamiltonian is a complex matrix
    c0r, c1r, c2r, c3r, c4r = (
        np.real(c0),
        np.real(c1),
        np.real(c2),
        np.real(c3),
        np.real(c4),
    )

    # solve the quartic function for the global minimizer x
    # c0+c1*x+c2*x^2+c3*x^3+c4*x^4
    x, fail = solve_quartic(c0r, c1r, c2r, c3r, c4r)
    if fail:
        raise Exception("line search failes")

    # update
    try:
        x = x[0]
    except:
        x = x

    Psi = Psi + dot_w(D, x)
    Hw = Hw + Hw2 * x + Hw2.conj().T * x + Hw3 * (x**2)
    Sw = Sw + Sw2 * x + Sw2.conj().T * x + Sw3 * (x**2)
    HPsi = HPsi + dot_w(HD, x)
    Enew = c4 * (x**4) + c3 * (x**3) + c2 * (x**2) + c1 * x + c0

    return x, Psi, Enew, Hw, Sw, HPsi


def OMMenergy(Sw, Hw):

    if kss.ISCUPY:
        import cupy as np
        from cupyx.scipy.sparse import eye
    else:
        import numpy as np
        from scipy.sparse import eye

    E = np.trace(np.dot((2 * eye(Sw.shape[0]) - Sw), Hw))

    return E


def solve_quartic(c0, c1, c2, c3, c4):
    if kss.ISCUPY:
        import cupy as np
    else:
        import numpy as np

    fail = 0
    a = 3 * c3 / (4 * c4)
    b = 2 * c2 / (4 * c4)

    if abs(b) >= 1e11 or abs(c4) <= 1e-11:
        x_min = -0.5 * c1 / c2
    else:
        d = c1 / (4 * c4)
        Q = (a**2 - 3 * b) / 9
        R = (2 * a**3 - 9 * a * b + 27 * d) / 54

        if R**2 < Q**3:
            theta = np.arccos(R / np.sqrt(Q**3))
            t = np.zeros((3, 1))
            t[0] = -2 * np.sqrt(Q) * np.cos(theta / 3) - a / 3
            t[1] = -2 * np.sqrt(Q) * np.cos((theta + 2 * np.pi) / 3) - a / 3
            t[2] = -2 * np.sqrt(Q) * np.cos((theta - 2 * np.pi) / 3) - a / 3
            z = c4 * (t**4) + c3 * (t**3) + c2 * (t**2) + c1 * t + c0

            if c4 > 0:
                if min(z[0] >= z[1], z[0] >= z[2]):
                    x_order = np.array([0, 1, 2])
                elif z[1] > z[2]:
                    x_order = np.array([1, 2, 0])
                else:
                    x_order = np.array([2, 0, 1])
                if 0 <= t[x_order[0]] and t[x_order[1]] <= t[x_order[0]]:
                    x_min = t[x_order[1]]
                else:
                    x_min = t[x_order[2]]
            else:
                if min(z[0] <= z[1], z[0] <= z[2]):
                    x_min = t[0]
                elif z[1] < z[2]:
                    x_min = t[1]
                else:
                    x_min = t[2]

        else:
            S = -(np.sign(R) + (R == 0)) * (
                abs(R) + np.sqrt(R**2 - Q**3)
            ) ** (1 / 3)
            if S == 0:
                U = 0
            else:
                U = Q / S
            x_min = (S + U) - (a / 3)
            if c4 < 0:
                fail = 1

    return x_min, fail
