# -*- coding: utf-8 -*-
"""
Created on Sat May 20 17:53:06 2023

@author: Jun Gao
"""


import time
import warnings
import numpy as np
import scipy as sp
from src.util.constants import EPS
from src.util.tools import (
    n2c,
    get_nthreads,
    cupy_stream_synchronize,
)

####################################################
"""    Mathematical processing function    """
####################################################


def qr(a=None, n=0):
    """
    Compute QR decomposition of a matrix.
    """

    from settings import kss

    if kss.ISCUPY:
        import cupy as cp

        """cupy"""
        if n == 0:
            return cp.linalg.qr(a)
        elif n == 1:
            return cp.linalg.qr(a, mode="complete")
        else:
            raise Exception("! Wrong input for qr: n")
    else:
        if kss.ISSCIPY:
            """scipy"""
            if n == 0:
                return sp.linalg.qr(a, mode="economic")
            elif n == 1:
                return sp.linalg.qr(a)
            else:
                raise Exception("! Wrong input for qr: n")
        else:
            """numpy"""
            if n == 0:
                return np.linalg.qr(a)
            elif n == 1:
                return np.linalg.qr(a, mode="complete")
            else:
                raise Exception("! Wrong input for qr: n")


def cholesky(a=None, lower=True):
    """
    Return the Cholesky decomposition
    Default is lower-triangular.
    """

    from settings import kss

    if kss.ISCUPY:
        import cupy as cp

        """cupy"""
        L = cp.linalg.cholesky(a)

        if not lower:
            L = L.conj().T
    else:
        if kss.ISSCIPY:
            """scipy"""
            L = sp.linalg.cholesky(a, lower=lower)
        else:
            """numpy"""
            L = np.linalg.cholesky(a)

            if not lower:
                L = L.conj().T

    return L


def ges(a=None, b=None, lower=True, subset_by_index=None, g2s=True):
    """
    Generalized eigenvalue solving
    """

    from settings import kss

    if kss.ISCUPY:
        if g2s:
            """
            GEP --> SEP
            """
            import cupy as cp

            L = cholesky(b)  # lower-triangular
            L_T = L.conj().T
            D, S = cp.linalg.eigh(
                cp.dot(cp.linalg.solve(L, a), cp.linalg.inv(L_T))
            )
            S = cp.linalg.solve(L_T, S)
            if subset_by_index is not None:
                D = D[subset_by_index[0] : (subset_by_index[1] + 1)]
                S = S[:, subset_by_index[0] : (subset_by_index[1] + 1)]
        else:
            D, S = sp.linalg.eigh(
                a.get(), b.get(), lower=lower, subset_by_index=subset_by_index
            )
            D = n2c(D)
            S = n2c(S)

    else:
        D, S = sp.linalg.eigh(
            a, b, lower=lower, subset_by_index=subset_by_index
        )

    return D, S


def fft3(X):

    from settings import kss

    if kss.UNIFY_FFT_3D and len(X.shape) != 3:
        raise Exception("Force FFT to process 3D matrices")

    ovr = kss.FFT_OVERWRITE == 1

    stime = time.time()
    if kss.ISCUPY:
        """cupy"""
        import cupyx as cpx
        import cupy as cp

        if kss.ISSCIPY:
            X = cpx.scipy.fft.fftn(X, axes=(0, 1, 2), overwrite_x=ovr)
        else:
            X = cp.fft.fftn(X, axes=(0, 1, 2))
        cupy_stream_synchronize()
    else:
        nthreads = get_nthreads()

        if kss.ISPYFFTW:
            """pyfftw"""
            from pyfftw.interfaces import scipy_fftpack

            X = scipy_fftpack.fftn(
                X, axes=(0, 1, 2), threads=nthreads, overwrite_x=ovr
            )
        else:
            if kss.ISSCIPY:
                """scipy"""
                from scipy.fft import fftn

                X = fftn(X, axes=(0, 1, 2), workers=nthreads, overwrite_x=ovr)
            else:
                """numpy"""
                X = np.fft.fftn(X, axes=(0, 1, 2))

    etime = time.time()
    kss.fft_time[-1] += etime - stime

    return X


def ifft3(X):

    from settings import kss

    if kss.UNIFY_FFT_3D and len(X.shape) != 3:
        raise Exception("Force IFFT to process 3D matrices")

    ovr = kss.FFT_OVERWRITE == 1

    stime = time.time()
    if kss.ISCUPY:
        """cupy"""
        import cupyx as cpx
        import cupy as cp

        if kss.ISSCIPY:
            X = cpx.scipy.fft.ifftn(X, axes=(0, 1, 2), overwrite_x=ovr)
        else:
            X = cp.fft.ifftn(X, axes=(0, 1, 2))
        cupy_stream_synchronize()
    else:
        nthreads = get_nthreads()

        if kss.ISPYFFTW:
            """pyfftw"""
            from pyfftw.interfaces import scipy_fftpack

            X = scipy_fftpack.ifftn(
                X, axes=(0, 1, 2), threads=nthreads, overwrite_x=ovr
            )
        else:
            if kss.ISSCIPY:
                """scipy"""
                from scipy.fft import ifftn

                X = ifftn(X, axes=(0, 1, 2), workers=nthreads, overwrite_x=ovr)
            else:
                """numpy"""
                X = np.fft.ifftn(X, axes=(0, 1, 2))

    etime = time.time()
    kss.fft_time[-1] += etime - stime

    return X


def ks_dot(X, Y):
    from settings import kss

    stime = time.time()
    if isinstance(X, int) or isinstance(Y, int):
        Z = X * Y
    else:
        # TODO(Jun Gao): 单纯的矩阵乘操作改成 np.matmul() 或者 @ 是官方更推荐的方法
        # TODO(Jun Gao): 但是该函数除了处理矩阵乘还会处理向量点积和极少数的标量和矩阵的乘积
        if kss.ISCUPY:
            import cupy as cp

            Z = cp.dot(X, Y)
            cupy_stream_synchronize()
        else:
            Z = np.dot(X, Y)

    etime = time.time()
    kss.dot_time[-1] += etime - stime

    return Z


def sumel(A):
    """
    SUMEL sums all the elements.
    """

    if isinstance(A, (tuple, list)):
        s = 0.0
        for x in A:
            s += sumel(x)
    else:
        s = np.sum(A)

    return s


def simpson(nMesh=None, func=None, rab=None, dim=None):
    """
    SIMPSON  Compute the integration of the given function using Simpson's rule.
    """
    from settings import kss

    if kss.ISCUPY:
        import cupy as np
    else:
        import numpy as np

    if dim is None:
        dim = 0
    elif dim > func.ndim:
        intf = func
        return
    else:
        dim = dim - 1

    ndim = func.ndim
    # np.moveaxis return a view of func
    if dim > 0:
        for i in range(dim):
            func = np.moveaxis(func, 0, -1)
    elif dim < 0:
        for i in range(-dim):
            func = np.moveaxis(func, -1, 0)

    siz = func.shape
    rab = rab.reshape((-1, 1))

    idx = np.arange(1, nMesh - 1, 2) - 1

    if not kss.MANUAL_CUPY_FREE:
        f = func * np.tile(rab, (1, siz[1]))
        del func
        intf = np.sum(
            1 / 3 * (f[idx, :] + 4 * f[idx + 1, :] + f[idx + 2, :]), axis=0
        )
    else:
        func *= rab
        intf = func[idx + 1, :]
        intf *= 4
        intf += func[idx, :]
        intf += func[idx + 2, :]
        del func
        intf *= 1 / 3
        intf = np.sum(intf, axis=0)

    dim = ndim - dim
    if dim > 0:
        for i in range(dim):
            intf = np.moveaxis(intf, 0, -1)
    elif dim < 0:
        for i in range(-dim):
            intf = np.moveaxis(intf, -1, 0)

    if kss.ISCUPY and len(intf) == 1:
        intf = intf[0]

    return intf


def ylmr(**kwargs):
    """
    1--kwargs：xyz
    2--kwargs：xyz,maxl
    3--kwargs：x,y,z
    4--kwargs：x,y,z,maxl
    """

    from settings import kss

    if kss.ISCUPY:
        import cupy as np
    else:
        import numpy as np

    if kss.isopensource:
        eps = EPS()
    else:
        eps = 1e-9

    keys = kwargs.keys()
    if len(keys) == 1:
        if "xyz" in keys:
            xyz = kwargs["xyz"]
            x = xyz[:, 0]
            y = xyz[:, 1]
            z = xyz[:, 2]
            maxl = 9
        else:
            raise Exception("! wrong input with ylmr ")
    if len(keys) == 2:
        if "xyz" in keys and "maxl" in keys:
            xyz = kwargs["xyz"]
            x = xyz[:, 0]
            y = xyz[:, 1]
            z = xyz[:, 2]
        else:
            raise Exception("! wrong input with ylmr ")
    if len(keys) == 3:
        if "x" in keys and "y" in keys and "z" in keys:
            maxl = 9
            x = kwargs["x"]
            y = kwargs["y"]
            z = kwargs["z"]
        else:
            raise Exception("! wrong input with ylmr ")
    if len(keys) == 4:
        if "x" in keys and "y" in keys and "z" in keys and "maxl" in keys:
            maxl = int(kwargs["maxl"])
            x = kwargs["x"]
            y = kwargs["y"]
            z = kwargs["z"]
        else:
            raise Exception("! wrong input with ylmr ")

    len0 = len(x)

    if maxl == 0:
        YlmrTab = np.tile(np.sqrt(1 / 4.0 / np.pi), (len0, 1))
        return YlmrTab

    r = np.sqrt(x**2 + y**2 + z**2)

    zeroidxr = np.abs(r) < eps
    zeroidxx = np.abs(x) < eps
    cost = z / r
    cost[zeroidxr] = 0

    phi = np.arctan(y / x)
    lzidx = x < -eps
    phi[zeroidxx] = np.pi / 2 * np.sign(y[zeroidxx])
    phi[lzidx] = phi[lzidx] + np.pi

    sent = np.sqrt(np.maximum(0, 1 - cost**2))

    YlmrTab = np.zeros((len0, (1 + maxl) ** 2))
    Q = np.zeros((len0, maxl + 1, maxl + 1))

    lm = 0
    for ll in range(maxl + 1):
        pref = np.sqrt((2 * ll + 1) / 4 / np.pi)

        if ll == 0:
            Q[:, ll, 0] = np.ones(len0)
            # Q[:,ll,0:1] = np.ones((len0,1))
        elif ll == 1:
            Q[:, ll, 0] = cost
            Q[:, ll, 1] = -sent / np.sqrt(2)
        else:
            for m in range(ll + 1):
                Q[:, ll, m] = (
                    cost
                    * (2 * ll - 1)
                    / np.sqrt(ll**2 - m**2)
                    * Q[:, ll - 1, m]
                    - np.sqrt((ll - 1) ** 2 - m**2)
                    / np.sqrt(ll**2 - m**2)
                    * Q[:, ll - 2, m]
                )

            Q[:, ll, ll - 1] = (
                cost * np.sqrt(2 * ll - 1) * Q[:, ll - 1, ll - 1]
            )
            Q[:, ll, ll] = (
                -np.sqrt(2 * ll - 1)
                / np.sqrt(2 * ll)
                * sent
                * Q[:, ll - 1, ll - 1]
            )

        # m < 0
        for m in range(-ll, 0):
            lm = lm + 1
            YlmrTab[:, lm - 1] = (
                pref * np.sqrt(2) * Q[:, ll, -m] * np.sin(-m * phi)
            )

        # m = 0
        lm = lm + 1
        YlmrTab[:, lm - 1] = pref * Q[:, ll, 0]

        # m > 0
        for m in range(ll):
            lm = lm + 1
            YlmrTab[:, lm - 1] = (
                pref * np.sqrt(2) * Q[:, ll, m + 1] * np.cos((m + 1) * phi)
            )

    return YlmrTab


def bessel(l, x):
    """
    # BESSEL  Compute the approximated Bessel function of the first kind.
    """

    from settings import kss

    if kss.ISCUPY:
        import cupy as np
    else:
        import numpy as np

    eps = EPS()

    xseries = 0.05
    jl = np.zeros(x.shape)

    idxzero = np.abs(x) < eps
    if l == 0:
        jl[idxzero] = 1
    else:
        jl[idxzero] = 0

    idx = (np.abs(x) >= eps) & (np.abs(x) <= xseries)

    if len(x.shape) > 2:
        raise Exception("bessel :: len(x.shape) > 2")

    mat_x = x.T.flatten()
    mat_idx = idx.T.flatten()
    xcur = mat_x[mat_idx]

    xlcur = xcur**l

    if len(jl.shape) > 2:
        raise Exception("bessel :: len(jl.shape) > 2")
    mat_jl = jl.T.flatten()

    if kss.isopensource:
        mat_jl[mat_idx] = (
            xlcur
            / doublefactorial(2 * l + 1)
            * (1 - (xcur**2) / 1 / 2 / (2 * l + 3))
            * (1 - (xcur**2) / 2 / 2 / (2 * l + 5))
            * (1 - (xcur**2) / 3 / 2 / (2 * l + 7))
            * (1 - (xcur**2) / 4 / 2 / (2 * l + 9))
        )
    else:
        mat_jl[mat_idx] = (
            xlcur
            / doublefactorial(2 * l + 1)
            * (
                1
                - (xcur**2)
                / 1
                / 2
                / (2 * l + 3)
                * (
                    1
                    - (xcur**2)
                    / 2
                    / 2
                    / (2 * l + 5)
                    * (
                        1
                        - (xcur**2)
                        / 3
                        / 2
                        / (2 * l + 7)
                        * (1 - (xcur**2) / 4 / 2 / (2 * l + 9))
                    )
                )
            )
        )

    idxseries = np.abs(x) > xseries

    if len(idxseries.shape) > 2:
        raise Exception("bessel :: len(idxseries.shape) > 2")
    mat_idxseries = idxseries.T.flatten()
    xcur = mat_x[mat_idxseries]

    if l == 0:
        mat_jl[mat_idxseries] = np.sin(xcur) / xcur
    elif l == 1:
        mat_jl[mat_idxseries] = (np.sin(xcur) / xcur - np.cos(xcur)) / xcur
    elif l == 2:
        mat_jl[mat_idxseries] = (
            np.sin(xcur) * (3 / xcur - xcur) - np.cos(xcur) * 3
        ) / xcur**2
    elif l == 3:
        mat_jl[mat_idxseries] = (
            np.sin(xcur) * (15 / xcur - 6 * xcur)
            + np.cos(xcur) * (xcur**2 - 15)
        ) / xcur**3
    elif l == 4:
        mat_jl[mat_idxseries] = (
            np.sin(xcur) * (105 - 45 * xcur**2 + xcur**4)
            + np.cos(xcur) * (10 * xcur**3 - 105 * xcur)
        ) / xcur**5
    elif l == 5:
        sx = np.sin(xcur)
        cx = np.cos(xcur)
        mat_jl[mat_idxseries] = (
            -cx
            - (
                945 * cx / xcur**4
                + 105 * cx / xcur**2
                + 945 * sx / xcur**5
                - 402 * sx / xcur**3
                + 15 * sx / xcur
            )
        ) / xcur
    elif l == 6:
        sx = np.sin(xcur)
        cx = np.cos(xcur)
        mat_jl[mat_idxseries] = (
            -10395 * cx / xcur**5
            + 1260 * cx / xcur**3
            - 21 * cx / xcur
            - sx
            + 10395 * sx / xcur**6
            - 4725 * sx / xcur**4
            + 210 * sx / xcur**2
        ) / xcur
    else:
        warnings.warn("Bessel function does not support the given l")

    jl = mat_jl.reshape((x.shape), order="f")

    return jl


def doublefactorial(n):
    """
    bessel built-in function
    """

    ifwhile = True

    m = n

    while ifwhile:
        if n > 2:
            n = n - 2
            m = m * n
        else:
            ifwhile = False

    return m


def fermidirac(ev, efermi, Tbeta):
    """
    FERMIDIRAC calculates Fermi-Dirac distribution.
    f = FERMIDIRAC(ev,efermi,Tbeta) returns the Fermi-Dirac distribution
    with Fermi energy efermi, temperature Tbeta at energy ev.
    The Fermi-Dirac distribution is defined as follows,
    f(e) = \frac{1}{ exp{ (e-e_{Fermi})/T_{beta} } +1 }.
    """

    f = 1 / (1 + np.exp((ev - efermi) / Tbeta))

    return f
