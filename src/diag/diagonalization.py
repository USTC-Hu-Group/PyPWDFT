# -*- coding: utf-8 -*-
"""
Created on Mon Sep 25 10:27:57 2023

@author: Jun Gao
"""

from src.base.wavefun import ncols
from settings import kss
import time
from src.util.tools import cupy_free_all_blocks


def diagonalization(mol, H, X, prec, options):
    """
    update the wavefunctions by computing the invariant
    subspace associated with the lowest eigenvalues of H

    Parameters
    ----------
    mol : Molecule
        a Molecule object.
    H : Ham
        a Hamiltonian object.
    X : Wavefun
        the initial guess of the wave function in Fourier space (Wavefun object).
    prec : Wavefun
        preconditioner.
    options : Setksopt
        a PyPWDFT options class.

    Returns
    -------
    X : Wavefun
        S corresponding to the smallest D of H (Wavefun object).
    ev : array_like
        approximations to the smallest D of H.

    """

    eigmethod = options.eigmethod.upper()
    ev = None

    # 内存峰值为 16 倍倒空间波函数
    if eigmethod in ["LOBPCG", "LOBPCG1"]:
        X, ev = diagonalization_lobpcg(H, X, prec, options)

    elif eigmethod in ["LOBPCG2"]:
        X, ev = diagonalization_lobpcg2(mol, H, X, prec, options)

    elif eigmethod in ["PPCG"]:
        X, ev = diagonalization_ppcg(H, X, prec, options)

    # 内存峰值为 7 + (子空间维度*2 + 2) 倍倒空间波函数
    elif eigmethod in ["DAVIDSON", "DAVIDSON_QE", "DAVIDSON1"]:
        X, ev = diagonalization_davidson_qe(mol, H, X, prec, options)

    elif eigmethod in ["DAVIDSON2"]:
        X, ev = diagonalization_davidson2(mol, H, X, prec, options)

    elif eigmethod in ["SD"]:
        X, ev = diagonalization_sd(H, X, prec, options)

    elif eigmethod in ["OMM"]:
        X, ev = diagonalization_omm(mol, H, X, prec, options)

    elif eigmethod in ["CHEBYFILT"]:
        X, ev = diagonalization_chebyfilt(mol, H, X, options)

    elif eigmethod in ["LOBPCG_SD"]:
        import numpy as np

        n_lob, n_dav, n_max = 1, 9, options.maxscfiter

        if (
            kss.scf_inner_iter == 1
            or kss.scf_inner_iter >= n_max
            or (kss.scf_inner_iter - 1) % (n_dav + n_lob) in np.arange(n_lob)
        ):
            X, ev = diagonalization_lobpcg(H, X, prec, options)
        else:
            X, ev = diagonalization_sd(H, X, prec, options)

        if kss.ISCUPY:
            kss.kseigs_name = "LOBPCG_SD_GPU"
        else:
            kss.kseigs_name = "LOBPCG_SD_CPU"

    else:
        print(f"! Unknown method {eigmethod} for diagonalizing H!")
        print("! Use the default iterative diagonalization algorithm LOBPCG")
        X, ev = diagonalization_lobpcg(H, X, prec, options)

    if eigmethod in ["OMM"]:
        from src.base.wavefun import dot_w

        if kss.ISCUPY:
            import cupy as np
        else:
            import numpy as np

        HX = H * X
        G = dot_w(X.T, HX)
        D, _ = np.linalg.eigh(G)
        ev = np.sort(np.real(D))

    return X, ev


def diagonalization_lobpcg(H, X, prec, options):
    """
    LOBPCG 算法的调用函数
    """

    if kss.ISCUPY:
        from src.diag.lobpcg import lobpcg_gpu

        kss.kseigs_name = "LOBPCG_GPU"
        X, ev, _, _ = lobpcg_gpu(H, X, prec, options.cgtol, options.maxcgiter)
    else:
        from src.diag.lobpcg import lobpcg_cpu

        kss.kseigs_name = "LOBPCG_CPU"
        X, ev, _, _ = lobpcg_cpu(H, X, prec, options.cgtol, options.maxcgiter)

    return X, ev


def diagonalization_lobpcg2(mol, H, X, prec, options):
    """
    LOBPCG 算法的调用函数, 旧版本
    """

    if kss.ISCUPY:
        from src.diag.lobpcg import lobpcg2_gpu

        kss.kseigs_name = "LOBPCG2_GPU"
        X, ev, _, _ = lobpcg2_gpu(
            mol, H, X, prec, options.cgtol, options.maxcgiter
        )
    else:
        from src.diag.lobpcg import lobpcg2_cpu

        kss.kseigs_name = "LOBPCG2_CPU"
        X, ev, _, _ = lobpcg2_cpu(
            mol, H, X, prec, options.cgtol, options.maxcgiter
        )

    return X, ev


def diagonalization_ppcg(H, X, prec, options):
    """
    PPCG 算法的调用函数
    """

    if kss.ISCUPY:
        from src.diag.ppcg import ppcg_gpu
        from src.diag.lobpcg import lobpcg_gpu

        if kss.scf_inner_iter <= options.ppcg_init_steps:
            kss.kseigs_name = "PPCG_INIT_GPU"
            X, ev, _, _ = lobpcg_gpu(
                H, X, prec, options.cgtol, options.maxcgiter
            )
        else:
            kss.kseigs_name = "PPCG_GPU"
            X, ev = ppcg_gpu(
                H, X, prec, options.maxcgiter, options.ppcg_block_size
            )
    else:
        from src.diag.ppcg import ppcg_cpu
        from src.diag.lobpcg import lobpcg_cpu

        if kss.scf_inner_iter <= options.ppcg_init_steps:
            kss.kseigs_name = "PPCG_INIT_CPU"
            X, ev, _, _ = lobpcg_cpu(
                H, X, prec, options.cgtol, options.maxcgiter
            )
        else:
            kss.kseigs_name = "PPCG_CPU"
            X, ev = ppcg_cpu(
                H, X, prec, options.maxcgiter, options.ppcg_block_size
            )

    return X, ev


def diagonalization_davidson_qe(mol, H, X, prec, options):
    """
    DAVIDSON 算法的调用函数，QE 版本
    """

    if kss.ISCUPY:
        kss.kseigs_name = "DAVIDSON_QE_GPU"
    else:
        kss.kseigs_name = "DAVIDSON_QE_CPU"

    if kss.scf_inner_iter == 1:
        from src.util.pypwdft_math import fft3
        from src.diag.davidson_qe import addnlc

        stime = time.time()
        # TODO(Jun Gao): npol 没有定义，因为该版本未考虑自旋
        vion_g = fft3(H.vion)
        vion_g *= 1 / mol.n1 / mol.n2 / mol.n3
        h_diag = H.gkin + vion_g[0][0][0]

        if kss.MANUAL_CUPY_FREE:
            del vion_g
            if hasattr(options, "h_diag"):
                del options.h_diag
                del options.s_diag
            cupy_free_all_blocks()

        h_diag, s_diag = addnlc(mol, h_diag, H.vnlsign, H.vnlmat)
        options.h_diag = h_diag
        options.s_diag = s_diag
        etime = time.time()
        print(
            f"!!! Time for {kss.kseigs_name} initialization is {(etime-stime):.4f} s"
        )

    if kss.ISCUPY:
        from src.diag.davidson_qe import davidson_qe_gpu

        X, ev = davidson_qe_gpu(
            mol,
            H,
            X,
            options.cgtol,
            options.maxcgiter,
            kss.scf_inner_iter,
            options.h_diag,
            options.s_diag,
            options.davsteps,
            options.david_ndim,
        )
    else:
        from src.diag.davidson_qe import davidson_qe_cpu

        X, ev = davidson_qe_cpu(
            mol,
            H,
            X,
            options.cgtol,
            options.maxcgiter,
            kss.scf_inner_iter,
            options.h_diag,
            options.s_diag,
            options.davsteps,
            options.david_ndim,
        )

    return X, ev


def diagonalization_davidson2(mol, H, X, prec, options):
    """
    DAVIDSON 算法的调用函数，旧版本
    """

    if kss.ISCUPY:
        from src.diag.davidson import davidson2_gpu

        kss.kseigs_name = "DAVIDSON2_GPU"
        X, ev, _, _ = davidson2_gpu(
            mol, H, X, prec, options.cgtol, options.davsteps, options.maxcgiter
        )
    else:
        from src.diag.davidson import davidson2_cpu

        kss.kseigs_name = "DAVIDSON2_CPU"
        X, ev, _, _ = davidson2_cpu(
            mol, H, X, prec, options.cgtol, options.davsteps, options.maxcgiter
        )

    return X, ev


def diagonalization_sd(H, X, prec, options):
    """
    Steepest Descent 算法的调用函数
    """

    if kss.ISCUPY:
        from src.diag.sd import sd_gpu

        kss.kseigs_name = "SD_GPU"
        X, ev = sd_gpu(H, X, prec, options.cgtol, options.maxcgiter)
    else:
        from src.diag.sd import sd_cpu

        kss.kseigs_name = "SD_CPU"
        X, ev = sd_cpu(H, X, prec, options.cgtol, options.maxcgiter)

    return X, ev


def diagonalization_omm(mol, H, X, prec, options):
    """
    OMM 算法的调用函数
    """

    maxlan = 10

    if kss.ISCUPY:
        from src.diag.omm import omm_gpu

        kss.kseigs_name = "OMM_GPU"
        X, ev, _, _ = omm_gpu(
            mol,
            H,
            X,
            prec,
            options.cgtol,
            options.maxcgiter,
            maxlan,
            options.laninter,
        )
    else:
        from src.diag.omm import omm_cpu

        kss.kseigs_name = "OMM_CPU"
        X, ev, _, _ = omm_cpu(
            mol,
            H,
            X,
            prec,
            options.cgtol,
            options.maxcgiter,
            maxlan,
            options.laninter,
        )

    return X, ev


def diagonalization_chebyfilt(mol, H, X, options):
    """
    CHEBYFILT 算法的调用函数
    """

    ncol = ncols(X)

    if kss.ISCUPY:
        from src.diag.chebyfilt import chebyfilt_gpu

        kss.kseigs_name = "CHEBYFILT_GPU"
        X, ev = chebyfilt_gpu(
            mol, H, X, ncol, options.degree, options.laninter
        )
    else:
        from src.diag.chebyfilt import chebyfilt_cpu

        kss.kseigs_name = "CHEBYFILT_CPU"
        X, ev = chebyfilt_cpu(
            mol, H, X, ncol, options.degree, options.laninter
        )

    return X, ev
