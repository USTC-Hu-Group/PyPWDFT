# -*- coding: utf-8 -*-
"""
Created on Wed Mar  6 19:28:45 2024

@author: Jun Gao
"""

import time
import numpy as np
from settings import kss
from src.pp.pseudopotential import getvnlsize
from src.util.tools import array_reshape, cupy_free_all_blocks, triu_indices
from src.util.pypwdft_math import ks_dot, ges
from src.base.wavefun import dot_w


def addnlc(mol, h_diag, sig, vkb):
    """
    add diagonal entries of nonlocal pseudopotential to h_diag
    generate s_diag
    """

    if kss.ISCUPY:
        import cupy as np
    else:
        import numpy as np

    na = mol.natom
    # TODO(Jun Gao): npol = 1 + mol.noncolin 此版本不考虑 spin-noncollinear
    npol = 1
    npw = vkb.shape[0]
    llsiz, lloffset = getvnlsize(mol)
    h_diag = array_reshape(h_diag, "1dto2d")

    # initialize s_diag to 1
    s_diag = np.ones((npw * npol, 1))
    ps1 = np.zeros((2, 1))
    ps2 = np.zeros((2, 1))
    for it in range(na):
        for ih in range(int(lloffset[it]), int(lloffset[it] + llsiz[it])):
            # TODO(Jun Gao): 此版本不考虑 spin-noncollinear
            ps1[0] = sig[ih]
            ps1[1] = 0
            ps2[0] = 0
            ps2[0] = 1

            vkb_i = vkb[:, ih : ih + 1]
            ar = vkb_i * vkb_i.conj()
            for ipol in range(npol):
                h_diag[npw * ipol : npw * (ipol + 1), :] = (
                    h_diag[npw * ipol : npw * (ipol + 1), :] + ps1[ipol] * ar
                )

    return h_diag, s_diag


def diag_david(H, X, ev, cgoptions):
    """
    A single complete Davidson diagonalization process
    """

    if kss.ISCUPY:
        import cupy as np
    else:
        import numpy as np

    # read parameters in cgoptions
    tol = cgoptions["tol"]
    maxiter = cgoptions["maxiter"]
    lrot = cgoptions["lrot"]
    h_diag = cgoptions["h_diag"]
    s_diag = cgoptions["s_diag"]
    npol = cgoptions["npol"]
    btype = cgoptions["btype"]
    david_ndim = max(cgoptions["david_ndim"], 2)

    # get dimension information
    # nvec: nbnd of X
    # nvecx: max dimension of the reduced basis set
    # empty_ethr: threshold for empty bands
    kdim, nvec = X.psi.shape
    # TODO(Jun Gao): npw 似乎没有存在的必要
    npw = int(kdim / npol)
    nvecx = nvec * david_ndim
    empty_ethr = max(5 * tol, 1e-5)
    notcnv = nvec
    nbase = nvec

    # allocate space for iteration
    sc = np.zeros((nvecx, nvecx), dtype=np.complex128)
    hc = np.zeros((nvecx, nvecx), dtype=np.complex128)
    # TODO(Jun Gao): 应该是 vc = np.zeros((nvecx, nvec), dtype=np.complex128)
    vc = np.zeros((nvecx, nvecx), dtype=np.complex128)
    ew = np.zeros((nvecx))
    conv = np.zeros((nvec))

    # exert H on inputed X
    HX = H * X

    if kss.MANUAL_CUPY_FREE:
        cupy_free_all_blocks()

    # TODO(Jun Gao): 为什么要翻倍 需要验证
    HX.psi *= 2

    hc[0:nbase, 0:nbase] = dot_w(X.T, HX)
    sc[0:nbase, 0:nbase] = dot_w(X.T, X)

    if kss.MANUAL_CUPY_FREE:
        cupy_free_all_blocks()

    hc = (hc.conj().T + hc) / 2
    sc = (sc.conj().T + sc) / 2

    if kss.MANUAL_CUPY_FREE:
        cupy_free_all_blocks()

    if lrot:
        index = np.arange(nbase)
        ev[index] = hc[index, index].real
        vc[index, index] = 1
    else:
        # diagonalize the reduced hamiltonian
        ew[0:nvec], vc[0:nvec, 0:nvec] = diag_h(hc, sc, nbase, nvec)
        ev[0:nvec] = ew[0:nvec]

    # allocate space for X/HX
    # TODO(Jun Gao): F style 是必须的，可以节省很多显存占用，这和数据的连续性有关
    # TODO(Jun Gao): 但是 F style 可能会导致 np/cp.dot(A, B out=C) 无法正常运行
    hpsi = np.zeros((npw * npol, nvecx), dtype=np.complex128, order="F")
    hpsi[:, 0:nvec] = HX.psi
    if kss.MANUAL_CUPY_FREE:
        del HX.psi
        del HX
        cupy_free_all_blocks()

    psi = np.zeros((npw * npol, nvecx), dtype=np.complex128, order="F")
    psi[:, 0:nvec] = X.psi
    if kss.MANUAL_CUPY_FREE:
        del X.psi
        cupy_free_all_blocks()

    for dav_iter in range(1, maxiter + 1):
        if kss.MANUAL_CUPY_FREE:
            cupy_free_all_blocks()

        not_conv_idx = np.where(np.logical_not(conv))[0]
        n_not_conv = len(not_conv_idx)
        vc[:, :n_not_conv] = vc[:, not_conv_idx]
        ew[nbase : nbase + n_not_conv] = ev[not_conv_idx]

        my_n = nbase
        nbase_temp = nbase

        psi[0:kdim, nbase : nbase + notcnv] = ks_dot(
            psi[0:kdim, 0:my_n], vc[0:my_n, 0:notcnv]
        )

        psi[:, nbase : nbase + notcnv] *= -1
        psi[:, nbase : nbase + notcnv] *= np.tile(
            ew[nbase : nbase + notcnv], (npw * npol, 1)
        )
        if kss.MANUAL_CUPY_FREE:
            cupy_free_all_blocks()

        psi[0:kdim, nbase : nbase + notcnv] += ks_dot(
            hpsi[0:kdim, 0:my_n], vc[0:my_n, 0:notcnv]
        )

        if kss.MANUAL_CUPY_FREE:
            x1 = np.tile(s_diag, (1, notcnv))
            x1 *= np.tile(ew[nbase : nbase + notcnv], (npw * npol, 1))
            x = np.tile(2 * h_diag, (1, notcnv))
            x -= x1
            del x1
            cupy_free_all_blocks()
        else:
            x = np.tile(2 * h_diag, (1, notcnv)) - np.tile(
                ew[nbase : nbase + notcnv], (npw * npol, 1)
            ) * np.tile(s_diag, (1, notcnv))

        if kss.MANUAL_CUPY_FREE:
            denm = x - 1
            denm *= denm
            denm += 1
            np.sqrt(denm, out=denm)
            denm += x
            denm += 1
            denm *= 0.5
            del x
        else:
            denm = 0.5 * (1 + x + np.sqrt(1 + (x - 1) * (x - 1)))
            del x

        psi[:, nbase : nbase + notcnv] /= denm
        del denm

        index = np.arange(notcnv)
        psi_dot = psi[:, nbase + index].conj()
        psi_dot *= psi[:, nbase + index]
        ew[index] = np.sum(psi_dot, 0)
        del psi_dot
        psi[:, nbase + index] /= np.sqrt(ew[index])

        X.psi = psi[:, nbase : nbase + notcnv]
        HX = H * X
        HX.psi *= 2
        hpsi[:, nbase : nbase + notcnv] = HX.psi
        if kss.MANUAL_CUPY_FREE:
            del HX
            del X.psi
            cupy_free_all_blocks()

        my_n = nbase + notcnv

        hc[nbase : nbase + notcnv, 0:my_n] = ks_dot(
            hpsi[0:kdim, nbase : nbase + notcnv].conj().T, psi[0:kdim, 0:my_n]
        )
        sc[nbase : nbase + notcnv, 0:my_n] = ks_dot(
            psi[0:kdim, nbase : nbase + notcnv].conj().T, psi[0:kdim, 0:my_n]
        )

        nbase = nbase + notcnv

        index = np.arange(nbase_temp, nbase)
        hc[index, index] = hc[index, index].real + 0j
        sc[index, index] = sc[index, index].real + 0j

        row_idx, col_idx = triu_indices(nbase, k=1)
        mask = col_idx >= nbase_temp
        hc[row_idx[mask], col_idx[mask]] = hc[
            col_idx[mask], row_idx[mask]
        ].conj()
        sc[row_idx[mask], col_idx[mask]] = sc[
            col_idx[mask], row_idx[mask]
        ].conj()

        ew[0:nvec], vc[0:nbase, 0:nvec] = diag_h(hc, sc, nbase, nvec)

        # calculate number of the convergenced vectors
        mask = btype[0, :] == 1
        threshold = np.where(mask, tol, empty_ethr)
        conv[:nvec] = np.abs(ew[:nvec] - ev[:nvec]) < threshold
        notcnv = int(np.sum(np.logical_not(conv)))
        ev[0:nvec] = ew[0:nvec]

        if (notcnv == 0) or (nbase + notcnv > nvecx) or (dav_iter == maxiter):
            my_n = nbase

            psi[:, 0:nvec] = ks_dot(psi[0:kdim, 0:my_n], vc[0:my_n, 0:nvec])

            cgoptions["notcnv"] = notcnv
            if notcnv == 0:
                cgoptions["dav_iter"] += dav_iter
                del hpsi
                X.psi = psi[:, 0:nvec].copy()
                break
            elif dav_iter == maxiter:
                cgoptions["dav_iter"] += dav_iter
                del hpsi
                X.psi = psi[:, 0:nvec].copy()
                break

            psi[0:kdim, nvec : 2 * nvec] = ks_dot(
                hpsi[0:kdim, 0:my_n], vc[0:my_n, 0:nvec]
            )

            hpsi[:, 0:nvec] = psi[:, nvec : 2 * nvec]

            nbase = nvec

            hc[0:nbase, 0:nbase] = 0
            sc[0:nbase, 0:nbase] = 0
            vc[0:nbase, 0:nbase] = 0

            index = np.arange(nbase)
            hc[index, index] = ev[index] + 0j
            sc[index, index] = 1
            vc[index, index] = 1

    return X, ev, cgoptions


def diag_h(hc0, sc0, nbase, nvec):
    """
    Solve the generalized eigenvalue problem for the unconverged subspace.
    """

    if kss.ISCUPY:
        import cupy as np
    else:
        import numpy as np

    hc = hc0[0:nbase, 0:nbase]
    sc = sc0[0:nbase, 0:nbase]

    if kss.MANUAL_CUPY_FREE:
        kss.max_gpu_usage = max(
            np.get_default_memory_pool().total_bytes(), kss.max_gpu_usage
        )

    D, V = ges(a=hc, b=sc, subset_by_index=[0, nvec - 1], g2s=1)

    D = np.real(D)

    return D, V


def davidson_qe_cpu(
    mol, H, X0, tol, maxit, iter0, h_diag, s_diag, davsteps, david_ndim
):
    """
    precondition comprises Ekin,Vloc and Vnlc
    """

    stime = time.time()

    # TODO(Jun Gao): npol = 1 + mol.noncolin 此版本不考虑 spin-noncollinear
    npol = 1
    cgoptions = {}
    cgoptions["tol"] = tol
    cgoptions["dav_iter"] = 0
    cgoptions["maxiter"] = maxit
    cgoptions["h_diag"] = h_diag
    cgoptions["s_diag"] = s_diag
    cgoptions["notcnv"] = X0.psi.shape[1]
    cgoptions["npol"] = npol
    nabnd = X0.psi.shape[1]
    # TODO(Jun Gao): btype 对应空态应该设置为0 目前并未做处理
    cgoptions["btype"] = np.ones((1, nabnd))
    cgoptions["david_ndim"] = david_ndim

    # TODO(Jun Gao): 此版本不考虑 mol.lsda
    e = 2 * H.eband

    conv = False
    ntry = 0
    while not conv:
        print(f"The {ntry+1}th try")
        cgoptions["lrot"] = iter0 == 1
        X0, e, cgoptions = diag_david(H, X0, e, cgoptions)
        ntry += 1
        if ntry >= davsteps or cgoptions["notcnv"] == 0:
            conv = True

    X = X0
    lambda0 = e / 2

    etime = time.time()
    kss.kseigs_time[-1] += etime - stime
    print(f"!!! Time for {kss.kseigs_name} is {(etime-stime):.4f} s")

    return X, lambda0


def davidson_qe_gpu(
    mol, H, X0, tol, maxit, iter0, h_diag, s_diag, davsteps, david_ndim
):
    """
    precondition comprises Ekin,Vloc and Vnlc
    """

    stime = time.time()

    import cupy as cp

    # TODO(Jun Gao): npol = 1 + mol.noncolin 此版本不考虑 spin-noncollinear
    npol = 1
    cgoptions = {}
    cgoptions["tol"] = tol
    cgoptions["dav_iter"] = 0
    cgoptions["maxiter"] = maxit
    cgoptions["h_diag"] = h_diag
    cgoptions["s_diag"] = s_diag
    cgoptions["notcnv"] = X0.psi.shape[1]
    cgoptions["npol"] = npol
    nabnd = X0.psi.shape[1]
    # TODO(Jun Gao): btype 对应空态应该设置为0 目前并未做处理
    cgoptions["btype"] = cp.ones((1, nabnd))
    cgoptions["david_ndim"] = david_ndim

    # TODO(Jun Gao): 此版本不考虑 mol.lsda
    e = 2 * H.eband

    conv = False
    ntry = 0
    while not conv:
        print(f"The {ntry+1}th try")
        cgoptions["lrot"] = iter0 == 1
        X0, e, cgoptions = diag_david(H, X0, e, cgoptions)
        ntry += 1
        if ntry >= davsteps or cgoptions["notcnv"] == 0:
            conv = True

    X = X0
    lambda0 = e / 2

    etime = time.time()
    kss.kseigs_time[-1] += etime - stime
    print(f"!!! Time for {kss.kseigs_name} is {(etime-stime):.4f} s")

    return X, lambda0
