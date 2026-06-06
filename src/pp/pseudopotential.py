# -*- coding: utf-8 -*-
"""
Created on Tue May 23 12:08:01 2023

@author: Jun Gao, Wenxin Peng
"""

import math
import numpy as np
from src.util.constants import e2Def, meDef
from src.util.pypwdft_math import simpson, ifft3, ylmr, bessel
from src.util.tools import n2c, cupy_free_all_blocks
from settings import kss


def vloc2g(pp, gkk):
    """
    VLOC2G converts Vloc at irregular grid in real-space to uniform grid in
    G-space.

    vlocg, rhog = vloc2g(pp, gkk) calculate the Fourier transform of the
    Vloc in the pseudo potential to G-space at location gl. The input of
    this function is the pseudo potential and gl. And the function returns
    the Vloc at G-space on gl and the corresponding rho. The detailed
    implementation of the Fourier transform are detailed in the documents.
    """

    e2 = e2Def()

    n = len(pp.r)
    ngl = len(gkk)
    r = pp.r.A.flatten()
    rab = pp.rab.A.flatten()
    vloc = pp.vloc.A.flatten()
    rho = pp.rhoatom.A.flatten()
    zp = pp.info["z_valence"]

    if kss.ISCUPY:
        import cupy as np
        from cupyx.scipy import special

        gkk = n2c(gkk)
        r = n2c(r)
        rab = n2c(rab)
        vloc = n2c(vloc)
        rho = n2c(rho)
        zp = n2c(zp)
    else:
        import numpy as np
        from scipy import special

    vlocg = np.zeros(ngl)
    rhog = np.zeros(ngl)

    # calculate vlocg
    fac = zp * e2
    if gkk[0] < 1e-8:
        aux = r * (r * vloc + fac)
        # -1表示维数待定（= 总元素个数 / 其他维度元素个数）
        aux = aux.reshape(-1, 1)
        vlocg[0] = simpson(n, aux, rab)
        igl0 = 1
    else:
        igl0 = 0

    aux1 = r * vloc + fac * e2 * special.erf(r)

    len0 = ngl - igl0
    gx = np.sqrt(gkk[igl0:ngl]).reshape(len0, 1)
    rT = r.reshape(1, n)

    if not kss.MANUAL_CUPY_FREE:
        aux = (
            np.tile(aux1, (len0, 1))
            * np.sin(np.dot(gx, rT))
            / np.tile(gx, (1, n))
        )
        vlcp = simpson(n, aux, rab, 2)
        del aux
    else:
        max_block_size = int(kss.min_gpu_memory / 8 / r.shape[0] / 2)
        nblock = int((len0 // max_block_size) + 1)
        block_index_list = [0] * nblock
        vlcp = np.zeros(len0)
        for i in range(nblock - 1):
            block_index_list[i] = np.arange(
                i * max_block_size, (i + 1) * max_block_size
            )
        block_index_list[-1] = np.arange((nblock - 1) * max_block_size, len0)
        for i in range(nblock):
            block_gx = gx[block_index_list[i]]
            aux_block = np.dot(block_gx, rT)
            np.sin(aux_block, out=aux_block)
            aux_block *= aux1
            aux_block /= block_gx
            vlcp[block_index_list[i]] = simpson(n, aux_block, rab, 2)
            del aux_block
            cupy_free_all_blocks()

    vlocg[igl0:ngl] = (
        vlcp[0:len0] - fac * np.exp(-gkk[igl0:ngl] / 4) / gkk[igl0:ngl]
    )

    # calculate rhog
    if gkk[0] < 1e-8:
        aux = rho.copy()
        aux = aux.reshape(-1, 1)
        rhog[0] = simpson(n, aux, rab)
        igl0 = 1
    else:
        igl0 = 0

    if not kss.MANUAL_CUPY_FREE:
        aux = np.tile(rho, (len0, 1)) * np.sin(np.dot(gx, rT)) / np.dot(gx, rT)
        aux[:, r < 1e-8] = np.tile(rho[r < 1e-8], (len0, 1))
        rhog[igl0:ngl] = simpson(n, aux, rab, 2)
        del aux
    else:
        for i in range(nblock):
            block_gx = gx[block_index_list[i]]
            aux_block = np.dot(block_gx, rT)
            np.sin(aux_block, out=aux_block)
            aux_block *= rho
            aux_block /= np.dot(block_gx, rT)
            aux_block[:, r < 1e-8] = np.tile(
                rho[r < 1e-8], (block_gx.shape[0], 1)
            )
            rhog[block_index_list[i] + 1] = simpson(n, aux_block, rab, 2)
            del aux_block

    return vlocg, rhog


def vnl2g(pp, ecut):
    """
    VNL2G converts non-local pseudo potential at irregular radial grid in
    real-space to uniform radial grid in G-space.

    tab, D = vnl2g(pp, ecut) calculate the Fourier transform of the
    non-local pseudo potential to G-space at uniform radial grid in the
    G-space. The input of this function is the pseudo potential and energy
    cut. And the function returns the Vnl at G-space in tab and the
    corresponding middle matrix D. The detailed implementation of the
    Fourier transform are detailed in the documents.
    """

    if kss.ISCUPY:
        import cupy as np

    else:
        import numpy as np

    dq = 0.01  # gap for interpolation
    nqxq = int(np.round(np.sqrt(ecut * 2 * meDef()) / dq + 4))

    lll = pp.nonloc["lll"].flatten().astype(int)

    nb = pp.nonloc["nbeta"]

    tab = np.zeros((nqxq, nb))

    if nb == 0:
        D = np.zeros((0, 1))
        return tab, D

    beta = pp.nonloc["beta"]

    cutoff_radius_index = pp.nonloc["cutoff_radius_index"]
    hbeta = int(min([np.max(cutoff_radius_index), len(pp.r)]))

    r = pp.r.A.flatten()
    r = r[:hbeta]

    rab = pp.rab.A.flatten()
    rab = rab[:hbeta]

    if kss.ISCUPY:
        r = n2c(r)
        rab = n2c(rab)

    nproj = pp.info["number_of_proj"]

    sD = pp.nonloc["dij"].reshape(nproj, nproj)

    len1 = len(lll)

    totall = np.sum(2 * lll + 1)

    for it in range(nb):
        z = np.dot(
            (r * dq).reshape(hbeta, 1), (np.arange(nqxq)).reshape(1, nqxq)
        )

        aux = bessel(lll[it], z)
        aux *= np.tile(beta[0:hbeta, it], (nqxq, 1)).T
        aux *= np.tile(r, (nqxq, 1)).T

        tab[:, it] = simpson(hbeta, aux, rab)

    D = np.zeros((totall, totall))
    iidx = -1
    for iit in range(len1):
        ill = lll[iit]
        for iitm in range(-ill, ill + 1):
            iidx = iidx + 1
            jidx = -1
            for jit in range(len1):
                jll = lll[jit]
                for jitm in range(-jll, jll + 1):
                    jidx = jidx + 1
                    if ill == jll and iitm == jitm:
                        D[iidx, jidx] = sD[iit, jit]

    return tab, D


def getvloc(mol):
    """
    GETVLOC returns the local pseudo potential of the molecule.

    vion, rho = getvloc(mol) calculate the local pseudo potential of the
    molecule based on the local pseudo potential of each atom in the
    molecule in G-space. And return the corresponding atomic charge
    density as well.
    """

    from settings import kss

    if kss.ISCUPY:
        import cupy as np
    else:
        import numpy as np

    n1 = mol.n1
    n2 = mol.n2
    n3 = mol.n3
    vol = mol.vol
    atoms = mol.atoms

    if atoms is None:
        return

    xyzlist = mol.xyzlist
    ntypes = mol.ntypes
    alist = mol.alist

    vloc3dg = np.zeros((n1 * n2 * n3), dtype=np.complex128)
    rho3dg = np.zeros((n1 * n2 * n3), dtype=np.complex128)

    ppvar = mol.ppvar
    vlocg = ppvar.vlocg
    rhog = ppvar.rhog

    grid2 = mol.gridrho
    inz = grid2.idxnz
    gkx2 = grid2.gkx
    gky2 = grid2.gky
    gkz2 = grid2.gkz

    # vectorize the original for i = 1:nnz loop
    for itype in range(ntypes):
        xyzmat = xyzlist[alist == itype, :]
        xyzmat = xyzmat.T
        array = np.vstack((gkx2, gky2, gkz2))
        if array.shape[1] != 3:
            array = array.T
        if kss.ISCUPY:
            xyzmat = n2c(xyzmat)

        phmat = np.dot(array, xyzmat)

        if kss.MANUAL_CUPY_FREE:
            phmat_complex = -1j * phmat
            del phmat
            del array
            cupy_free_all_blocks()
            np.exp(phmat_complex, out=phmat_complex)
            ccvec = np.sum(phmat_complex, 1)
            del phmat_complex
            cupy_free_all_blocks()
        else:
            ccvec = np.sum(np.exp(-1j * phmat), 1)

        vloc3dg[inz] = vloc3dg[inz] + vlocg[:, itype] * ccvec
        rho3dg[inz] = rho3dg[inz] + rhog[:, itype] * ccvec

    vloc3dg = vloc3dg.reshape((n1, n2, n3), order="f")
    rho3dg = rho3dg.reshape((n1, n2, n3), order="f")

    vion = np.real(ifft3(vloc3dg) * (n1 * n2 * n3)) * (4 / vol * math.pi)
    rho = np.real(ifft3(rho3dg) * (n1 * n2 * n3)) / vol

    if kss.MANUAL_CUPY_FREE:
        del ccvec
        del vloc3dg
        del rho3dg
        cupy_free_all_blocks()

    return vion, rho


def getvnl(mol, kpts=None):
    """
    GETVNL returns the non-local pseudo potential of the molecule.

    [vnlmat,vnlsign] = GETVNL(mol) calculate the non-local pseudo
    potential of the molecule based on the non-local pseudo potential of
    each atom in the molecule in G-space.
    """

    from settings import kss

    if kss.ISCUPY:
        import cupy as np

        xyzlist = mol.xyzlist
        alist = mol.alist
        xyzlist = n2c(xyzlist)
        alist = n2c(alist)
    else:
        import numpy as np

        xyzlist = mol.xyzlist
        alist = mol.alist

    ntypes = mol.ntypes
    na = mol.natom
    vol = mol.vol
    dq = 0.01

    if kpts is None:
        kpts = np.zeros(3)  # !不能定义成向量；kpts = np.zeros((1,3))

    ppvar = mol.ppvar

    grid = mol.gridwfc
    ng = grid.ng
    gkx = grid.gkx + kpts[0]
    gky = grid.gky + kpts[1]
    gkz = grid.gkz + kpts[2]
    kkxyz = np.vstack((gkx, gky, gkz)).T
    gkk = np.sum(kkxyz * kkxyz, axis=1)
    gk = np.sqrt(gkk)

    phmat = np.dot(kkxyz, xyzlist.T)
    sk = np.exp(1j * phmat)
    vnlcell = [0] * na
    vnlD = [0] * na

    lll = ppvar.lll
    plll_list = []
    for i in range(len(lll)):
        plll_list.extend(lll[i])
    maxl = np.max(np.array(plll_list))
    ylmrtable = ylmr(x=gkx, y=gky, z=gkz, maxl=maxl)

    # atypes should list all types ordered by atomic numbers
    for itype in range(ntypes):
        nbeta = (ppvar.vnltab[itype]).shape[1]
        if nbeta == 0:
            index = np.where(alist == itype)[0]

            if kss.ISCUPY:
                index = index.get()

            for ita in index:
                vnlcell[ita] = np.zeros((ng, 0))
                vnlD[ita] = []

        totall = 0
        for it in range(len(lll[itype])):
            ll = lll[itype][it]
            totall = totall + 2 * ll + 1

        vkb1 = np.zeros((ng, totall), dtype=complex)
        tab = ppvar.vnltab[itype]

        # 一维数组要 reshape 成向量才能复制
        if kss.isopensource:
            px = np.tile(
                (gk / dq - np.round(gk / dq)).reshape((-1, 1)), (1, nbeta)
            )
        else:
            px = np.tile(
                (gk / dq - np.floor(gk / dq)).reshape((-1, 1)), (1, nbeta)
            )
        ux = 1 - px
        vx = 2 - px
        wx = 3 - px
        if kss.isopensource:
            it0 = (np.round(gk / dq)).astype(int)
        else:
            it0 = (np.floor(gk / dq)).astype(int)
        it1 = it0 + 1
        it2 = it0 + 2
        it3 = it0 + 3
        # *** IndexError: arrays used as indices must be of integer (or boolean) type
        vq = (
            tab[it0, :].reshape(px.shape) * ux * vx * wx / 6
            + tab[it1, :].reshape(px.shape) * px * vx * wx / 2
            - tab[it2, :].reshape(px.shape) * px * ux * wx / 2
            + tab[it3, :].reshape(px.shape) * px * ux * vx / 6
        )
        offll = 0
        for it in range(len(lll[itype])):
            ll = lll[itype][it]
            idx = offll + np.arange(2 * ll + 1)
            tidx = ll**2 + np.arange(2 * ll + 1)
            vkb1[:, idx] = (
                ((-1j) ** ll)
                * ylmrtable[:, tidx]
                * np.tile(vq[:, it].reshape(-1, 1), (1, 2 * ll + 1))
            )
            offll = offll + 2 * ll + 1

        index = np.nonzero(alist == itype)[0]
        for ita in index:
            vnlcell[int(ita)] = (
                np.tile(sk[:, ita].reshape((-1, 1)).conj(), (1, totall))
            ) * vkb1

        D = ppvar.vnlD[itype]
        for ita in index:
            vnlD[int(ita)] = D * (4 * np.pi) ** 2 / vol

    len0 = 0
    for it in range(na):
        len0 = len0 + vnlcell[it].shape[1]

    vnlmat = np.zeros((ng, len0), dtype=np.complex128)
    vnlsign = np.zeros(len0)
    offset = 0

    for it in range(na):
        idx = offset + np.arange(vnlcell[it].shape[1])

        # ! 不能使用eig，需要使用eigh
        if idx.shape[0] != 0:
            D, V = np.linalg.eigh(vnlD[it])
            vnlmat[:, idx] = np.dot(vnlcell[it], V)
            vnlsign[idx] = D
            offset = offset + vnlcell[it].shape[1]

    return vnlmat, vnlsign


def getvnlsize(mol):
    """
    GETVNLSIZE returns the size of non-local pseudo potential.
    siz, offset = getvnlsize(mol) returns the size of the non-local
    pseudo potential for each atom of the molecule.
    """

    ppvar = mol.ppvar
    alist = mol.alist
    ntypes = len(mol.atoms)
    na = len(alist)

    siz = np.zeros([na, 1])
    for itype in range(ntypes):
        totall = 0
        for it in range(len(ppvar.lll[itype])):
            ll = ppvar.lll[itype][it]
            totall = totall + 2 * ll + 1
        index = np.where(alist == itype)
        for ita in index[0]:
            siz[ita] = totall

    siz = siz.flatten()

    offset = np.cumsum(siz)
    offset = offset[0:-1]
    offset = np.insert(offset, 0, 0)

    return siz, offset


def getvnllist(cry):
    """
    calculates the non-local pseudo potential for each k-points.
    """

    nkpts = cry.nkpts
    vnlmat_list = [None] * nkpts
    vnlsign_list = [None] * nkpts

    for ik in range(nkpts):
        vnlmat_list[ik], vnlsign_list[ik] = getvnl(cry, kpts=cry.kpts[ik, :])

    return vnlmat_list, vnlsign_list
