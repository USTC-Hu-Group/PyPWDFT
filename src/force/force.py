# -*- coding: utf-8 -*-
"""
Created on Thu Nov 16 18:24:42 2023

@author: Jun Gao
"""

import numpy as np
from src.util.constants import e2Def
from src.util.tools import array_reshape, c2n, flatten
from src.util.pypwdft_math import fft3
from src.pp.pseudopotential import getvnlsize
from settings import kss


def getFtot(mol, H, X, rho):
    """
    compute force of nucleus in a dynamic molecule as the gradient
    of Hamiltonian to find a steady state of the molecule.
    """

    if hasattr(mol, "Fewald"):
        Fewald = mol.Fewald
    else:
        Fewald = getFewald(mol)

    Floc = getFloc(mol, rho)
    Fnl = getFnl(mol, H, X)
    Fscc = getFscc(mol, H.dv)
    Ftot = Fewald + Floc + Fnl + Fscc

    if hasattr(mol, "Fewald"):
        del mol.Fewald

    # impose total force = 0
    na = mol.natom
    total_force = np.sum(Ftot, 0)
    Ftot = Ftot - np.tile(total_force, (na, 1)) / na

    return Ftot


def getFewald(mol):
    # TODO(Jun Gao): 这部分应该在计算 Eewald 时候一并计算 减少重复计算

    from settings import kss

    if kss.ISCUPY:
        import cupy as np
        from cupyx.scipy import special
    else:
        import numpy as np
        from scipy import special

    # the ewald contribution to the force, very small usually
    nel = mol.nel
    alist = mol.alist
    atoms = mol.atoms
    xyzlist = mol.xyzlist
    na = mol.natom
    e2 = e2Def()
    ecut2 = mol.ecutrho

    grid2 = mol.gridrho
    gkk = grid2.gkk
    gkx = grid2.gkx
    gky = grid2.gky
    gkz = grid2.gkz

    alpha = 1.1
    upperbound = 1
    while upperbound > 1e-6:
        alpha -= 0.1
        upperbound = (
            e2
            * (nel**2)
            * np.sqrt(alpha / np.pi)
            * (special.erfc(np.sqrt(ecut2 / 2 / alpha)))
        )

    if np.abs(gkk[0]) <= 1e-8:
        idxg = np.arange(1, len(gkk))
    else:
        idxg = np.arange(0, len(gkk))

    array = np.stack((gkx[idxg], gky[idxg], gkz[idxg]), axis=1)
    strf = np.exp(-1j * np.dot(array, xyzlist.conj().T))

    arrayfun = np.array(
        [int(mol.ppvar.venums[0][alist[i]]) for i in range(mol.natom)]
    )

    aux = (
        np.sum(
            np.dot(
                strf.conj(),
                np.diag(arrayfun),
            ),
            axis=1,
        )
        * np.exp(-gkk[idxg] / alpha / 4)
        / gkk[idxg]
    )

    Fewald = np.zeros((na, 3))
    for it in range(na):
        arg = np.dot(array, xyzlist[it, :].conj().T)
        sumnb = np.cos(arg) * np.imag(aux) - np.sin(arg) * np.real(aux)
        factor = -atoms[alist[it]].venum * e2 * 4 * np.pi / mol.vol
        Fewald[it, 0] = factor * np.dot(gkx[idxg], sumnb)
        Fewald[it, 1] = factor * np.dot(gky[idxg], sumnb)
        Fewald[it, 2] = factor * np.dot(gkz[idxg], sumnb)

    if np.abs(gkk[0]) > 1e-8:
        return Fewald

    rmax = float(5 / np.sqrt(alpha))

    bg, at, IJK, n1, n2, n3 = meshgrid_IJK(mol, rmax)

    if kss.ISCUPY:
        xyzlist = c2n(xyzlist)

    for i in range(na * na):
        iti = i // na
        itj = i % na
        if iti != itj:
            iscalculate, r2, r = rgen(
                xyzlist, rmax, iti, itj, bg, at, IJK, n1, n2, n3
            )
            if iscalculate:
                if kss.ISCUPY:
                    # r2 = n2c(r2)
                    import numpy as np
                    from scipy import special
                rr = np.sqrt(r2)
                factor = np.multiply(
                    atoms[alist[iti]].venum
                    * atoms[alist[itj]].venum
                    * e2
                    / np.multiply(rr, rr),
                    (
                        special.erfc(np.sqrt(alpha) * rr) / rr
                        + np.sqrt(8 * alpha / 2 / np.pi)
                        * np.exp(-alpha * np.multiply(rr, rr))
                    ),
                )
                Fewald[iti, 0] = Fewald[iti, 0] - np.dot(
                    r[:, 0].conj().T, factor
                )
                Fewald[iti, 1] = Fewald[iti, 1] - np.dot(
                    r[:, 1].conj().T, factor
                )
                Fewald[iti, 2] = Fewald[iti, 2] - np.dot(
                    r[:, 2].conj().T, factor
                )

    return Fewald


def meshgrid_IJK(mol, rmax):
    """
    getFewald built-in function
    """

    # 该函数强制用 NumPy 在 CPU 端计算，因为有太多的循环求解，不适合用 CuPy 进行计算
    import numpy as np

    at = mol.supercell
    bg = np.linalg.inv(at)
    n1 = np.floor(np.linalg.norm(bg[:, 0] * rmax)) + 2
    n2 = np.floor(np.linalg.norm(bg[:, 1] * rmax)) + 2
    n3 = np.floor(np.linalg.norm(bg[:, 2] * rmax)) + 2

    I, J, K = np.meshgrid(
        np.arange(-n1, n1 + 1),
        np.arange(-n2, n2 + 1),
        np.arange(-n3, n3 + 1),
        indexing="ij",
    )

    pregkx = I.flatten(order="f")
    pregky = J.flatten(order="f")
    pregkz = K.flatten(order="f")

    IJK = np.vstack((pregkx, pregky, pregkz)).T

    return bg, at, IJK, n1, n2, n3


def rgen(xyzlist, rmax, iti, itj, bg, at, IJK, n1, n2, n3):
    """
    getFewald built-in function
    """

    # 该函数强制用 NumPy 在 CPU 端计算，因为有太多的循环求解，不适合用 CuPy 进行计算
    import numpy as np

    dxyz = xyzlist[iti, :] - xyzlist[itj, :]
    # TODO(Jun Gao): 检查是否需要转置 dxyz @ bg / dxyz @ bg.T 以及 Eewald 和 Fewald 实现是否有区别
    ds = np.dot(dxyz, bg)
    ds = ds - np.round(ds)
    dxyz = np.dot(ds, at)

    r = np.dot(IJK, at) - np.tile(
        dxyz, (int((2 * n1 + 1) * (2 * n2 + 1) * (2 * n3 + 1)), 1)
    )

    r2 = np.sum((r**2), 1)
    idx = (r2 <= rmax**2) & (r2 > 1e-10)
    r = r[idx, :]
    if r.shape[0] != 0:
        r2 = r2[idx]
        return 1, r2, r
    else:
        return 0, None, r


def getFloc(mol, rho):
    """
    the local potential contribution to force, which is determined only by
    total electron density
    """

    if kss.ISCUPY:
        import cupy as np
    else:
        import numpy as np

    alist = mol.alist
    xyzlist = mol.xyzlist
    na = sum(mol.natoms)
    vol = mol.vol

    grid2 = mol.gridrho
    gkx = grid2.gkx
    gky = grid2.gky
    gkz = grid2.gkz
    idxnz = grid2.idxnz

    rhog = fft3(rho) / (mol.n1 * mol.n2 * mol.n3)

    rhog = flatten(rhog)[idxnz]

    Floc = np.zeros((na, 3))
    for it in range(na):
        ia = alist[it]
        arg = np.dot(
            np.stack((gkx, gky, gkz), axis=1), xyzlist[it, :].conj().T
        )
        vlocg = mol.ppvar.vlocg[:, ia] * 4 / vol * np.pi
        argrhog = np.multiply(np.sin(arg), np.real(rhog)) + np.multiply(
            np.cos(arg), np.imag(rhog)
        )
        Temp = np.multiply(vlocg, argrhog)
        Floc[it, 0] = np.sum(np.multiply(gkx, Temp))
        Floc[it, 1] = np.sum(np.multiply(gky, Temp))
        Floc[it, 2] = np.sum(np.multiply(gkz, Temp))

    Floc = Floc * vol

    return Floc


def getFnl(mol, H, X):
    """
    the nonlocal potential contribution to forces
    """

    if kss.ISCUPY:
        import cupy as np
    else:
        import numpy as np

    # ----------------------------------------------------------------
    def getFnlsingle(bec, sig, X):

        if kss.MANUAL_CUPY_FREE:
            np.conj(bec, out=bec)
            bec0 = bec.T
        else:
            bec0 = bec.conj().T

        X.psi = np.dot(X.psi, np.diag(X.occ.flatten()))

        becX = np.dot(bec0, X.psi)

        dbecX = np.dot(bec0, np.multiply((1.0j * gkx)[:, np.newaxis], X.psi))
        dbecXbecX = np.real(np.multiply(becX, dbecX.conj()))
        Fx = -4 * np.sum(np.multiply(sig[:, np.newaxis], dbecXbecX), axis=1)

        dbecX = np.dot(bec0, np.multiply((1.0j * gky)[:, np.newaxis], X.psi))
        dbecXbecX = np.real(np.multiply(becX, dbecX.conj()))
        Fy = -4 * np.sum(np.multiply(sig[:, np.newaxis], dbecXbecX), axis=1)

        dbecX = np.dot(bec0, np.multiply((1.0j * gkz)[:, np.newaxis], X.psi))
        dbecXbecX = np.real(np.multiply(becX, dbecX.conj()))
        Fz = -4 * np.sum(np.multiply(sig[:, np.newaxis], dbecXbecX), axis=1)

        Fnlsingle = np.zeros([na, 3])

        if kss.MANUAL_CUPY_FREE:
            np.conj(bec, out=bec)
            del bec0

        for ia in range(na):
            if int(llsiz[ia]) == 0:
                Fnlsingle[ia, 0] = 0
                Fnlsingle[ia, 1] = 0
                Fnlsingle[ia, 2] = 0
            else:
                array_llsiz = np.array(range(int(llsiz[ia])))
                index = int(lloffset[ia]) + array_llsiz
                Fnlsingle[ia, 0] = np.sum(Fx[index])
                Fnlsingle[ia, 1] = np.sum(Fy[index])
                Fnlsingle[ia, 2] = np.sum(Fz[index])
        return Fnlsingle

    # ----------------------------------------------------------------

    na = mol.natom

    grid = mol.gridwfc
    gkx = grid.gkx
    gky = grid.gky
    gkz = grid.gkz

    llsiz, lloffset = getvnlsize(mol)

    if mol.label == "Crystal":
        nkpts = mol.nkpts
        Fnl = np.zeros((na, 3))
        for ik in range(nkpts):
            Fnl = Fnl + mol.wks[ik] * getFnlsingle(
                H.vnlmatcell[ik], H.vnlsigncell[ik], X[ik]
            )
    else:
        Fnl = getFnlsingle(H.vnlmat, H.vnlsign, X)

    return Fnl


def getFscc(mol, dv):
    """
    Force correction term owing to the difference of density in
    last two scf iterations, dv = v(out) - v(in)
    """

    if kss.ISCUPY:
        import cupy as np
    else:
        import numpy as np

    alist = mol.alist
    atoms = mol.atoms
    ntypes = len(atoms)
    mol.alat = 10
    xyzlist = mol.xyzlist / mol.alat
    na = mol.natom

    grid2 = mol.gridrho
    gkx = grid2.gkx
    gky = grid2.gky
    gkz = grid2.gkz
    gkk = grid2.gkk

    if abs(gkk[0]) <= 1e-8:
        idxg = np.arange(1, len(gkk))
    else:
        idxg = np.arange(0, len(gkk))

    if mol.nspin == 1:
        psic = dv

    psicg = fft3(psic) / (mol.n1 * mol.n2 * mol.n3)

    psicg = flatten(psicg)[grid2.idxnz]

    Fscc = np.zeros((na, 3))

    g = np.stack((gkx[idxg], gky[idxg], gkz[idxg]), axis=1)

    for itype in range(ntypes):
        rhog = mol.ppvar.rhog[:, itype : itype + 1]
        for ia in range(na):
            if alist[ia] == itype:
                arg = mol.alat * np.dot(g, xyzlist[ia : ia + 1, :].conj().T)
                Fscc[ia, :] = np.sum(
                    np.tile(
                        rhog[idxg]
                        * (np.sin(arg) + 1.0j * (np.cos(arg)))
                        * array_reshape(psicg[idxg], "1dto2d").conj(),
                        (1, 3),
                    )
                    * g,
                    0,
                ).real

    return Fscc
