# -*- coding: utf-8 -*-
"""
Created on Sat May 27 17:39:44 2023

@author: Jun Gao
"""

import numpy as np
from src.util.tools import c2n, n2c, array_reshape, cupy_free_all_blocks
from src.util.pypwdft_math import sumel
from src.util.constants import e2Def, meDef, EPS
from src.base.wavefun import sum_w, conj_w, copy_w
from settings import kss


def getEewald(mol, calculate_forces):
    from settings import kss

    if kss.ISCUPY:
        import cupy as np
        from cupyx.scipy import special
    else:
        import numpy as np
        from scipy import special

    nel = mol.nel
    alist = mol.alist
    atoms = mol.atoms
    xyzlist = mol.xyzlist
    na = np.sum(mol.natoms)
    ecut2 = mol.ecutrho
    e2 = e2Def()

    grid2 = mol.gridrho
    gkk = grid2.gkk
    gkx = grid2.gkx
    gky = grid2.gky
    gkz = grid2.gkz

    alpha = 2.9
    upperbound = 1
    while upperbound > 1e-7:
        alpha -= 0.1
        upperbound = (
            2
            * nel**2
            * np.sqrt(alpha / np.pi)
            * special.erfc(np.sqrt(ecut2 * 2 * meDef() / 4 / alpha))
        )

    # sum in G-space
    if np.abs(gkk[0]) <= 1e-8:
        idxg = np.arange(1, len(gkk))
        Eewaldg = -(nel**2) / alpha / 4
    else:
        idxg = np.arange(len(gkk))
        Eewaldg = 0

    array = np.stack((gkx[idxg], gky[idxg], gkz[idxg]), axis=1)

    if kss.MANUAL_CUPY_FREE:
        strf_real = np.dot(array, xyzlist.conj().T)
        strf = -1j * strf_real
        del strf_real
        cupy_free_all_blocks()
        np.exp(strf, out=strf)
    else:
        strf = np.exp(-1j * np.dot(array, xyzlist.conj().T))

    arrayfun = np.array(
        [int(mol.ppvar.venums[0][alist[i]]) for i in range(mol.natom)]
    )

    if kss.MANUAL_CUPY_FREE:
        np.conj(strf, out=strf)
        # Multiplying a matrix by a diagonal matrix on the right can be transformed
        # into element-wise multiplication, thus avoiding additional memory allocation.
        strf *= arrayfun
        strf_sum = np.sum(strf, axis=1)
        del strf
        cupy_free_all_blocks()
        coef = np.exp(-gkk[idxg] / alpha / 4) / gkk[idxg]
        aux = (np.abs(strf_sum)) ** 2 * coef
        if calculate_forces:
            aux_force = strf_sum * coef
    else:
        aux = (
            (np.abs(np.sum(np.dot(strf.conj(), np.diag(arrayfun)), axis=1)))
            ** 2
            * np.exp(-gkk[idxg] / alpha / 4)
            / gkk[idxg]
        )

        if calculate_forces:
            aux_force = (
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

    if calculate_forces:
        Fewald = np.zeros((na, 3))
        for it in range(na):
            arg = np.dot(array, xyzlist[it, :].conj().T)
            sumnb = np.cos(arg) * np.imag(aux_force) - np.sin(arg) * np.real(
                aux_force
            )
            factor = -atoms[alist[it]].venum * e2 * 4 * np.pi / mol.vol
            Fewald[it, 0] = factor * np.dot(gkx[idxg], sumnb)
            Fewald[it, 1] = factor * np.dot(gky[idxg], sumnb)
            Fewald[it, 2] = factor * np.dot(gkz[idxg], sumnb)

    del array

    Eewaldg = (Eewaldg + np.sum(aux)) * 2 * np.pi / mol.vol

    if np.abs(gkk[0]) <= 1e-8:
        Eewaldg = Eewaldg - np.sqrt(1 / np.pi * alpha) * np.sum(
            np.array(arrayfun) ** 2
        )

    # sum in R-space
    Eewaldr = 0
    rmax = float(4 / np.sqrt(alpha))

    bg, at, IJK, n123 = meshgrid_IJK(mol, rmax)

    if kss.ISCUPY:
        xyzlist = c2n(xyzlist)

    for i in range(na * na):
        iti = i // na
        itj = i % na
        iscalculate, r2, r = rgen(xyzlist, rmax, iti, itj, bg, at, IJK, n123)
        if iscalculate:
            if kss.ISCUPY:
                import numpy as np
                from scipy import special

            # 经过测试 此处循环还是用 CPU 更快
            rr = np.sqrt(r2)
            Eewaldr = Eewaldr + atoms[alist[iti]].venum * atoms[
                alist[itj]
            ].venum * np.sum(special.erfc(np.sqrt(alpha) * rr) / rr)

            if calculate_forces:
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

    if calculate_forces:
        mol.Fewald = Fewald

    Eewald = e2 * (Eewaldg + Eewaldr / 2)

    return Eewald


def meshgrid_IJK(mol, rmax):
    """
    getEewald built-in function
    """

    from settings import kss
    import numpy as np

    at = mol.supercell
    bg = np.linalg.inv(at)

    if kss.isopensource:
        n1 = 2 * np.floor(np.linalg.norm(bg[:, 0] * rmax)) + 2
        n2 = 2 * np.floor(np.linalg.norm(bg[:, 1] * rmax)) + 2
        n3 = 2 * np.floor(np.linalg.norm(bg[:, 2] * rmax)) + 2
    else:
        n1 = 2 * np.floor(np.linalg.norm(bg[:, 0] * rmax)) + 5
        n2 = 2 * np.floor(np.linalg.norm(bg[:, 1] * rmax)) + 5
        n3 = 2 * np.floor(np.linalg.norm(bg[:, 2] * rmax)) + 5

    I, J, K = np.meshgrid(
        np.arange(n1) - (np.where(np.arange(n1) > n1 / 2, 1, 0)) * n1,
        np.arange(n2) - (np.where(np.arange(n2) > n2 / 2, 1, 0)) * n2,
        np.arange(n3) - (np.where(np.arange(n3) > n3 / 2, 1, 0)) * n3,
        indexing="ij",
    )

    pregkx = I.flatten(order="f")
    pregky = J.flatten(order="f")
    pregkz = K.flatten(order="f")

    IJK = np.vstack((pregkx, pregky, pregkz)).T

    n123 = int(n1 * n2 * n3)

    return bg, at, IJK, n123


def rgen(xyzlist, rmax, iti, itj, bg, at, IJK, n123):
    """
    getEewald built-in function
    """

    from settings import kss
    import numpy as np

    dxyz = xyzlist[iti, :] - xyzlist[itj, :]
    # TODO(Jun Gao): 检查是否需要转置 dxyz @ bg / dxyz @ bg.T r = np.dot(IJK, at) - dxyz / r = np.dot(IJK, at.T) - dxyz以及 Eewald 和 Fewald 实现是否有区别
    ds = np.dot(dxyz, bg)
    ds = ds - np.round(ds)
    dxyz = np.dot(ds, at)

    if kss.isopensource:
        r = np.dot(IJK, at) - np.tile(dxyz, (n123, 1))
    else:
        r = np.dot(IJK, at) - dxyz

    r2 = np.sum((r**2), 1)
    idx = (r2 <= rmax**2) & (r2 > 1e-10)
    r = r[idx, :]
    if r.shape[0] != 0:
        r2 = r2[idx]
        return 1, r2, r
    else:
        return 0, None, r


def getEalphat(mol):
    """
    Calculate the Ealpha energy
    """

    if kss.ISCUPY:
        import cupy as np

        natoms = n2c(mol.natoms)
    else:
        import numpy as np

        natoms = mol.natoms

    vol = mol.vol
    ntypes = mol.ntypes

    ealpha = np.zeros((1, ntypes))

    Ealphat = np.sum(ealpha * natoms)
    Ealphat = Ealphat * mol.nel / vol

    return Ealphat


def getEcoul(mol, rho, vhart):
    """
    Compute the Coulomb potential energy induced by vhart

    Parameters
    ----------
    mol : Molecule
        a Molecule object.
    rho : array_like
        input charge density.
    vhart : array_like
        Hartee (Coulomb) potential.

    Returns
    -------
    Ecoul : float
        Coulomb potential energy induced by vhart.

    """

    if kss.ISCUPY:
        import cupy as np
    else:
        import numpy as np

    hhh = mol.vol / mol.n1 / mol.n2 / mol.n3

    if mol.nspin == 1:
        arho = np.abs(rho)

    Ecoul = sumel(arho * vhart) / 2
    Ecoul = Ecoul.real * hhh

    return Ecoul


def getEcor(mol, rho, vtot, vion, vext):
    """
    Computes an energy correction term.

    Parameters
    ----------
    mol : Molecule
        a Molecule object.
    rho : array_like
        input charge density.
    vtot : array_like
        total local potential.
    vion : array_like
        local ionic potential.
    vext : array_like
        external potential.

    Returns
    -------
    Ecor : float
        correction energy.

    """

    hhh = mol.vol / mol.n1 / mol.n2 / mol.n3
    Ecor = sumel((vion + vext - vtot) * rho)
    Ecor = Ecor.real * hhh

    return Ecor


def getExc(mol, rho, uxc2, uxcsr=None):
    """
    Compute the exchange correlation energy

    Parameters
    ----------
    mol : Molecule
        a Molecule object.
    rho : array_like
        input charge density.
    uxc2 : array_like
        exchange correlation potential.

    Returns
    -------
    Exc : float
        Exchange correlation energy.

    """

    if kss.ISCUPY:
        import cupy as np
    else:
        import numpy as np

    hhh = mol.vol / mol.n1 / mol.n2 / mol.n3

    if mol.nspin == 1:
        arho = np.abs(rho)

    if uxcsr is None:
        Exc = sumel(uxc2 * arho) * hhh
    else:
        Exc = sumel(uxc2 * arho - 0.25 * uxcsr) * hhh

    return Exc


def getExxgkk(mol):
    """
    Compute eigenvalues of the exact exchange operator

    Parameters
    ----------
    mol : Molecule
        a Molecule object.

    Returns
    -------
    exxgkk : array_like
        Eigenvalues of the exact change operator for solving Poisson equations.

    """

    if kss.ISCUPY:
        import cupy as np
    else:
        import numpy as np

    grid = mol.gridwfc

    # Hard-coded constants
    Mu = 0.106  # Screening Parameter
    epsDiv = 1e-8  # Divergence threshold

    # Gygi-Baldereschi regularization
    exxAlpha = 10 / (grid.ecut * 2)
    gkki = (
        np.exp(-exxAlpha * grid.gkk)
        / grid.gkk
        * (1 - np.exp(-grid.gkk / (4 * Mu**2)))
    )
    idx = grid.gkk < epsDiv
    gkki[idx] = 0
    exxDiv = 4 * np.pi * (np.sum(gkki) + 1 / (4 * Mu**2))
    nqq = 1e5
    dq = 5 / np.sqrt(exxAlpha) / nqq
    qt2 = ((np.arange(nqq + 1) + 0.5) * dq) ** 2
    aa = -np.sum(
        np.exp(-(exxAlpha + 1 / (4 * Mu**2)) * qt2)
    ) * dq * 2 / np.pi + 1 / np.sqrt(exxAlpha * np.pi)
    exxDiv = exxDiv - mol.vol * aa

    exxgkk = 4 * np.pi / grid.gkk * (1 - np.exp(-grid.gkk / (4 * Mu**2)))
    exxgkk[idx] = -exxDiv + np.pi / Mu**2

    return exxgkk


def getExxgkk_ecutrho(mol, options):
    """
    Compute eigenvalues of the exact exchange operator with mol.gridrho

    Parameters
    ----------
    mol : Molecule
        a Molecule object.
    options : Setksopt
        a PyPWDFT options class.

    Returns
    -------
    exxgkk : array_like
        Eigenvalues of the exact change operator for solving Poisson equations.

    """

    if kss.ISCUPY:
        import cupy as np
    else:
        import numpy as np

    if not hasattr(options, "exxcut"):
        options.exxcut = mol.ecutrho

    n1 = mol.n1
    n2 = mol.n2
    n3 = mol.n3
    n123 = n1 * n2 * n3

    grid = mol.gridrho

    exxgkk = np.zeros((n123, 1))
    exxgkk[grid.idxnz], options = getExxgkk_q(mol, options)

    return exxgkk


def getExxgkk_q(mol, options, q=None):
    """
    getExxgkk_ecutrho built-in function
    """

    if kss.ISCUPY:
        import cupy as np

        supercell = n2c(mol.supercell)
    else:
        import numpy as np

        supercell = mol.supercell

    grid = mol.gridrho

    eps = EPS()

    # Gygi-Baldereschi regularization
    Mu = 0.106
    # Screening Parameter
    epsDiv = 1e-8
    # Divergence threshold

    # TODO(Jun Gao): 此处需要补充多 k 点版本代码
    if hasattr(mol, "nqs"):
        nq = mol.nqs
    else:
        nq = np.array([1, 1, 1])

    if options.x_gamma_extrapolation:
        grid_factor = 8 / 7
    else:
        grid_factor = 1

    # Calculate the divergent G=0 term
    # Equivalent to the function "exx_divergence" in exx_base.f90 of QE
    if hasattr(options, "exxDiv"):
        exxDiv = options.exxDiv
    else:
        # Gygi-Baldereschi regularization
        exxAlpha = 10 / options.exxcut * 2
        rcell = np.linalg.inv(supercell).T * 2 * np.pi
        exxDiv = 0
        for iq0 in range(int(nq[0])):
            for iq1 in range(int(nq[1])):
                for iq2 in range(int(nq[2])):
                    qxyz = np.dot(
                        np.array(
                            [iq0 / nq[0], iq1 / nq[1], iq2 / nq[2]]
                        ).reshape((1, 3)),
                        rcell,
                    )
                    gkxyz = np.vstack((grid.gkx, grid.gky, grid.gkz)).T + qxyz
                    if options.x_gamma_extrapolation:
                        x = np.dot(gkxyz, (supercell.T * nq / np.pi / 4))
                        on_double_grid = (
                            np.sum(np.abs(x - np.round(x)), 1) < 3 * eps
                        )
                        del x
                    else:
                        on_double_grid = np.zeros(gkxyz.shape[0]) == 1

                    gkk = np.sum(gkxyz * gkxyz, 1)
                    gkki = (
                        np.exp(-exxAlpha * gkk)
                        / gkk
                        * (1 - np.exp(-gkk / (4 * Mu**2)))
                    )
                    idx = (gkk > epsDiv) & (~on_double_grid)
                    exxDiv += np.sum(gkki[idx]) * grid_factor

        if not options.x_gamma_extrapolation:
            exxDiv += 1 / (4 * Mu**2)

        exxDiv *= 4 * np.pi
        nqq = 1e5
        dq = 5 / np.sqrt(exxAlpha) / nqq
        qt2 = ((np.arange(1, nqq + 2).T - 0.5) * dq) ** 2
        aa = -np.sum(
            np.exp(-(exxAlpha + 1 / (4 * Mu**2)) * qt2)
        ) * dq * 2 / np.pi + 1 / np.sqrt(exxAlpha * np.pi)
        exxDiv += -mol.vol * aa * np.prod(nq)
        options.exxDiv = exxDiv

    if q is None:
        gkxyz = np.vstack((grid.gkx, grid.gky, grid.gkz)).T
        gkk = grid.gkk
    else:
        gkxyz = np.vstack((grid.gkx, grid.gky, grid.gkz)).T + q
        gkk = np.sum(gkxyz**2, 1)

    grid_factor_track = np.ones(gkk.shape)
    if options.x_gamma_extrapolation:
        x = np.dot(gkxyz, (supercell.T * nq / np.pi / 4))
        on_double_grid = np.sum(np.abs(x - np.round(x)), 1) < 3 * eps
        del x
        grid_factor_track[on_double_grid] = 0
        grid_factor_track[~on_double_grid] = grid_factor

    idx = gkk < epsDiv
    exxgkk = (
        4
        * np.pi
        / gkk
        * (1 - np.exp(-gkk / (4 * Mu**2)))
        * grid_factor_track
    )
    exxgkk[idx] = -exxDiv

    if not options.x_gamma_extrapolation:
        exxgkk[idx] += np.pi / (Mu**2)

    exxgkk = array_reshape(exxgkk, "1dto2d")

    return exxgkk, options


def getExx(X, Vexxf, mol):
    """
    calculates Exx energy.
    """

    x = copy_w(X)

    VexxPsi = Vexxf(x)
    Exx = np.real(np.sum(sum_w(conj_w(x) * VexxPsi * x.occ, 0)))

    return Exx


def getEntropy(ev, efermi, Tbeta, smear):
    """
    calculates entropy of the statues.
    """

    if kss.ISCUPY:
        import cupy as np
    else:
        import numpy as np

    eps = EPS()

    x = (efermi - ev) / Tbeta

    if Tbeta < eps:
        entropy = 0.0
    elif smear in ["fd", "fermi-dirac"]:
        # Fermi-Dirac smearing
        occ = 1 / (1 + np.exp(-x[np.abs(x) <= 36]))
        entropy = np.sum(occ * np.log(occ) + (1 - occ) * np.log(1 - occ))

    return entropy
