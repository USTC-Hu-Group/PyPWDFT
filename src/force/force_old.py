# -*- coding: utf-8 -*-
"""
Created on Sun Jun 25 23:10:46 2023

@author: Jun Gao, Yanren Chen
"""

"""
    开源版的受力求解
"""

import math
from src.util.constants import e2Def
from src.util.pypwdft_math import fft3
from src.pp.pseudopotential import getvnlsize
from settings import kss


def getFtot_old(mol, H, X, rho, int_cord=False):
    """
    compute force of nucleus in a dynamic molecule as the gradient
    of Hamiltonian to find a steady state of the molecule.
    """

    if kss.ISCUPY:
        import cupy as np
    else:
        import numpy as np

    Fewald = getFewald(mol)
    Floc = getFloc(mol, rho)
    Fnl = getFnl(mol, H, X)
    # compute force in Cartesian coordinate
    Ftot = Fewald + Floc + Fnl
    # natom=1 case do not need  to transform coordinate
    natoms = sum(mol.natoms)
    if natoms <= 1:
        return Ftot
    if int_cord is True:
        Ftott = Ftot.conj().T
        Ftott = np.ravel(Ftott, order="F")

        r = mol.xyzlist
        r1 = r[0, :]
        r2 = r[1, :]
        r3 = r[2, :]
        # derivitave conversion of natoms=2 case
        if natoms == 2:
            a2 = np.sqrt(
                np.dot(r[1, :] - r[0, :]), (r[1, :] - r[0, :]).conj().T
            )
            d = (r[0, :] - r[1, :]) / a2
            C = np.stack((d, -d), axis=1)
            fzcord = C.conj().T / Ftott
            Ftot = np.zeros([2, 3])
            Ftot[1, 0] = fzcord
            return Ftot
        # change xyzlist into interior coordinate, mostly can be omitted
        a2 = np.sqrt(np.dot(r[1, :] - r[0, :], (r[1, :] - r[0, :]).conj().T))
        a3 = np.dot(r[2, :] - r[0, :], (r[1, :] - r[0, :]).conj().T) / a2
        b3 = np.sqrt(
            np.dot(r[2, :] - r[0, :], (r[2, :] - r[0, :]).conj().T) - a3**2
        )
        if natoms >= 4:
            rr1 = np.matlib.repmat(r[0, :], natoms - 3, 1)
            a4 = np.dot((r[3:, :] - rr1), (r[1, :] - r[0, :]).conj().T) / a2
            b4 = (
                np.dot((r[3:, :] - rr1), (r[2, :] - r[0, :]).conj().T)
                - a3 * a4
            ) / b3
            c4 = (
                (
                    np.sqrt(
                        np.diag(
                            np.dot((r[3:, :] - rr1), (r[3:, :] - rr1).conj().T)
                        )
                        .conj()
                        .T
                        - np.multiply(a4, a4).conj().T
                        - np.multiply(b4, b4).conj().T
                    )
                )
                .conj()
                .T
            )
        # calculate the conversion matrix C =?z /?x, where z indicate the interior
        # coordinate and x indicate the Cartesian coordinate
        C = np.zeros([3 * natoms - 6, 3 * natoms])
        C[0, 0:6] = np.hstack(((r1 - r2) / a2, (r2 - r1) / a2))
        C[1, 0:9] = np.hstack(
            (
                (2 * r1 - r2 - r3) / a2
                - (np.dot(r3 - r1, (r2 - r1).conj().T)) / a2**3 * (r1 - r2),
                (r3 - r1) / a2 - a3 / a2**2 * (r2 - r1),
                (r2 - r1) / a2,
            )
        )
        C[2, 0:9] = np.hstack(
            (
                1 / b3 * ((r1 - r3) - a3 * C[1, 0:3]),
                -a3 * C[1, 3:6] / b3,
                ((r3 - r1) - a3 * C[1, 6:9]) / b3,
            )
        )
        if natoms >= 4:
            for i in range(4, natoms + 1):
                C[3 * i - 9, 0:3] = (
                    (r1 - r2) + (r1 - r[i - 1, :])
                ) / a2 - np.dot(
                    (r[i - 1, :] - r1), (r2 - r1).conj().T
                ) / a2**3 * (
                    r1 - r2
                )
                C[3 * i - 9, 3:6] = (r[i - 1, :] - r1) / a2 - np.dot(
                    (r[i - 1, :] - r1), (r2 - r1).conj().T
                ) / a2**3 * (r2 - r1)
                C[3 * i - 9, 3 * i - 3 : 3 * i] = (r2 - r1) / a2
                C[3 * i - 8, 0:3] = -(
                    np.dot(r3 - r1, (r[i - 1, :] - r1).conj().T)
                    - a3 * a4[i - 4]
                ) / b3**2 * C[2, 0:3] + 1 / b3 * (
                    (r1 - r3)
                    + (r1 - r[i - 1, :])
                    - a3 * C[3 * i - 9, 0:3]
                    - a4[i - 4] * C[1, 0:3]
                )
                C[3 * i - 8, 3:6] = -b4[i - 4] / b3 * C[2, 3:6] - 1 / b3 * (
                    a3 * C[3 * i - 9, 3:6] + a4[i - 4] * C[1, 3:6]
                )
                C[3 * i - 8, 6:9] = -b4[i - 4] / b3 * C[2, 6:9] + 1 / b3 * (
                    (r[i - 1, :] - r1) - a4[i - 4] * C[1, 6:9]
                )
                C[3 * i - 8, 3 * i - 3 : 3 * i] = (
                    1 / b3 * (r3 - r1 - a3 * C[3 * i - 9, 3 * i - 3 : 3 * i])
                )
                C[3 * i - 7, 0:3] = (
                    1
                    / c4[i - 4]
                    * (
                        r1
                        - r[i - 1, :]
                        - a4[i - 4] * C[3 * i - 9, 0:3]
                        - b4[i - 4] * C[3 * i - 8, 0:3]
                    )
                )
                C[3 * i - 7, 3:6] = (
                    -(
                        a4[i - 4] * C[3 * i - 9, 3:6]
                        + b4[i - 4] * C[3 * i - 8, 3:6]
                    )
                    / c4[i - 4]
                )
                C[3 * i - 7, 6:9] = -b4[i - 4] * C[3 * i - 8, 6:9] / c4[i - 4]
                C[3 * i - 7, 3 * i - 3 : 3 * i] = (
                    (r[i - 1, :] - r1)
                    - a4[i - 4] * C[3 * i - 9, 3 * i - 3 : 3 * i]
                    - b4[i - 4] * C[3 * i - 8, 3 * i - 3 : 3 * i]
                ) / c4[i - 4]
        # converte force Ftot into interior coordinate using C
        Ftott = np.linalg.pinv(C.conj().T).dot(Ftott)
        Ftemp = np.zeros([1, 3 * natoms])
        Ftemp[0][3] = Ftott[0]
        Ftemp[0][6] = Ftott[1]
        Ftemp[0][7] = Ftott[2]
        if natoms >= 4:
            Ftemp[0][9:] = Ftott[3:]

        Ftot = np.reshape(Ftemp, (3, natoms), order="F")
        Ftot = np.real(Ftot.conj().T)
    return Ftot


def getFewald(mol):
    if kss.ISCUPY:
        import cupy as np
    else:
        import numpy as np

    def rgen_force(dxyz, rmax):
        at = mol.supercell
        bg = np.linalg.inv(at)
        n1 = 2 * np.floor(np.linalg.norm(bg[:, 0]) * rmax) + 2
        n2 = 2 * np.floor(np.linalg.norm(bg[:, 1]) * rmax) + 2
        n3 = 2 * np.floor(np.linalg.norm(bg[:, 2]) * rmax) + 2

        ds = np.dot(dxyz, bg)
        ds = ds - np.round(ds)
        dxyz = np.dot(ds, at)

        I, J, K = np.meshgrid(
            [(i - n1 * (i > n1 / 2)) for i in range(int(n1))],
            [(i - n2 * (i > n2 / 2)) for i in range(int(n2))],
            [(i - n3 * (i > n3 / 2)) for i in range(int(n3))],
            indexing="ij",
        )
        r = np.dot(
            np.stack(
                (
                    np.ravel(I, order="F"),
                    np.ravel(J, order="F"),
                    np.ravel(K, order="F"),
                ),
                axis=1,
            ),
            at.conj().T,
        ) - np.matlib.repmat(dxyz, int(n1 * n2 * n3), 1)
        r2 = np.sum(np.multiply(r, r), axis=1)
        idx = np.array(
            [(value <= rmax**2 and value > 1e-10) for value in r2]
        )
        r = r[idx, :]
        r2 = r2[idx]
        return r, r2

    nel = mol.nel
    alist = mol.alist
    atoms = mol.atoms
    xyzlist = mol.xyzlist
    na = sum(mol.natoms)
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
            * np.sqrt(2 * alpha / 2 / np.pi)
            * (math.erfc(np.sqrt(ecut2 / 2 / alpha)))
        )

    if np.abs(gkk[0]) <= 1e-8:
        idxg = np.arange(1, len(gkk))
    else:
        idxg = np.arange(0, len(gkk))

    strf = np.exp(
        (-1.0j)
        * np.dot(
            np.stack((gkx[idxg], gky[idxg], gkz[idxg]), axis=1),
            xyzlist.conj().T,
        )
    )
    aux = np.multiply(
        np.sum(
            np.dot(
                strf.conj(), np.diag(np.array([atoms[i].venum for i in alist]))
            ),
            axis=1,
        ),
        np.exp(-gkk[idxg] / alpha / 4) / gkk[idxg],
    )
    Fewald = np.zeros([na, 3])

    for it in range(na):
        arg = np.dot(
            np.stack((gkx[idxg], gky[idxg], gkz[idxg]), axis=1),
            xyzlist[it, :].conj(),
        )
        sumnb = np.multiply(np.cos(arg), np.imag(aux)) - np.multiply(
            np.sin(arg), np.real(aux)
        )
        fact = -atoms[alist[it]].venum * e2 * 4 * np.pi / mol.vol
        Fewald[it, 0] = fact * np.dot(gkx[idxg], sumnb)
        Fewald[it, 1] = fact * np.dot(gky[idxg], sumnb)
        Fewald[it, 2] = fact * np.dot(gkz[idxg], sumnb)

    if np.abs(gkk[0]) > 1e-8:
        return Fewald

    rmax = 5 / np.sqrt(alpha)

    for iti in range(na):
        for itj in range(na):
            if iti != itj:
                dxyz = xyzlist[iti, :] - xyzlist[itj, :]
                r, r2 = rgen_force(dxyz, rmax)
                if r.shape[0] == 0:
                    continue
                rr = np.sqrt(r2)
                factor = np.multiply(
                    atoms[alist[iti]].venum
                    * atoms[alist[itj]].venum
                    * e2
                    / np.multiply(rr, rr),
                    (
                        math.erfc(np.sqrt(alpha) * rr) / rr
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


def getFloc(mol, rho):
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
    rhog = np.ravel(rhog, order="F")[idxnz]

    Floc = np.zeros([na, 3])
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
    if kss.ISCUPY:
        import cupy as np
    else:
        import numpy as np

    def getFnlsingle(bec, sig, X):

        X.psi = np.dot(X.psi, np.diag(X.occ.flatten()))

        becX = np.dot(bec.conj().T, X.psi)

        dbecX = np.dot(
            bec.conj().T, np.multiply((1.0j * gkx)[:, np.newaxis], X.psi)
        )
        dbecXbecX = np.real(np.multiply(becX, dbecX.conj()))
        Fx = -4 * np.sum(np.multiply(sig[:, np.newaxis], dbecXbecX), axis=1)

        dbecX = np.dot(
            bec.conj().T, np.multiply((1.0j * gky)[:, np.newaxis], X.psi)
        )
        dbecXbecX = np.real(np.multiply(becX, dbecX.conj()))
        Fy = -4 * np.sum(np.multiply(sig[:, np.newaxis], dbecXbecX), axis=1)

        dbecX = np.dot(
            bec.conj().T, np.multiply((1.0j * gkz)[:, np.newaxis], X.psi)
        )
        dbecXbecX = np.real(np.multiply(becX, dbecX.conj()))
        Fz = -4 * np.sum(np.multiply(sig[:, np.newaxis], dbecXbecX), axis=1)

        Fnlsingle = np.zeros([na, 3])

        for ia in range(na):
            Fnlsingle[ia, 0] = np.sum(
                Fx[int(lloffset[ia]) + np.array(range(int(llsiz[ia])))]
            )
            Fnlsingle[ia, 1] = np.sum(
                Fy[int(lloffset[ia]) + np.array(range(int(llsiz[ia])))]
            )
            Fnlsingle[ia, 2] = np.sum(
                Fz[int(lloffset[ia]) + np.array(range(int(llsiz[ia])))]
            )

        return Fnlsingle

    na = sum(mol.natoms)

    grid = mol.gridwfc
    gkx = grid.gkx
    gky = grid.gky
    gkz = grid.gkz

    llsiz, lloffset = getvnlsize(mol)
    if mol.label == "Crystal":
        nkpts = mol.nkpts
        Fnl = np.zeros([na, 3])
        for ik in range(nkpts):
            Fnl = Fnl + mol.wks[ik] * getFnlsingle(
                H.vnlmatcell[ik], H.vnlsigncell[ik], X[ik]
            )
    else:
        Fnl = getFnlsingle(H.vnlmat, H.vnlsign, X)
    return Fnl
