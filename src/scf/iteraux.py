# -*- coding: utf-8 -*-
"""
Created on Thu May 25 16:05:28 2023

@author: Jun Gao; Liangyu Wang
"""

import numpy as np
import warnings
from src.util.tools import islabel, n2c, flatten, cupy_free_all_blocks
from src.util.constants import EPS
from src.util.pypwdft_math import sumel, fft3, ifft3, qr
from src.base.blochwavefun import BlochWavefun
from src.base.wavefun import (
    Wavefun,
    ncols,
    ifft3_w,
    dot_w,
    abs_w,
    sum_w,
    norm_w,
)
from settings import kss


def corrcharge(mol, rho):
    """
    correct the charge density.
    """

    from settings import kss

    if kss.ISCUPY:
        import cupy as np
    else:
        import numpy as np

    n1 = mol.n1
    n2 = mol.n2
    n3 = mol.n3
    n123 = n1 * n2 * n3
    nel = mol.nel
    charge = sumel(rho) * mol.vol / n123

    if np.abs(charge - nel) / nel > 1e-7:
        warnings.warn(f"Renormalize starting charge {charge} to {nel}")
        if charge > 1e-8:
            rho = rho * (nel / charge)
        else:
            rho = nel / mol.vol * np.ones(rho.shape)

    return rho


def getgradrho(mol, rho):
    """
    returns the gradient and gradient absolute square of the grho.
    """

    from settings import kss

    if kss.ISCUPY:
        import cupy as np
    else:
        import numpy as np

    n1 = mol.n1
    n2 = mol.n2
    n3 = mol.n3

    grid2 = mol.gridrho
    idxnz2 = grid2.idxnz
    gkx2 = grid2.gkx
    gky2 = grid2.gky
    gkz2 = grid2.gkz

    # Calculate Hartree potential
    rhog = fft3(rho)
    rhog = flatten(rhog)[idxnz2]

    if not kss.UNIFY_FFT_3D:
        grhog = np.zeros((n1 * n2 * n3, 3), dtype=np.complex128)
        grhog[idxnz2, 0] = 1j * rhog * gkx2
        grhog[idxnz2, 1] = 1j * rhog * gky2
        grhog[idxnz2, 2] = 1j * rhog * gkz2
        grhog_4d = grhog.reshape((n1, n2, n3, 3), order="f")
        grho = ifft3(grhog_4d).real
    else:
        grho = np.zeros((n1, n2, n3, 3))
        grhog = np.zeros((n1 * n2 * n3, 3), dtype=np.complex128)
        grhog[idxnz2, 0] = 1j * (rhog * gkx2)
        grhog[idxnz2, 1] = 1j * (rhog * gky2)
        grhog[idxnz2, 2] = 1j * (rhog * gkz2)
        grhog_4d = grhog.reshape((n1, n2, n3, 3), order="f")
        for i in range(3):
            grho[:, :, :, i] = ifft3(grhog_4d[:, :, :, i]).real

    grho2 = np.sum(grho**2, axis=3)

    return grho, grho2


def genX0(mol=None, nXcols=None):
    """
    generates the initial wave functions.

    Usage:
        X0 = genX0(mol,ncols) generates the initial wave functions for
        molecule mol with ncols columns.

        BX0 = genX0(cry,ncols) generates the initial Bloch wave functions for
        crystal cry with ncols columns for each k-points.
    """

    if not kss.UNIFY_FFT_3D:

        if mol is None:
            raise Exception("! missing parameter: mol")
        else:
            mol_label = islabel(mol)
            nspin = mol.nspin

            if mol_label == "Crystal":
                nkpts = mol.nkpts
            else:
                nkpts = 1

            if nXcols is None:
                if mol_label == "Crystal":
                    nXcols = mol.nel / 2 * np.ones((nkpts * nspin, 1))
                else:
                    nXcols = mol.nel / 2

        n1 = mol.n1
        n2 = mol.n2
        n3 = mol.n3

        idxnz = mol.gridwfc.idxnz

        Qcell = [0] * nkpts

        for ik in range(nkpts):
            if nkpts == 1:
                n = int(nXcols)
            else:
                n = int(nXcols[ik])

            if kss.ISCUPY:
                import cupy as cp

                psir = cp.random.randn(n1, n2, n3, n)
            else:
                psir = np.random.randn(n1, n2, n3, n)

            psif = fft3(psir).reshape((n1 * n2 * n3, -1), order="f")

            del psir

            if kss.MANUAL_CUPY_FREE:
                cupy_free_all_blocks()

            psif = psif[idxnz, :]

            # TODO(Jun Gao): 这里是否需要先尝试 Cholesky 分解，需要验证这两种做法的速度差别
            Q, R = qr(psif, 0)
            Qcell[ik] = Q

            if kss.MANUAL_CUPY_FREE:
                del R
                del psif
                cupy_free_all_blocks()

        if kss.ISCUPY:
            idxnz = n2c(idxnz)
            Qcell = [n2c(i) for i in Qcell]

        if mol_label == "Crystal":
            X0 = BlochWavefun(
                psi=Qcell, n1=n1, n2=n2, n3=n3, idxnz=idxnz, wks=mol.wks
            )
        else:
            X0 = Wavefun(psi=Qcell[0], n1=n1, n2=n2, n3=n3, idxnz=idxnz)

        return X0
    else:

        if mol is None:
            raise Exception("! missing parameter: mol")
        else:
            mol_label = islabel(mol)
            nspin = mol.nspin

            if mol_label == "Crystal":
                nkpts = mol.nkpts
            else:
                nkpts = 1

            if nXcols is None:
                if mol_label == "Crystal":
                    nXcols = mol.nel / 2 * np.ones((nkpts * nspin, 1))
                else:
                    nXcols = mol.nel / 2

        n1 = mol.n1
        n2 = mol.n2
        n3 = mol.n3

        idxnz = mol.gridwfc.idxnz
        npw = idxnz.shape[0]

        Qcell = [0] * nkpts

        if nkpts == 1:
            nband = int(nXcols)
        else:
            nband = int(np.max(nXcols))

        if kss.ISCUPY:
            import cupy as cp

            psif = cp.zeros((npw, nband), dtype=cp.complex128)
        else:
            psif = np.zeros((npw, nband), dtype=np.complex128)

        for ik in range(nkpts):
            for j in range(nband):

                if kss.ISCUPY:
                    import cupy as cp

                    psir = cp.random.randn(n1, n2, n3)
                else:
                    psir = np.random.randn(n1, n2, n3)

                psig = fft3(psir).reshape((n1 * n2 * n3, 1), order="f")
                psif[:, j : j + 1] = psig[idxnz, 0:1]

            del psir
            del psig

            if kss.MANUAL_CUPY_FREE:
                cupy_free_all_blocks()

            # TODO(Jun Gao): 这里是否需要先尝试 Cholesky 分解，需要验证这两种做法的速度差别
            Q, R = qr(psif, 0)
            Qcell[ik] = Q

            if kss.MANUAL_CUPY_FREE:
                del R
                cupy_free_all_blocks()

        if kss.ISCUPY:
            idxnz = n2c(idxnz)
            Qcell = [n2c(i) for i in Qcell]

        if mol_label == "Crystal":
            X0 = BlochWavefun(
                psi=Qcell, n1=n1, n2=n2, n3=n3, idxnz=idxnz, wks=mol.wks
            )
        else:
            X0 = Wavefun(psi=Qcell[0], n1=n1, n2=n2, n3=n3, idxnz=idxnz)

        return X0


def genprec(H):
    """
    generates the preconditioner.

    Usage:
        X0 = genprec(H) generates the preconditioner for the Hamiltonian,
        which is in the format of Wavefun.

        BX0 = genprec(BH) generates the preconditioners for the Bloch
        Hamiltonian, which is in the format of BlochWavefun.
    """

    idxnz = H.idxnz
    n1 = H.n1
    n2 = H.n2
    n3 = H.n3

    H_label = islabel(H)
    if H_label == "BlochHam":
        nkpts = H.nkpts
        gkinlist = H.gkinlist
    else:
        nkpts = 1
        gkinlist = [H.gkin]

    p = [0] * nkpts

    for ik in range(nkpts):
        X = gkinlist[ik]
        Y = 27.0 + X * (18.0 + X * (12.0 + 8.0 * X))
        p[ik] = Y / (Y + 16.0 * X**4)

    if kss.ISCUPY:
        idxnz = n2c(idxnz)
        p = [n2c(i) for i in p]

    if H_label == "BlochHam":
        prec = BlochWavefun(psi=p, n1=n1, n2=n2, n3=n3, idxnz=idxnz, wks=H.wks)
    else:
        prec = Wavefun(psi=p[0], n1=n1, n2=n2, n3=n3, idxnz=idxnz)

    return prec


def getcharge(mol, X, occ=None):
    """
    calcuates the charge density.

    Usage:
        rho = getcharge(mol,X) calculates the charge density generated by X.

        rho = getcharge(mol,X,occ) calculates the charge density generated by
        X together with the occupation rate occ.

        rho = getcharge(cry,BX) calculates the charge density generated by
        the Bloch wave function BX.

        rho = getcharge(cry,BX,occs) calculates the charge density generated
        by the Bloch wave function BX together with the occupation rate occs.
    """

    if kss.ISCUPY:
        import cupy as np
    else:
        import numpy as np

    if occ is None:
        occ = np.ones((1, sumel(ncols(X))))
    elif isinstance(occ, (int, float, complex)):
        nocc = int(occ)
        occ = np.zeros((1, ncols(X)))
        occ[0, 0:nocc] = 1
    else:
        occ = flatten(occ)

    n1 = mol.n1
    n2 = mol.n2
    n3 = mol.n3
    n123 = n1 * n2 * n3
    nspin = mol.nspin

    if not kss.UNIFY_FFT_3D:
        if mol.label == "Crystal":
            rho = np.zeros(n123)
            nXcols = ncols(X)
            idx = np.array([-1])
            for ik in range(mol.nkpts):
                idx = idx[-1] + np.array(range(1, 1 + nXcols[ik]))
                psir = dot_w(ifft3_w(X[ik]), n123)
                rho = rho + mol.wks[ik] * sum_w(
                    (abs_w(psir) ** 2) * np.tile(occ[idx], (n123, 1)), 1
                )
        else:
            psir = dot_w(ifft3_w(X), n123)
            rho = sum_w((abs_w(psir) ** 2) * np.tile(occ, (n123, 1)), 1)
    else:
        rho = np.zeros(n123)

        if mol.label == "Crystal":
            for ik in range(mol.nkpts):
                for i in range(ncols(X[ik])):
                    psir_i = dot_w(ifft3_w(X[ik][:, i]), n123)
                    rho += mol.wks[ik] * sum_w(
                        (abs_w(psir_i) ** 2) * occ[i], 1
                    )
        else:
            for i in range(ncols(X)):
                psir_i = dot_w(ifft3_w(X[:, i]), n123)
                rho += sum_w((abs_w(psir_i) ** 2) * occ[i], 1)

    if kss.MANUAL_CUPY_FREE:
        if not kss.UNIFY_FFT_3D:
            del psir
        else:
            del psir_i
        cupy_free_all_blocks()

    rho = ((2 / nspin) * rho / mol.vol).reshape((n1, n2, n3), order="f")

    return rho


def reportconverge(H, X, iter0, maxiter, curerr, tol):
    """
    report convergence.
    """

    cvg = False
    calcflag = False
    resfro = -1

    if curerr < tol:
        print("")
        print(f"Convergence is reached in {iter0} steps!")
        calcflag = True
        cvg = True
    elif iter0 == maxiter:
        print("")
        print(f"! Warning: Not converge when iterate {maxiter} times!")
        calcflag = True

    Hlabel = islabel(H)
    if calcflag:
        if Hlabel == "BlochHam":
            resfro = 0
            nkpts = H.nkpts
            for it in range(nkpts):
                Hsub = H[it]
                Xsub = X[it]
                HX = Hsub * Xsub
                G = dot_w(Xsub.T, HX)
                G = (G + G.conj().T) / 2
                RES = HX - dot_w(Xsub, G)
                RES = RES.psi

                if kss.DETAIL_LEVEL >= 3:
                    print("")
                    for j in range(RES.shape[1]):
                        print("resnrm = ", norm_w(RES[:, j]))

                resfro = resfro + np.linalg.norm(RES, ord="fro")
        else:
            HX = H * X
            G = dot_w(X.T, HX)
            G = (G + G) / 2
            RES = HX - dot_w(X, G)
            RES = RES.psi

            if kss.DETAIL_LEVEL >= 3:
                print("")
                for j in range(RES.shape[1]):
                    print("resnrm =", norm_w(RES[:, j]))

        resfro = np.linalg.norm(RES, ord="fro")

    return cvg, resfro


def getocc(ev, nocc, Tbeta, smear):
    """
    calculates occupation ratio for each eigenvalues.

    returns the occupation ration for each eigenvalues and the fermi parameter
    efermi such that the sum of smearing function with efermi and ev equals nocc.
    """

    tol = 1e-15
    maxiter = 200
    eps = EPS()

    if Tbeta < eps:
        ev_idx = np.argsort(ev)
        ev_sort = np.sort(ev)
        occ = np.zeros_like(ev)
        occ[ev_idx[:nocc]] = 1.0
        efermi = ev_sort[nocc - 1]
        return occ, efermi

    lev = np.min(ev)
    uev = np.max(ev)
    efermi = (lev + uev) / 2

    for iter in range(maxiter):
        occ = wgauss(ev, efermi, Tbeta, smear)
        occsum = np.sum(occ)
        if np.abs(occsum - nocc) < tol * nocc:
            return occ, efermi
        elif occsum < nocc:
            lev = efermi
        else:
            uev = efermi
        efermi = (lev + uev) / 2

    return occ, efermi


def wgauss(ev, efermi, Tbeta, smear):
    """
    gauss smearing method to calculate occupation rate.
    """

    maxarg = 200
    x = (efermi - ev) / Tbeta

    if smear in ["fd", "fermi-dirac"]:
        occ = 1.0 / (1.0 + np.exp(-x))
        occ[x < -maxarg] = 0
        occ[x > maxarg] = 1

    return occ


def rhoerr_qe(mol, rho, rhoin):
    """
    Convergence criterion for QE's scf iteration.
    rho should be transformed first.
    """

    rho = transform_rho(mol, rho, "real2rec")
    rhoin = transform_rho(mol, rhoin, "real2rec")
    rho = rho - rhoin
    rhoerr = rho_ddot(mol, rho, rho)

    return rhoerr


def transform_rho(mol, rho, tag):
    """
    transform rho from sum and difference to up and down or inversely
    transform rho from real space to reciprocal space or inversely
    """

    if kss.ISCUPY:
        import cupy as np
    else:
        import numpy as np

    n123 = mol.n1 * mol.n2 * mol.n3

    if tag in ["real2rec", "rec2real"]:
        grid = mol.gridrho
        idxnz2 = grid.idxnz
        if tag == "real2rec":
            rho = fft3(rho) / n123
            rho = flatten(rho)[idxnz2]
        else:
            rhotmp = np.zeros((n123, 1), dtype=np.complex128)
            rhotmp[idxnz2] = rho
            rho = (
                ifft3(rhotmp.reshape((mol.n1, mol.n2, mol.n3), order="f"))
                * n123
            )
            # TODO(JUN GAO): 这里需要考证 ifftn 输出的矩阵是否一直都是 complex128
            rho = rho.astype(np.float64)

    return rho


def rho_ddot(mol, rho1, rho2):
    """
    estimate the self-consistency error on the energy.
    """

    if kss.ISCUPY:
        import cupy as np
    else:
        import numpy as np

    if rho1 is None or rho2 is None:
        rhoerr = 0
    else:
        gkk = mol.gridrho.gkk

        # TODO(JUN GAO): 这里的 rho1 和 rho2 似乎都需要为一维数组
        rhoerr = (
            4 * np.pi * np.sum(np.real(rho1[1:].conj() * rho2[1:] / gkk[1:]))
        )

        rhoerr = rhoerr * mol.vol / 2

    return rhoerr


def rho_mix(mol, A, rho1, rho2):
    """
    rhout = rho1 + A*rho2
    """

    if mol.nspin == 1:
        rhout = rho1 + A * rho2

    return rhout
