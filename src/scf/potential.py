# -*- coding: utf-8 -*-
"""
Created on Thu May 25 22:20:06 2023

@author: Jun Gao
"""

import time
from src.util.tools import n2c, flatten, cupy_free_all_blocks
from src.util.pypwdft_math import fft3, ifft3
from src.util.constants import e2Def, EPS
from src.scf.vxc import VxcHSE06, VxcPBE, VxcPZ
from src.base.ksfft import Ksfft
from src.base.wavefun import bsxfun, dot_w
from src.lra.ace import poisson_solver, ACE, ACEISDF


def getVhxc(mol, rho):
    from settings import kss

    # computing the potential from the Hartree approximation
    vhart = getVhart(mol, rho)

    # computing the exchange correlation, for rho and the molecule
    stime = time.time()
    vxc, uxc, rho, uxcsr = getVxc(mol, rho)
    etime = time.time()
    kss.getvxc[-1] += etime - stime

    if mol.funct in ["HSE06"]:
        print(f"!!! Time for getVxc is {(etime - stime): .4f} s")

    if kss.MANUAL_CUPY_FREE:
        cupy_free_all_blocks()

    return vhart, vxc, uxc, rho, uxcsr


def getVhart(mol, rho):
    # extracting the discretiation dimension in real space
    n1 = mol.n1
    n2 = mol.n2
    n3 = mol.n3

    # add temperarily
    grid2 = mol.gridrho

    # indeces of the non-zero elements in Fourier space
    idxnz2 = grid2.idxnz

    # Fourier grid
    gkk2 = grid2.gkk

    from settings import kss

    if kss.ISCUPY:
        import cupy as np

        idxnz2 = n2c(idxnz2)
    else:
        import numpy as np

    # Calculate Hartree potential
    # TODO(Jun Gao): 这里 rho 是否需要取 abs 需要验证
    rhog = fft3(rho)
    rhog = flatten(rhog)[idxnz2]

    w = np.zeros((n1, n2, n3), dtype=rhog.dtype)
    inz = np.abs(gkk2) != 0

    w_flatten = flatten(w)

    idx = idxnz2[inz]
    w_flatten[idx] = e2Def() * 4 * np.pi * rhog[inz] / gkk2[inz]
    w = w_flatten.reshape((n1, n2, n3), order="f")

    if kss.MANUAL_CUPY_FREE:
        vhart = ifft3(w).real.copy()
    else:
        vhart = ifft3(w).real

    return vhart


def getVxc(mol, rho):
    """
    Returns the exchange correlation of the rho.
    The type of the exchange correlation is determined by the pseudopotential.
    """

    from settings import kss

    if kss.ISCUPY:
        import cupy as np
    else:
        import numpy as np

    uxcsr = np.zeros(rho.shape)

    func = mol.funct
    if func == "HSE06":
        vxc, uxc, rho, uxcsr = VxcHSE06(mol, rho)

    elif func == "PBE" or func == "SLA-PW-PBX-PBC":
        vxc, uxc, rho = VxcPBE(mol, rho)

    elif func == "PZ" or func == "LDA":
        vxc, uxc, rho = VxcPZ(mol, rho)

    else:
        vxc, uxc, rho = VxcPBE(mol, rho)

    # TODO(Jun Gao): 是否需要进行这一步需要验证
    vxc = bandlimV(mol, vxc)

    return vxc, uxc, rho, uxcsr


def bandlimV(mol, v):
    """
    Truncate the potential to be bandlimited.

    Parameters
    ----------
    mol : Molecule
        a Molecule object.
    v : array_like
        potential.

    Returns
    -------
    vv : array_like
        truncated potential.

    """

    from settings import kss

    if kss.ISCUPY:
        import cupy as np
    else:
        import numpy as np

    idxnz2 = mol.gridrho.idxnz
    vfft = fft3(v)
    vv = np.zeros(v.shape, dtype=np.complex128)
    vv = vv.reshape((-1, 1))

    vfft = vfft.reshape((-1, 1), order="f")

    vv[idxnz2] = vfft[idxnz2]
    vv = vv.reshape(v.shape, order="f")

    if kss.MANUAL_CUPY_FREE:
        vv = ifft3(vv).real.copy()
    else:
        vv = ifft3(vv).real

    return vv


def getVtot(mol, vion=None, vext=None, vhart=None, vxc=None):
    """
    Compute the total potential energy and keep it band limited

    Parameters
    ----------
    mol : Molecule
        a Molecule object.
    vion : array_like, optional
        the local ionic potential. The default is None.
    vext : array_like, optional
        external potential. In most case, this should be an empty array. The default is None.
    vhart : array_like, optional
        Hartree (Coulomb) potential. The default is None.
    vxc : array_like, optional
        exchange-correlation potential. The default is None.

    Returns
    -------
    vtot : array_like
        total (local) potential.

    """

    from settings import kss

    if kss.ISCUPY:
        import cupy as np
    else:
        import numpy as np

    vtot = vion + vhart + vxc

    if vext is not None:
        vtot = vtot + vext

    # keep vtot band limited (sinc interpolation)
    gm2 = np.zeros(vion.size)
    gm2[mol.gridrho.idxnz] = 1

    vfft = fft3(vtot)
    vfft[(gm2 == 0).reshape(vtot.shape, order="f")] = 0
    vtot = ifft3(vfft)
    
    # TODO(Jun Gao): 需要确定是否应该取实部 vtot = vtot.real
    # 不取实部会导致 vtot 为对象的混合算法失效
    vtot = vtot.real

    return vtot


def getVexx(X, mol, options, F=None):
    """
    constructing exact exchange operator.

    Parameters
    ----------
    X : Wavefun
        Wavefunction.
    mol : Molecule
        a Molecule object.
    options : Setksopt
        a PyPWDFT options class.
    F : Ksfft, optional
        a Ksfft object. The default is None.

    Returns
    -------
    Vexxf : lambda
        Exact exchange operator.
    mol : Molecule
        a Molecule object.
    options : Setksopt
        a PyPWDFT options class.

    """

    from settings import kss

    if kss.ISCUPY:
        import cupy as np
    else:
        import numpy as np

    if F is None:
        F = Ksfft(mol)

    mol.F = F

    eps = EPS()

    exxmethod = options.exxmethod.upper()

    if exxmethod == "NORMAL":
        nocc_max = np.where(X.occ > eps)[0][-1] + 1
        realwavefunction = {}
        realwavefunction["psi"] = F.T * X.psi[:, 0:nocc_max]
        realwavefunction["occ"] = X.occ[0:nocc_max]
        Vexxf = lambda Psi: Vexx(Psi, realwavefunction, F, mol, options)
    elif exxmethod == "ACE":
        print("")
        mol.zeta, options = ACE(mol, options, X)
        Vexxf = lambda Psi: Vexx(Psi, None, F, mol, options)
    elif exxmethod == "ACE_ISDF":
        print("")
        mol.zeta, options = ACEISDF(mol, options, X)
        Vexxf = lambda Psi: Vexx(Psi, None, F, mol, options)
    else:
        raise Exception(f"! Unknown exxmethod : {options.exxmethod}")

    return Vexxf, mol, options


def Vexx(Y, Phi, F, mol, options):
    """
    Computes exact exchange operator.

    Parameters
    ----------
    Y : Wavefun
        Wavefunction.
    Phi : Wavefun
        Wavefunction with Occupied orbitals.
    F : Ksfft
        a Ksfft object
    mol : Molecule
        a Molecule object.
    options : Setksopt
        a PyPWDFT options class.

    Returns
    -------
    VexxPsi : array_like
        Exact exchange operator.

    """

    from settings import kss

    if kss.ISCUPY:
        import cupy as np
    else:
        import numpy as np

    # Exact Exchange Operator

    exxgkk = options.exxgkk

    exxmethod = options.exxmethod.upper()

    if exxmethod == "NORMAL":
        stime = time.time()

        Psi = F.T * Y.psi
        VexxPsi = np.zeros(Psi.shape, dtype=np.complex128)

        for i in range(Psi.shape[1]):
            prod_pair = bsxfun(Phi["psi"].conj(), Psi[:, i])
            kernel = poisson_solver(mol, prod_pair, exxgkk)
            VexxPsi[:, i] = np.dot(bsxfun(Phi["psi"], kernel), Phi["occ"])

        VexxPsi = F * VexxPsi

        etime = time.time()
        kss.vexx_time[-1] += etime - stime

        print(
            f"!!! Time for constructing Fock operator is {(etime - stime): .4f} s"
        )

    elif exxmethod in ["ACE", "ACE_ISDF"]:
        Psi = Y
        zeta = mol.zeta
        VexxPsi = np.dot(zeta, dot_w(Psi, zeta.conj().T, 1))

    VexxPsi *= -(0.25 * mol.vol)

    return VexxPsi
