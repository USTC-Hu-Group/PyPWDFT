# -*- coding: utf-8 -*-
"""
Created on Mon Jul 24 21:24:08 2023

@author: Jun Gao
"""

from src.util.pypwdft_math import cholesky, fft3, ifft3
from src.util.tools import flatten, array_reshape, cupy_free_all_blocks, timer
from src.util.constants import EPS
from src.base.ksfft import Ksfft
from src.base.wavefun import copy_w, bsxfun
from src.lra.isdf import isdf


def ACE(mol, options, psi_in, phi_in=None):
    """
    Constructing ACE operator without ISDF.

    Parameters
    ----------
    mol : Molecule
        a Molecule object.
    options : Setksopt
        a PyPWDFT options class.
    psi_in : Wavefun
        Wavefunction.
    phi_in : Wavefun, optional
        Wavefunction with Occupied orbitals. The default is None.

    Returns
    -------
    xi : array_like
        Vace = - xi * xi*.
    options : Setksopt
        a PyPWDFT options class.

    """

    from settings import kss

    if kss.ISCUPY:
        import cupy as np
    else:
        import numpy as np

    stime = timer()

    if phi_in is None:
        phi_in = copy_w(psi_in)
        psi_phi_same = 1
    else:
        psi_phi_same = 0

    if hasattr(mol, "F"):
        F = mol.F
    else:
        F = Ksfft(mol)

    exxgkk = options.exxgkk

    eps = EPS()

    n123 = mol.n1 * mol.n2 * mol.n3

    # neglect the influence of the phi which has very small
    # occupying rate to the Fock operator
    nocc_max = np.where(phi_in.occ > eps)[0][-1] + 1
    occ = phi_in.occ[0:nocc_max]

    if not kss.MANUAL_CUPY_FREE:
        Psi = F.T * psi_in.psi
        if psi_phi_same:
            Phi = Psi[:, 0:nocc_max]
        else:
            Phi = F.T * phi_in[:, 0:nocc_max]

        VexxPsi = np.zeros(Psi.shape, dtype=np.complex128)
        for j in range(Psi.shape[1]):
            prod_pair = bsxfun(Phi.conj(), Psi[:, j])
            kernel = poisson_solver(mol, prod_pair, exxgkk)
            VexxPsi[:, j] = np.dot(bsxfun(Phi, kernel), occ)

        M = np.dot(Psi.conj().T, VexxPsi)
        VexxPsig = F * VexxPsi
    else:
        Psi = F.T * psi_in.psi
        npsi = psi_in.psi.shape[1]
        M = np.zeros((npsi, npsi), dtype=np.complex128)
        VexxPsig = np.zeros(psi_in.psi.shape, dtype=np.complex128)

        for j in range(npsi):
            Psi_j = Psi[:, j : j + 1]
            VexxPsi = None
            for i in range(int(nocc_max)):
                if psi_phi_same:
                    Phi_i = Psi[:, i : i + 1]
                else:
                    Phi_i = F.T * phi_in[:, i : i + 1]

                prod_pair = Phi_i.conj() * Psi_j
                kernel = poisson_solver(mol, prod_pair, exxgkk)
                if VexxPsi is None:
                    VexxPsi = (Phi_i * kernel) * occ[i]
                else:
                    VexxPsi += (Phi_i * kernel) * occ[i]

            np.conj(Psi, out=Psi)
            M[:, j : j + 1] = np.dot(Psi.T, VexxPsi)
            np.conj(Psi, out=Psi)

            kss.max_gpu_usage = max(
                np.get_default_memory_pool().total_bytes(),
                kss.max_gpu_usage,
            )
            cupy_free_all_blocks()

            VexxPsig[:, j : j + 1] = F * VexxPsi

    del Psi

    M = (M + M.conj().T) / 2
    R = cholesky(M, lower=False)
    xi = np.linalg.solve(R.T, VexxPsig.T).T
    xi = xi * (np.sqrt(n123) / mol.vol)

    etime = timer(stime, "constructing ACE operator")
    kss.vexx_time[-1] += etime - stime

    return xi, options


def ACEISDF(mol, options, psi_in, phi_in=None):
    """
    Constructing ACE operator with ISDF.

    Parameters
    ----------
    mol : Molecule
        a Molecule object.
    options : Setksopt
        a PyPWDFT options class.
    psi_in : Wavefun
        Wavefunction.
    phi_in : Wavefun, optional
        Wavefunction with Occupied orbitals. The default is None.

    Returns
    -------
    xi : array_like
        Vace = - xi * xi*.
    options : Setksopt
        a PyPWDFT options class.

    """

    from settings import kss

    if kss.ISCUPY:
        import cupy as np
    else:
        import numpy as np

    stime = timer(precise_timing_gpu=0)

    if phi_in is None:
        phi_in = copy_w(psi_in)
        psi_phi_same = 1
    else:
        psi_phi_same = 0

    if hasattr(mol, "F"):
        F = mol.F
    else:
        F = Ksfft(mol)

    exxgkk = options.exxgkk

    eps = EPS()

    n123 = mol.n1 * mol.n2 * mol.n3

    nocc_max = np.where(phi_in.occ > eps)[0][-1] + 1
    occ = phi_in.occ[0:nocc_max]

    Psi = F.T * psi_in.psi
    if psi_phi_same:
        Phi = Psi[:, 0:nocc_max]
    else:
        Phi = F.T * phi_in[:, 0:nocc_max]

    if options.isdf_rank is None:
        options.isdf_rank = mol.nbnd * 16

    zeta_mu, ind_mu, options = isdf(mol, Phi.conj(), Psi, options)

    if options.isdf_fix_ips:
        options.isdf_ind_mu = ind_mu

    stime_poisson = timer(precise_timing_gpu=0)
    kernel = poisson_solver(mol, zeta_mu, exxgkk).real.copy()
    timer(stime_poisson, "poisson solver", precise_timing_gpu=0)

    if kss.MANUAL_CUPY_FREE:
        cupy_free_all_blocks()

    # Calculate W
    P_ru = np.dot(Phi, Phi[ind_mu, :].conj().T * array_reshape(occ, "1dto2d"))
    # Here we perform matrix multiplication first and then FFT
    P_ru *= kernel
    FK = np.dot(P_ru, Psi[ind_mu, :])
    W = F * FK

    # Calculate M
    # performance: 1 < 2 < 3
    calculate_M_method = 1
    # stime_M = timer(precise_timing_gpu=0)
    if calculate_M_method == 1:
        """
        separate form, symmetric form
        """
        K_vu = np.dot(zeta_mu.T, kernel)
        P_vu = np.dot(
            Phi[ind_mu, :],
            Phi[ind_mu, :].conj().T * array_reshape(occ, "1dto2d"),
        )
        M = np.dot(
            np.dot(Psi[ind_mu, :].conj().T, (K_vu * P_vu)), Psi[ind_mu, :]
        )
        # timer(stime_M, "calculate M [separate form]", precise_timing_gpu=0)
    elif calculate_M_method == 2:
        """
        M = <Psi(r)|W(r)
        """
        M = np.dot(Psi.conj().T, FK)
        # timer(stime_M, "calculate M [real space]", precise_timing_gpu=0)
    elif calculate_M_method == 3:
        """
        M = <Psi(G)|W(G)
        """
        M = np.dot(psi_in.psi.conj().T, W)
        # TODO(Jun Gao): A(r)B(r) = C * A(G)B(G), C = 1 / n123 or n123 / mol.vol;
        M *= n123 / mol.vol
        # timer(stime_M, "calculate M [reciprocal space]", precise_timing_gpu=0)
    else:
        raise Exception("!!! calculate_M_method must be 1, 2, 3")

    M = (M + M.conj().T) / 2
    R = cholesky(M, lower=False)

    if kss.MANUAL_CUPY_FREE:
        kss.max_gpu_usage = max(
            np.get_default_memory_pool().total_bytes(), kss.max_gpu_usage
        )

        del zeta_mu
        del kernel
        del P_ru
        del FK
        del M
        cupy_free_all_blocks()

    xi = np.linalg.solve(R.T, W.T).T
    xi = xi * (np.sqrt(n123) / mol.vol)

    etime = timer(
        stime, "constructing ACE_ISDF operator", precise_timing_gpu=0
    )
    kss.vexx_time[-1] += etime - stime

    return xi, options


def poisson_solver(mol, zeta, exxgkk):
    """
    Poisson solver for calculating V|zeta(\vr)\rangle
    where V(\vr,\vr^{\prime}) is the Coulomb operator
    The original implementation is kernel = F2'*(exxgkk.*(F2*zeta))
    which is easy but much slower.

    Parameters
    ----------
    mol : Molecule
        a Molecule object.
    zeta : array_like
        bsxfun(Phi.conj(), Psi[:, i]) .
    exxgkk : array_like
        Eigenvalues of the exact change operator for solving Poisson equations.

    Returns
    -------
    kernel : array_like
        Orbital pair product.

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

    nu = zeta.shape[1]

    kernel = np.zeros((n123, nu), dtype=np.complex128)
    exxgkk3d = exxgkk.reshape((n1, n2, n3), order="f")

    for i in range(nu):
        rhoc = zeta[:, i].reshape((n1, n2, n3), order="f")
        rhoc = fft3(rhoc)
        vc = rhoc * exxgkk3d
        vc = ifft3(vc)
        kernel[:, i] = flatten(vc)

    return kernel
