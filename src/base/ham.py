# -*- coding: utf-8 -*-
"""
Created on Tue May 23 09:55:31 2023

@author: Jun Gao
"""

from src.util.constants import meDef
from src.pp.pseudopotential import getvloc, getvnl
from settings import kss
from src.scf.iteraux import corrcharge
from src.scf.potential import getVhxc, getVtot
from src.util.tools import (
    n2c,
    c2n,
    flatten,
    cupy_free_all_blocks,
    get_memory_usage,
    get_array_memory,
)
from src.base.wavefun import (
    bsxfun,
    ifft3_w,
    fft3_w,
    compress,
    dot_w,
    ncols,
    Wavefun,
)
from src.util.pypwdft_math import ks_dot


class Ham:
    """
    HAM PyPWDFT class for Hamiltonion.

    Usage:
        H = Ham() returns an empty Hamiltonion.

        H = Ham(mol=mol) returns Hamiltonion with respect to the molecule.

        H = Ham(mol=mol, rho=rho) returns Hamiltonion with respect to the molecule
        and rho as the initial density.

    The Ham class contains the following fields.
        Field       Explaination
      ----------------------------------------------------------
        n1,n2,n3    Number of discretization points in each dimension
        gkin        Kinetic energy in Fourier space for wave function,
                    i.e., gkin = gk^2/2/me
        idxnz       Indices for non-zero entries in the n1,n2,n3
        vtot        Total local potential
        vion        Local potential from the pseudo potential
        vext        External potential
        vnp         Density-dependent potential (Hartree + xc)
        vnlmat      Nonlocal potential from the pseudo potential,
                    which is known as the beta in the KB format
        vnlsign     Nonlocal potential form the pseudo potential,
                    which is known as the middle matrix in KB format
        rho         Density function in real space
        ishybrid    Hybrid xc functionals (Now ony HSE06 is available)
        vexx        Exact exchange potential
        eband       Eigenvalue of Hamiltonian

    """

    def __init__(self, **kwargs):
        """
        1--kwargs：
        2--kwargs：mol
        3--kwargs：mol；rho
        """

        self.label = "Ham"
        self.n1 = None
        self.n2 = None
        self.n3 = None
        self.gkin = None
        self.idxnz = None
        self.idxnz2 = None
        self.vion = None
        self.vnlmat = None
        self.vnlsign = None
        self.ishybrid = False
        self.rho = None
        self.vtot = None
        self.vnp = None
        self.vext = None
        self.vexx = None
        self.eband = None
        self.dv = None
        self.setup(**kwargs)

    def setup(self, **kwargs):
        keys = kwargs.keys()

        if len(keys) == 0:
            self.n1 = 0
            self.n2 = 0
            self.n3 = 0
            return
        elif len(keys) == 1 and "mol" in keys:
            mol = kwargs["mol"]
        else:
            mol = kwargs["mol"]
            rho = kwargs["rho"]

        self.n1 = mol.n1
        self.n2 = mol.n2
        self.n3 = mol.n3
        self.gkin = mol.gridwfc.gkk / (2 * meDef())
        self.idxnz = mol.gridwfc.idxnz

        # compute the local ionic potential
        if len(keys) == 1:
            self.vion, rho = getvloc(mol)
        else:
            self.vion, _ = getvloc(mol)

        # renormalize charge density
        rho = corrcharge(mol, rho)
        if kss.MANUAL_CUPY_FREE:
            cupy_free_all_blocks()

        # compute nonlocal ionic potential
        self.vnlmat, self.vnlsign = getvnl(mol)

        if kss.MANUAL_CUPY_FREE:
            cupy_free_all_blocks()
            get_array_memory(self.vnlmat, "Ham.vnlmat")
            get_memory_usage("Memory monitoring for getvnl end ...", 1)

        # Calculate Hartree and exchange-correlation potential from the known density rho
        vhart, vxc, uxc, rho, uxcsr = getVhxc(mol, rho)
        if kss.MANUAL_CUPY_FREE:
            cupy_free_all_blocks()

        self.vnp = vhart + vxc

        self.vext = mol.vext

        if kss.ISCUPY:
            self.vext = n2c(self.vext)

        self.vtot = getVtot(mol, self.vion, self.vext, vhart, vxc)
        self.rho = rho

        if kss.MANUAL_CUPY_FREE:
            cupy_free_all_blocks()

    def __mul__(H, X):
        """
        Overload multiplication operator for Ham class

        Parameters
        ----------
        H : Ham
            Hamiltonion.
        X : Wavefun
            Wave functions.

        Returns
        -------
        HX : Wavefun
            The new wave functions obtained by acting on the Hamiltonian.

        """

        if not kss.UNIFY_FFT_3D:
            # Apply total local potentials
            VtotX = ifft3_w(X)

            hvtot = flatten(H.vtot)

            VtotX = bsxfun(hvtot, VtotX)

            if kss.MANUAL_CUPY_FREE:
                del hvtot
                cupy_free_all_blocks()

            VtotX = fft3_w(VtotX)

            VtotX = compress(VtotX, X.idxnz)

            # Apply nonlocal pseudopotential

            VnlX = ks_dot(
                H.vnlmat, bsxfun(H.vnlsign, dot_w(X, H.vnlmat.conj().T, 1))
            )

            # Apply Laplacian
            KinX = bsxfun(H.gkin, X)

            HX = KinX + VtotX + VnlX

            if kss.MANUAL_CUPY_FREE:
                del KinX
                del VtotX
                del VnlX
                cupy_free_all_blocks()

            if H.ishybrid:
                Vexx = H.vexx
                HX = HX + Vexx(X)

            return HX
        else:
            if kss.ISCUPY:
                import cupy as np
            else:
                import numpy as np

            # Apply nonlocal pseudopotential
            # First calculate VnlX to minimize GPU memory usage.
            if kss.MANUAL_CUPY_FREE:
                np.conj(H.vnlmat, out=H.vnlmat)
                bsxfun0 = bsxfun(H.vnlsign, dot_w(X, H.vnlmat.T, 1))
                np.conj(H.vnlmat, out=H.vnlmat)
                VnlX = ks_dot(H.vnlmat, bsxfun0)
                del bsxfun0
                cupy_free_all_blocks()
            else:
                VnlX = ks_dot(
                    H.vnlmat, bsxfun(H.vnlsign, dot_w(X, H.vnlmat.conj().T, 1))
                )

            hvtot = flatten(H.vtot)

            # VtotX_psi = np.zeros(X.psi.shape, dtype=np.complex128)

            VtotX = Wavefun(
                n1=X.n1,
                n2=X.n2,
                n3=X.n3,
                psi=VnlX,
                idxnz=X.idxnz,
                iscompact=X.iscompact,
                trans=X.trans,
                occ=X.occ,
            )

            # Apply total local potentials
            for i in range(ncols(X)):
                VtotX_i = ifft3_w(X[:, i])
                VtotX_i = bsxfun(hvtot, VtotX_i)
                VtotX_i = fft3_w(VtotX_i)
                VtotX[:, i : i + 1] += compress(VtotX_i, X.idxnz)

            if kss.MANUAL_CUPY_FREE:
                del VtotX
                del VtotX_i
                cupy_free_all_blocks()

            # Apply Laplacian
            KinX = bsxfun(H.gkin, X)

            if kss.MANUAL_CUPY_FREE:
                VnlX += KinX.psi

                HX = Wavefun(
                    n1=KinX.n1,
                    n2=KinX.n2,
                    n3=KinX.n3,
                    psi=VnlX,
                    idxnz=KinX.idxnz,
                    iscompact=KinX.iscompact,
                    trans=KinX.trans,
                    occ=KinX.occ,
                )
            else:
                HX = KinX + VnlX

            if kss.MANUAL_CUPY_FREE:
                kss.max_gpu_usage = max(
                    np.get_default_memory_pool().total_bytes(),
                    kss.max_gpu_usage,
                )
                del KinX
                del VnlX
                cupy_free_all_blocks()

            if H.ishybrid:
                Vexx = H.vexx
                HX = HX + Vexx(X)

            return HX
