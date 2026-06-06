# -*- coding: utf-8 -*-
"""
Created on Sat May 27 14:02:10 2023

@author: Jun Gao, Lizhong Fu
"""

from settings import kss
from src.util.constants import meDef
from src.pp.pseudopotential import getvloc, getvnllist
from src.scf.iteraux import corrcharge
from src.scf.potential import getVhxc, getVtot
from src.base.ham import Ham
from src.util.tools import n2c


class BlochHam:
    """
    BLOCHHAM PyPWDFT class for Bloch Hamiltonion.

    Usage:
        BH = BlochHam() returns an empty Bloch Hamiltonion.

        BH = BlochHam(cry=cry) returns Bloch Hamiltonion with respect to the crystal.

        BH = BlochHam(cry=cry, rho=rho) returns Bloch Hamiltonion with respect to the crystal
        and rho as the initial density.

    The BlochHam class contains the following fields.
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
        vnlmatlist  List of nonlocal potential from the pseudo potential
                    for each k-points, which is known as the beta in the KB format
        vnlsignlist List of nonlocal potential form the pseudo potential
                    for each k-points, which is known as the middle matrix in KB format
        rho         Density function in real space
        ishybrid    Hybrid xc functionals (Now ony HSE06 is available)
        vexx        Exact exchange potential
        eband       Eigenvalue of Hamiltonian

    """

    def __init__(self, **kwargs):
        """
        1--kwargs：
        2--kwargs：cry
        3--kwargs：cry；rho
        """

        self.label = "BlochHam"
        self.n1 = None
        self.n2 = None
        self.n3 = None
        self.nkpts = None
        self.wks = None
        self.gkinlist = None
        self.idxnz = None
        self.vion = None
        self.vnlmatlist = None
        self.vnlsignlist = None
        self.rho = None
        self.vtot = None
        self.vnp = None
        self.vext = None
        self.vexx = None
        self.eband = None
        self.ishybrid = False
        self.dv = None
        self.setup(**kwargs)

    def setup(self, **kwargs):
        if kss.ISCUPY:
            import cupy as np
        else:
            import numpy as np
            
        keys = kwargs.keys()

        if len(keys) == 0:
            self.n1 = 0
            self.n2 = 0
            self.n3 = 0
            self.nkpts = 0
            return
        elif len(keys) == 1:
            cry = kwargs["cry"]
        else:
            cry = kwargs["cry"]
            rho = kwargs["rho"]

        if cry.label != "Crystal":
            raise Exception("! BlochHam only accepts Crystal")

        self.n1 = cry.n1
        self.n2 = cry.n2
        self.n3 = cry.n3
        self.nspin = cry.nspin
        self.nkpts = cry.nkpts
        self.wks = cry.wks
        self.gkinlist = [None] * cry.nkpts

        grid = cry.gridwfc

        for ik in range(self.nkpts):
            xyz = np.array(
                [
                    grid.gkx + cry.kpts[ik, 0],
                    grid.gky + cry.kpts[ik, 1],
                    grid.gkz + cry.kpts[ik, 2],
                ]
            ).T
            self.gkinlist[ik] = np.sum(xyz * xyz, axis=1) / (2 * meDef())

        self.idxnz = grid.idxnz

        # compute the local ionic potential
        if len(keys) == 1:
            self.vion, rho = getvloc(cry)
        else:
            self.vion, _ = getvloc(cry)

        # renormalize charge density
        rho = corrcharge(cry, rho)

        # compute nonlocal ionic potential
        self.vnlmatlist, self.vnlsignlist = getvnllist(cry)

        # Calculate Hartree and exchange-correlation potential from the known density rho
        vhart, vxc, _, rho, _ = getVhxc(cry, rho)

        self.vnp = vhart + vxc

        # there may be other external potential
        self.vext = cry.vext
        
        if kss.ISCUPY:
            self.vext = n2c(self.vext)

        # vtot does not include non-local ionici potential
        self.vtot = getVtot(cry, self.vion, self.vext, vhart, vxc)
        self.rho = rho

    def __getitem__(BH, S):
        if isinstance(S, int):
            ik = S
        else:
            raise Exception(f"! Wrong input for BlochHam[], type({S}) != int")

        H = Ham()
        H.n1 = BH.n1
        H.n2 = BH.n2
        H.n3 = BH.n3
        H.gkin = BH.gkinlist[ik]
        H.idxnz = BH.idxnz
        H.vtot = BH.vtot
        H.vion = BH.vion
        H.vext = BH.vext
        H.vnp = BH.vnp
        H.vnlmat = BH.vnlmatlist[ik]
        H.vnlsign = BH.vnlsignlist[ik]
        H.rho = BH.rho
        H.ishybrid = BH.ishybrid
        H.vexx = BH.vexx
        H.wks = BH.wks
        H.ik = ik
        H.npsin = BH.nspin
        H.eband = BH.eband[ik]
        H.dv = BH.dv

        return H
