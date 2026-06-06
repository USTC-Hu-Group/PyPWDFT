# -*- coding: utf-8 -*-
"""
Created on Mon May 22 23:53:57 2023

@author: Jun Gao; Lizhong Fu
"""

import numpy as np
from settings import kss
from src.base.molecule import Molecule
from src.util.tools import meshgrid, n2c, Hprint, property_print


class Crystal(Molecule):
    """
    CRYSTAL PyPWDFT class for crystal

    Usage:

        cry = Crystal(supercell=C, atomlist=atomlist0, xyzlist=xyzlist,
                       ecutwfc=5, name='SiH4', autokpts=[2,2,2,0,0,0])

    The Crystal class contains the following fields.
        Field     Explaination
      ----------------------------------------------------------
        name        Crystal name
        supercell   The cell of the molecule
        atoms       The atom list for distinct atoms
        alist       List of atom indices in atoms
        natom       Total number of atoms
        ntypes      The number of species of atoms
        natoms      The number of atoms for each distinct type of atom
        xyzlist     The list of x,y,z positions of the atoms
        ecutwfc     Energy cut for wavefunction
        ecutrho     Energy cut for density and potential (4*ecutwfc)
        gridwfc     Grid corresponds to ecutwfc
        gridrho     Grid corresponds to ecutrho
        n1,n2,n3    Number of discretization points in each dimension
        vext        External potential on the molecule
        nspin       Number of spins
        temperature The temperature of the system
        vol         The volumn of the system
        nel         The number of electrons in the molecule
        smear       Broadening method for occupations
        nbnd        The number of states
        funct       Exchange-Correlation functional type
        xyzforce    Atomic force coordinates
        ppvar       a Ppvariable object
        ppfinfo     Pseudopotential file type
        kpts        The array of k-points
        nkpts       The number of k-points
        wks         The weights for k-points
        scfkpts     Used in hybrid functional band calculation

    """

    def __init__(self, **kwargs):
        """
        kwargs：

        Required:
            name; supercell; xyzlist; ecutwfc; atomlist; autokpts;

        optional:
            ecutrho; n1; n2; n3; vext; nspin; temperature; vol; nel;
            nbnd; funct; ppfinfo; wks
        """

        self.nkxyz = None
        self.kpts = None
        self.wks = None
        self.nkpts = 0
        self.scfkpts = None
        super().__init__(**kwargs)
        self.label = "Crystal"

    def setup(self, **kwargs):
        super().setup(**kwargs)

        keys = kwargs.keys()

        if "autokpts" in keys:
            autokpts = kwargs["autokpts"]
            if not isinstance(autokpts, np.ndarray):
                autokpts = np.array(autokpts)
            nkx = autokpts[0]
            nky = autokpts[1]
            nkz = autokpts[2]

            if autokpts.size == 3:
                skx = 0
                sky = 0
                skz = 0
            else:
                skx = autokpts[3]
                sky = autokpts[4]
                skz = autokpts[5]

            I, J, K = meshgrid(nkx, nky, nkz)
            pregkx = (I + skx) / nkx
            pregky = (J + sky) / nky
            pregkz = (K + skz) / nkz

            self.nkxyz = np.array([nkx, nky, nkz])
            self.kshift = np.array([skx, sky, skz])
            self.kpts = np.stack((pregkx, pregky, pregkz), axis=1)

    def finalize(self, **kwargs):
        super().finalize(**kwargs)

        keys = kwargs.keys()
        if self.kpts is None:
            self.kpts = np.zeros((1, 3))
        else:
            # NOTE: the transpose is very important.
            Creci = 2 * np.pi * np.linalg.inv(self.supercell).T
            self.kpts = np.dot(self.kpts, Creci)

        self.nkpts = self.kpts.shape[0]

        if "wks" in keys:
            wks = kwargs["wks"]
            if not isinstance(wks, np.ndarray):
                wks = np.array(wks)
            if wks.size != self.nkpts:
                raise Exception("! Wrong input for Crystal.setup :: wks")
            self.wks = wks
        else:
            self.wks = np.ones((self.nkpts, 1)) / self.nkpts

        if kss.ISCUPY:
            self.wks = n2c(self.wks)

        if self.label != "Crystal":
            self.label = "Crystal"

    @property
    def info_print(self):
        if kss.DETAIL_LEVEL >= 2:
            Hprint("print the Crystal information ...")
            property_print(
                self,
                [
                    "name",
                    "natom",
                    "supercell",
                    "xyzlist",
                    "ecutwfc",
                    "funct",
                    "nkpts",
                    "nkxyz",
                    "kshift",
                    "temperature",
                    "n1",
                    "n2",
                    "n3",
                    "nr",
                    "ng",
                    "ecutrho",
                    "nspin",
                    "nel",
                    "ppfinfo",
                ],
            )
        if kss.DETAIL_LEVEL >= 3:
            property_print(
                self,
                [
                    "ntypes",
                    "ecutrho",
                    "nspin",
                    "alist",
                    "natoms",
                    "vol",
                    "nel",
                    "kpts",
                    "wks",
                    "ppfinfo",
                ],
            )
            property_print(self, ["vext"], "shape")
