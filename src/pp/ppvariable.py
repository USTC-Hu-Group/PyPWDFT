# -*- coding: utf-8 -*-
"""
Created on Sun May 21 19:12:37 2023

@author: Jun Gao
"""

import numpy as np
import warnings
from src.util.tools import Hprint, property_print, cupy_free_all_blocks
from src.util.constants import meDef
from src.pp.ppdata import Ppdata
from src.pp.pseudopotential import vloc2g, vnl2g
from settings import kss


class Ppvariable:
    """
    PPVARIABLE  Class for transformed pseudopotential data in G-space.

    Usage:

        var = PPVARIABLE(mol) reads the pseudopotential provided by users
        into PPDATA and transforms the data in real space to G-space.

    The PPVARIABLE class contains the following fields.
          Field       Explaination
        ----------------------------------------------------------
          vlocg    	 Local pseudopotential in G-space
          rhog        Density read from PpData in G-space
          vnltab      Non-local pseudopotential interpolation table
          vnlD        Square D matrix for non-local pseudopotential
          lll         The degree in the non-local pseudopotential
          venums      The numbers of valence electrons
          ppfunct       The functionals of the PpData

    """

    def __init__(self, mol):
        self.label = "Ppvariable"
        self.vlocg = None
        self.rhog = None
        self.vnltab = None
        self.vnlD = None
        self.lll = None
        self.venums = None
        self.ppfunct = None
        self.setup(mol)
        self.info_print

    def setup(self, mol):

        atoms = mol.atoms
        ntypes = mol.ntypes

        # Specify ecutwfc and ecutrho
        if mol.label == "Crystal":
            ecutwfc = (
                np.sqrt(mol.ecutwfc)
                + np.sqrt(
                    np.max(np.sum(mol.kpts**2, axis=1)) / (2 * meDef())
                )
            ) ** 2
        else:
            ecutwfc = mol.ecutwfc
        grid2 = mol.gridrho
        ng2 = grid2.ng
        gkk2 = grid2.gkk

        if kss.ISCUPY:
            import cupy as cp

            self.vlocg = cp.zeros((ng2, ntypes))
            self.rhog = cp.zeros((ng2, ntypes))
            self.venums = cp.zeros((1, ntypes))
        else:
            self.vlocg = np.zeros((ng2, ntypes))
            self.rhog = np.zeros((ng2, ntypes))
            self.venums = np.zeros((1, ntypes))

        self.vnltab = [0] * ntypes
        self.vnlD = [0] * ntypes
        self.lll = [0] * ntypes
        self.ppfunct = mol.funct
        self.ppfile = [0] * ntypes

        for i in range(ntypes):
            pp = Ppdata(atom=atoms[i], ppfinfo=mol.ppfinfo)
            self.vlocg[:, i], self.rhog[:, i] = vloc2g(pp, gkk2)
            self.vnltab[i], self.vnlD[i] = vnl2g(pp, ecutwfc)
            if kss.MANUAL_CUPY_FREE:
                cupy_free_all_blocks()
            self.lll[i] = pp.nonloc["lll"].astype(int).flatten().tolist()
            self.venums[:, i] = pp.info["z_valence"]
            self.ppfile[i] = pp.ppfile
            if self.ppfunct is None:
                self.ppfunct = pp.info["functional"]
            elif self.ppfunct != pp.info["functional"]:
                warnings.warn(
                    "The functionals in pseudo potential"
                    " files are not consist with that specified "
                    " in input file"
                )
                self.ppfunct = pp.info["functional"]

        if kss.MANUAL_CUPY_FREE:
            cupy_free_all_blocks()

    @property
    def info_print(self):
        if kss.DETAIL_LEVEL >= 2:
            Hprint("print the Ppvariable information ...")
            property_print(self, ["ppfunct"])
            property_print(self, ["vlocg", "rhog", "venums"], "shape")
