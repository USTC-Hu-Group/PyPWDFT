# -*- coding: utf-8 -*-
"""
Created on Sun May 21 00:15:06 2023

@author: Jun Gao
"""

import numpy as np
from settings import kss
from src.util.tools import Hprint, n2c, meshgrid, property_print
from src.util.constants import meDef


class Ggrid:
    """
    GGRID is a class that defines the reciprocal space grid. The properties in the
    class are all protected, i.e., direct editing is prohibited.

    Usage:
       Grid = Ggrid() returns an empty frequency mask.

       Grid = Ggrid(molecule=mol) returns a frequency mask for the mol, which
       is an instance of Molecule class in PyPWDFT. The mask is associated
       with the mol with the same grid size and energy cut. Shift is not
       added.

       Grid = Ggrid(molecule=mol, ecut=ecut) returns a frequency mask for the mol
       with the same grid size but the given energy cut, ecut. Shift is
       not added.

       Grid = Ggrid(gx=gx, gy=gy, gz=gz, ecut=ecut) returns a frequency mask for
       locations (gx,gy,gz) with the given energy cut. Shift is not added.

    The Ggrid class contains the following fields.
        Field       Explaination
      ----------------------------------------------------------
        ecut         Energy cut.
        ng           Number of the valid points.
        idxnz        List of valid indices w.r.t the original index
                     list.
        gkk          An array of the distance square of the valid
                     points in G-space.
        gkx,gky,gkz  Arraies of (x,y,z)-value of the valid points in
                     G-space

    """

    def __init__(self, **kwargs):
        """
        1--kwargs：
        2--kwargs：molecule
        3--kwargs：molecule；ecut
        4--kwargs：gx; gy; gz; ecut
        """

        self.label = "Ggrid"
        self.ecut = None
        self.ng = None
        self.idxnz = None
        self.gkk = None
        self.gkx = None
        self.gky = None
        self.gkz = None
        self.setup(**kwargs)

    def setup(self, **kwargs):
        # Input process
        keys = kwargs.keys()
        if len(keys) == 0:
            return

        if "molecule" in keys:
            mol = kwargs["molecule"]
            if "ecut" in keys:
                Gecut = kwargs["ecut"]
            else:
                Gecut = mol.ecutwfc

            # ---------------------------------------------------------
            # Reduce duplicate instantiated objects
            if mol.gridwfc is not None and mol.gridrho is not None:
                if Gecut == mol.gridwfc.ecut and [mol.n1, mol.n2, mol.n3] == [
                    mol.gridwfc.n1,
                    mol.gridwfc.n2,
                    mol.gridwfc.n3,
                ]:
                    raise Exception(
                        "You should call the mol.gridwfc directly \
                                    instead of Ggrid(molecule=...,ecut=...)"
                    )
                elif Gecut == mol.gridrho.ecut and [
                    mol.n1,
                    mol.n2,
                    mol.n3,
                ] == [mol.gridwfc.n1, mol.gridwfc.n2, mol.gridwfc.n3]:
                    raise Exception(
                        "You should call the mol.gridrho directly \
                                    instead of Ggrid(molecule=...,ecut=...)"
                    )
            # ---------------------------------------------------------
            self.n1, self.n2, self.n3 = mol.n1, mol.n2, mol.n3

            pregkx, pregky, pregkz = meshgrid(self.n1, self.n2, self.n3)

            C = mol.supercell

        elif "gx" in keys and "gy" in keys and "gz" in keys and "ecut" in keys:
            pregkx = kwargs["gx"]
            pregky = kwargs["gy"]
            pregkz = kwargs["gz"]
            Gecut = kwargs["ecut"]
        else:
            raise Exception("! Wrong input for Ggrid.setup :: Invalid input")

        # Construction of Ggrid from Molecule
        self.ecut = Gecut
        xyz = np.vstack((pregkx, pregky, pregkz)).T
        Creci = 2 * np.pi * np.linalg.inv(C).T
        kkxyz = np.dot(xyz, Creci)
        kk = np.sum((kkxyz * kkxyz), axis=1)
        idxnz = np.where(kk <= self.ecut * 2 * meDef())[0]
        self.idxnz = idxnz
        self.ng = len(self.idxnz)
        if kss.ISCUPY:
            self.gkk = n2c(kk[self.idxnz])
            self.gkx = n2c(kkxyz[self.idxnz, 0])
            self.gky = n2c(kkxyz[self.idxnz, 1])
            self.gkz = n2c(kkxyz[self.idxnz, 2])
        else:
            self.gkk = kk[self.idxnz]
            self.gkx = kkxyz[self.idxnz, 0]
            self.gky = kkxyz[self.idxnz, 1]
            self.gkz = kkxyz[self.idxnz, 2]

    @property
    def info_print(self):
        if kss.DETAIL_LEVEL >= 2:
            Hprint("print the Ggrid information ... (ecutwfc or ecutrho)")
            property_print(self, ["ecut", "ng"])
        if kss.DETAIL_LEVEL >= 3:
            property_print(
                self, ["idxnz", "gkk", "gkx", "gky", "gkz"], "shape"
            )
        if kss.DETAIL_LEVEL >= 4:
            property_print(self, ["idxnz", "gkk", "gkx", "gky", "gkz"])
