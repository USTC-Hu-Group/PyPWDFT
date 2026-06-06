# -*- coding: utf-8 -*-
"""
Created on Sat May 20 17:23:06 2023

@author: Jun Gao
"""

import numpy
from src.util.tools import (
    sym2num,
    num2sym,
    atominfo,
    Hprint,
    property_print,
)
from settings import kss


class Atom:
    """
    ATOM PyPWDFT class for atom

    Usage:
        a = ATOM(asym) returns a atom class of the given atom symbol.

        a = ATOM(anum) returns a atom class of the given atom number.

    The atom class contains the following fields.
      Field     Explaination
    ----------------------------------------------------------
      symbol    Atom symbol
      anum      Atom number
      amass     Atom mass
      venum     Number of valence electrons
      iloc      TBA
      occs      TBA
      occp      TBA
      occd      TBA
      iso       TBA
      ic        TBA
      isref     TBA
      ipref     TBA
      idref     TBA

    """

    def __init__(self, asym):
        self.label = "Atom"
        self.symbol = None
        self.anum = None
        self.amass = None
        self.venum = None
        self.iloc = None
        self.occs = None
        self.occp = None
        self.occd = None
        self.iso = None
        self.ic = None
        self.isref = None
        self.ipref = None
        self.idref = None
        self.setup(asym)

    def setup(self, asym):
        if isinstance(asym, (int, numpy.integer)):
            num = asym
        else:
            num = sym2num(asym)
        self.anum = num
        self.symbol = num2sym(num)
        atominfo(self, num)

    @property
    def info_print(self):
        if kss.DETAIL_LEVEL >= 2:
            Hprint("print the Atom information ...")
            property_print(self, ["symbol", "anum", "amass", "venum"])
        if kss.DETAIL_LEVEL >= 3:
            property_print(
                self,
                [
                    "iloc",
                    "occs",
                    "occp",
                    "occd",
                    "iso",
                    "ic",
                    "isref",
                    "ipref",
                    "idref",
                ],
            )
