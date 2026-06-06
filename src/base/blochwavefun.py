# -*- coding: utf-8 -*-
"""
Created on Sat May 27 15:14:03 2023

@author: Jun Gao, Lizhong Fu
"""

import numpy as np
from src.base.wavefun import Wavefun, copy_w
from src.base.wavefun import ncols


class BlochWavefun:
    """
     BLOCHWAVEFUN PyPWDFT class for Bloch wave function

     Usage:
        X = BlochWavefun(psi=psi) constructs Bloch wave functions by cells of
        cells of 3D array psi. The first level of cell contains different
        wave functions whereas the second level contains the number of
        columns for each wave functions.

        X = BlochWavefun(psi=psi, wks=wks) constructs Bloch wave functions with wks
        being the weights for each k-points.

        X = BlochWavefun(psi=psi, n1=n1, n2=n2, n3=n3) returns nkpts Bloch wave
        functions and each of which contains ncols wave functions of size n1 by n2
        by n3 and filled by psi.

        X = BlochWavefun(psi=psi, n1=n1, n2=n2, n3=n3, wks=wks) returns nkpts
        Bloch wave functions together with wks being the weights.

        X = BlochWavefun(psi=psi, n1=n1, n2=n2, n3=n3, idxnz=idxnz) constructs
        compact Bloch wave functions by the psi with size n1 by n2 by n3.
        And idxnz indicates the indices for non-zero entries. Note the length
        of idxnz must not equal to the number of k-points.

        X = BlochWavefun(psi=psi, n1=n1, n2=n2, n3=n3, idxnz=idxnz, wks=wks)
        constructs compact Bloch wave functions with wks being the weights for k-points.

    Remark: This BlochWavefun serves as a data container for wave functions.

    The Blochwavefun class contains the following fields.
        Field       Explaination
      ----------------------------------------------------------
        nkpts       Number of k-points
        wks         The weight for each k-potins
        wavefuncell Cell of wave functions
        nspin       Number of spins

    """

    def __init__(self, **kwargs):
        """
        1--kwargs:
        2--kwargs: psi
        3--kwargs: psi, wks
        4--kwargs: n1, n2, n3, psi
        5--kwargs: n1, n2, n3, psi, idxnz
        6--kwargs: n1, n2, n3, psi, wks
        7--kwargs: n1, n2, n3, psi, idxnz, wks
        8--kwargs: n1, n2, n3, psi, idxnz, wks, nspin
        """

        self.label = "BlochWavefun"
        self.nspin = 1
        self.nkpts = 0
        self.wks = None
        self.wavefunlist = []
        self.setup(**kwargs)

    def setup(self, **kwargs):
        keys = kwargs.keys()

        if len(keys) == 0:
            return
        elif len(keys) == 1:
            if "psi" in keys:
                Xin = kwargs["psi"]
                self.nkpts = len(Xin)
                self.wks = np.ones(self.nkpts)
                for ik in range(self.nkpts):
                    self.wavefunlist.append(Wavefun(psi=Xin[ik]))
            else:
                raise Exception("! Wrong input for Wavefun.setup :: psi")

        elif len(keys) == 2:
            if "psi" in keys:
                Xin = kwargs["psi"]
                self.nkpts = len(Xin)
                for ik in range(self.nkpts):
                    self.wavefunlist.append(Wavefun(psi=Xin[ik]))
            else:
                raise Exception("! Wrong input for Wavefun.setup :: psi")
            if "wks" in keys:
                self.wks = kwargs["wks"]

        elif len(keys) == 4:
            if "psi" in keys:
                n1 = kwargs["n1"]
                n2 = kwargs["n2"]
                n3 = kwargs["n3"]
                Xin = kwargs["psi"]
                self.nkpts = len(Xin)
                self.wks = np.ones(self.nkpts)
                for ik in range(self.nkpts):
                    self.wavefunlist.append(
                        Wavefun(psi=Xin[ik], n1=n1, n2=n2, n3=n3)
                    )
            else:
                raise Exception(
                    "! Wrong input for Wavefun.setup :: psi or ncols"
                )

        elif len(keys) == 5:
            Xin = kwargs["psi"]
            n1 = kwargs["n1"]
            n2 = kwargs["n2"]
            n3 = kwargs["n3"]
            self.nkpts = len(Xin)
            if "wks" in keys:
                self.wks = kwargs["wks"]
                for ik in range(self.nkpts):
                    self.wavefunlist.append(
                        Wavefun(psi=Xin[ik], n1=n1, n2=n2, n3=n3)
                    )
            elif "idxnz" in keys:
                idxnz = kwargs["idxnz"]
                self.wks = np.ones(self.nkpts)
                for ik in range(self.nkpts):
                    self.wavefunlist.append(
                        Wavefun(psi=Xin[ik], n1=n1, n2=n2, n3=n3, idxnz=idxnz)
                    )

        elif len(keys) == 6:
            Xin = kwargs["psi"]
            n1 = kwargs["n1"]
            n2 = kwargs["n2"]
            n3 = kwargs["n3"]
            idxnz = kwargs["idxnz"]
            self.wks = kwargs["wks"]
            self.nkpts = len(Xin)
            for ik in range(self.nkpts):
                self.wavefunlist.append(
                    Wavefun(psi=Xin[ik], n1=n1, n2=n2, n3=n3, idxnz=idxnz)
                )

        elif len(keys) == 7:
            Xin = kwargs["psi"]
            n1 = kwargs["n1"]
            n2 = kwargs["n2"]
            n3 = kwargs["n3"]
            idxnz = kwargs["idxnz"]
            self.wks = kwargs["wks"]
            self.nspin = kwargs["nspin"]
            self.nkpts = len(Xin)
            if self.nspin != 2:
                for ik in range(self.nkpts):
                    self.wavefunlist.append(
                        Wavefun(psi=Xin[ik], n1=n1, n2=n2, n3=n3, idxnz=idxnz)
                    )
            else:
                # TODO(Jun Gao): 此版本未考虑自旋
                raise Exception("! nspin need to be equal to 1")

        else:
            raise Exception("Wrong number of arguments")

    def __getitem__(BX, S):
        if isinstance(S, int):
            ik = S
        else:
            raise Exception(
                f"! Wrong input for BlochWavefun[], type({S}) != int"
            )

        X = copy_w(BX.wavefunlist[ik])
        X.ik = ik
        X.wks = BX.wks

        return X

    def __setitem__(BX, S, X):
        if isinstance(S, int):
            ik = S
        else:
            raise Exception(
                f"! Wrong input for BlochWavefun[] = Wavefun, type({S}) != int"
            )

        BX.wavefunlist[ik] = X

        return BX


def assignoccs(BX, occs):
    """
    assigns the occupation rate to each of the Bloch wave functions.
    """

    if isinstance(occs, list):
        for it in range(BX.nkpts):
            BX.wavefunlist[it].occ = occs[it]
    else:
        idx = np.array([-1])
        for it in range(BX.nkpts):
            idx = idx[-1] + range(1, 1 + ncols(BX.wavefunlist[it]))
            BX.wavefunlist[it].occ = occs[idx]
    return BX
