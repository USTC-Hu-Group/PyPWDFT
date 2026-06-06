# -*- coding: utf-8 -*-
"""
Created on Sun Jul  2 21:04:58 2023

@author: Jun Gao
"""

import numpy as np
from src.util.tools import islabel, flatten
from src.util.pypwdft_math import ifft3, fft3
from settings import kss


class Ksfft:
    """
    Fast Fourier transform object for PyPWDFT.

    constructs an inverse Fourier transform that converts Fourier coefficients
    of a wavefunction (saved as a vector) to a wavefunction in real space
    saved as a vector.

    Once constructed, F can be used as a matrix
        y = F * x
    gives the inverse Fourier transform of x
        x = F' * y;
    gives the Fourier transform of y

    F contains the volume factor

    Usage:
        F = Ksfft(mol);

        F = Ksfft(mol, ecut);

    """

    def __init__(self, mol=None, ecut=None):
        self.n1 = None
        self.n2 = None
        self.n3 = None
        self.idxnz = None
        self.forward = 1
        self.inverse = 0
        self.setup(mol, ecut)

    def setup(self, mol, ecut):
        if mol is None:
            return
        elif mol is not None and ecut is None:
            if mol.label not in ["Molecule", "Crystal"]:
                raise Exception("The input must be a Molecule object")

            self.n1 = mol.n1
            self.n2 = mol.n2
            self.n3 = mol.n3
            grid = mol.gridwfc
            self.vol = np.linalg.det(mol.supercell)
            self.idxnz = grid.idxnz
        elif mol is not None and ecut is not None:
            # TODO(Jun Gao): 似乎没有代码从这里经过，需要验证
            if mol.label not in ["Molecule", "Crystal"]:
                raise Exception("The input must be a Molecule object")

            if ecut - mol.ecutwfc < 1e-16:
                grid = mol.gridwfc
            elif ecut - mol.ecutrho < 1e-16:
                grid = mol.gridrho
            else:
                import warnings

                warnings.warn("! The ecut may be wrong")
                warnings.warn(
                    f"input ecut: {ecut}, mol.ecutwfc: {mol.ecutwfc}, mol.ecutrho: {mol.ecutrho}"
                )

            self.n1 = mol.n1
            self.n2 = mol.n2
            self.n3 = mol.n3

            self.vol = np.linalg.det(mol.supercell)
            self.idxnz = grid.idxnz
        else:
            raise Exception("Must have one arguement")

    def __mul__(F, X):
        """
        * 运算符重载
        """

        if kss.ISCUPY:
            import cupy as np
        else:
            import numpy as np

        idxnz = F.idxnz
        n1 = F.n1
        n2 = F.n2
        n3 = F.n3
        n123 = n1 * n2 * n3
        vol = F.vol

        if kss.FFT_OVERWRITE and kss.ISCUPY:
            x = X.copy()
        else:
            x = X

        xlabel = islabel(x)
        if xlabel == "NCT":

            nrows = x.shape[0]
            ncols = x.shape[1]

            if F.inverse:
                # IFFT: reciprocal space -> real space
                ng = max(idxnz.shape)
                if nrows != ng:
                    raise Exception(
                        f"the number of rows in x does not match with the KSFFT object, \
                            nrows = {nrows}, ng = {ng}"
                    )

                a1d = np.zeros(n123, dtype=np.complex128)
                y = np.zeros((n123, ncols), dtype=np.complex128)

                for j in range(ncols):
                    a1d[idxnz] = x[:, j]
                    f3d = ifft3(a1d.reshape((n1, n2, n3), order="f"))
                    y[:, j] = flatten(f3d)
                    a1d[idxnz] = 0

                # TODO(Jun Gao): 使用 *= 能节省内存/显存
                y *= (n123 / vol**0.5)

            elif F.forward:
                # FFT: real space -> reciprocal space
                ng = max(idxnz.shape)
                if nrows != n123:
                    raise Exception(
                        f"the number of rows in x does not match with the KSFFT object, \
                            nrows = {nrows}, nr = {n123}"
                    )

                y = np.zeros((ng, ncols), dtype=np.complex128)

                for j in range(ncols):
                    y[:, j] = flatten(
                        fft3(x[:, j].reshape((n1, n2, n3), order="f"))
                    )[idxnz]

                # TODO(Jun Gao): 使用 *= 能节省内存/显存
                y *= (vol**0.5 / n123)

            else:
                raise Exception(
                    "KSFFT: something wrong with the FFT configuration"
                )

        else:
            raise Exception("KSFFT must be applied to numeric data")

        return y

    @property
    def T(self):
        """
        Use to indicate the Fourier transform is a forward transform
        from real space to reciprocal space.

        Usage:
            F.T
        """

        X = copy_ksfft(self)

        if X.forward:
            X.forward = 0
            X.inverse = 1
        elif X.inverse:
            X.inverse = 0
            X.forward = 1
        else:
            raise Exception(
                "not sure which direction the original transform goes"
            )

        return X


def copy_ksfft(F):
    from settings import kss

    if kss.ISDEEPCOPY == 1:
        import copy

        return copy.deepcopy(F)

    else:
        f = Ksfft()
        f.n1 = F.n1
        f.n2 = F.n2
        f.n3 = F.n3
        f.idxnz = F.idxnz
        f.vol = F.vol
        f.forward = F.forward
        f.inverse = F.inverse

        return f
