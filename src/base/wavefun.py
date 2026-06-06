# -*- coding: utf-8 -*-
"""
Created on Sat May 27 15:21:09 2023

@author: Jun Gao
"""

import numpy as np
from settings import kss
from src.util.tools import islabel, n2c, array_reshape, cupy_free_all_blocks
from src.util.pypwdft_math import ifft3, fft3, qr


class Wavefun:
    """
     WAVEFUN PyPWDFT class for wave function

     Usage:
        X = Wavefun() returns an empty wave function.

        X = Wavefun(n1=n1, n2=n2, n3=n3) returns a zero wave function with size n1
        by n2 by n3.

        X = Wavefun(n1=n1, n2=n2, n3=n3, ncols=ncols) returns ncols zero wave functions with
        size n1 by n2 by n3.

        X = Wavefun(psi=X.psi) constructs wave functions by cells of 3D array
        psi.

        X = Wavefun(psi=X.psi, n1=n1, n2=n2, n3=n3) returns ncols wave functions with
        size n1 by n2 by n3 and filled by psi.

        X = Wavefun(psi=X.psi, n1=n1, n2=n2, n3=n3, idxnz=idxnz) constructs compact wave functions
        by the psi with size n1 by n2 by n3. And idxnz indicates the
        indices for non-zero entries.

    The Wavefun class contains the following fields.
        Field       Explaination
      ----------------------------------------------------------
        n1,n2,n3    Number of discretization points in each dimension
        nrows       Number of rows in the wave function
        ncols       Number of columns in the wave function
        idxnz       Indices for non-zero entries in the n1,n2,n3
        iscompact   Indicator for compact format storage
        trans       Indicator for transpose
        psi         2D data matrix storing each wave function in each column
        occ         Occupation rate

    """

    def __init__(self, **kwargs):
        """
        1--kwargs:
        2--kwargs: psi
        3--kwargs: n1, n2, n3
        4--kwargs: n1, n2, n3, ncols
        5--kwargs: n1, n2, n3, psi
        6--kwargs: n1, n2, n3, psi, idxnz
        7--kwargs: n1, n2, n3, psi, idxnz, iscompact, trans, occ
        """

        self.label = "Wavefun"
        self.n1 = 0
        self.n2 = 0
        self.n3 = 0
        self.idxnz = None
        self.iscompact = 0
        self.trans = 0
        self.psi = None
        self.occ = None
        self.setup(**kwargs)

    def setup(self, **kwargs):
        keys = kwargs.keys()

        if len(keys) == 0:
            return
        elif len(keys) == 1:
            if "psi" in keys:
                Xin = kwargs["psi"]
                if not isinstance(Xin, list):
                    if len(Xin.shape) == 3:
                        self.n1, self.n2, self.n3 = Xin.shape
                        self.psi = Xin.flatten(order="f")
                    elif len(Xin.shape) == 4:
                        self.n1, self.n2, self.n3, ncols = Xin.shape
                        nrows = self.n1 * self.n2 * self.n3
                        self.psi = Xin.resahpe((nrows, ncols), order="f")
                else:
                    raise Exception("! psi is list")
            else:
                raise Exception("! Wrong input for Wavefun.setup :: psi")

        elif len(keys) == 3:
            if "n1" in keys and "n2" in keys and "n3" in keys:
                self.n1 = kwargs["n1"]
                self.n2 = kwargs["n2"]
                self.n3 = kwargs["n3"]
            else:
                raise Exception("! Wrong input for Wavefun.setup :: n1,n2,n3")

        elif len(keys) == 4:
            if "psi" in keys:
                self.n1 = kwargs["n1"]
                self.n2 = kwargs["n2"]
                self.n3 = kwargs["n3"]
                self.psi = kwargs["psi"]
            elif "ncols" in keys:
                self.n1 = kwargs["n1"]
                self.n2 = kwargs["n2"]
                self.n3 = kwargs["n3"]
                nrows = self.n1 * self.n2 * self.n3
                ncols = kwargs["ncols"]
                if kss.ISCUPY:
                    import cupy as np
                else:
                    import numpy as np

                self.psi = np.zeros((nrows, ncols), order="f")
            else:
                raise Exception(
                    "! Wrong input for Wavefun.setup :: psi or ncols"
                )

        elif len(keys) == 5:
            Xin = kwargs["psi"]
            self.n1 = kwargs["n1"]
            self.n2 = kwargs["n2"]
            self.n3 = kwargs["n3"]
            self.idxnz = kwargs["idxnz"]
            self.iscompact = 1
            if not isinstance(Xin, list):
                self.psi = Xin
            else:
                raise Exception("! psi is list")

        elif len(keys) == 8:
            self.n1 = kwargs["n1"]
            self.n2 = kwargs["n2"]
            self.n3 = kwargs["n3"]
            self.psi = kwargs["psi"]
            self.idxnz = kwargs["idxnz"]
            self.iscompact = kwargs["iscompact"]
            self.trans = kwargs["trans"]
            self.occ = kwargs["occ"]

        else:
            raise Exception("Wrong number of arguments")

    def __mul__(X, Y):
        """
        * 运算符重载
        """

        Xlabel = islabel(X)
        Ylabel = islabel(Y)

        if Xlabel == "Wavefun" and Ylabel == "Wavefun":
            Z = copy_w(X)
            Z.psi = X.psi * Y.psi
            return Z

        if Xlabel == "Wavefun" and Ylabel == "NCT":
            Z = copy_w(X)
            Z.psi = X.psi * Y
            return Z

    def __add__(X, Y):
        """
        + 运算符重载
        """

        Xlabel = islabel(X)
        Ylabel = islabel(Y)

        if Xlabel == "Wavefun" and Ylabel == "Wavefun":
            Z = copy_w(X)
            Z.psi = X.psi + Y.psi
            return Z

        if Xlabel == "Wavefun" and Ylabel == "NCT":
            Z = copy_w(X)
            Z.psi = X.psi + Y
            return Z

    def __sub__(X, l, num=0):
        """
        - 运算符重载
        num = 0 --> Wavefun-NCT
        num = 1 --> NCT-Wavefun
        """

        if isinstance(l, (list, tuple)):
            Y = l[0]
            num = l[1]
        else:
            Y = l

        Xlabel = islabel(X)
        Ylabel = islabel(Y)

        if Xlabel == "Wavefun" and Ylabel == "Wavefun":
            Z = copy_w(X)
            Z.psi = X.psi - Y.psi
            return Z

        if Xlabel == "Wavefun" and Ylabel == "NCT" and num == 0:
            Z = copy_w(X)
            Z.psi = X.psi - Y
            return Z

        if Xlabel == "Wavefun" and Ylabel == "NCT" and num == 1:
            Z = copy_w(X)
            Z.psi = Y - X.psi
            return Z

    def __truediv__(X, R):
        """
        / 运算符重载
        """

        Z = copy_w(X)
        Z.psi = X.psi / R

        return Z

    def __getitem__(X, S):
        """
        索引取值的重载
        """

        rows = S[0]
        cols = S[1]
        if isinstance(rows, slice):
            if rows == slice(None, None, None):
                len0 = 1
            else:
                if rows.step is None:
                    step = 1
                else:
                    step = rows.step
                len0 = len(np.arange(rows.start, rows.stop, step))

        Y = copy_w(X)
        Y.psi = X.psi[rows, cols]
        if X.iscompact:
            Y.idxnz = X.idxnz[rows]
        elif len0 < Y.n1 * Y.n2 * Y.n3:
            Y.iscompact = 1
            Y.idxnz = rows
        return Y

    def __setitem__(X, S, Y):
        """
        索引赋值的重载
        """

        rows = S[0]
        cols = S[1]

        if Y.psi.dtype == "complex" and X.psi.dtype != "complex":
            X.psi = X.psi.astype(np.complex128)
        Ylabel = islabel(Y)
        if Ylabel == "Wavefun":
            X.psi[rows, cols] = Y.psi
        else:
            X.psi[rows, cols] = Y

        return X

    def __pow__(X, p):
        """
        ** 运算符重载
        """

        Y = copy_w(X)
        Y.psi = X.psi**p
        return Y

    @property
    def T(self):
        """
        returns the conjugate transpose value of the wave function.

        Usage:
            X.T
        """

        Y = copy_w(self)
        Y.trans = self.trans == 0

        return Y


# ---------------------------------------------------------------------------
def copy_w(obj_w, isdeepcopy=None):
    """
    ISDEEPCOPY ==  2; 使用 copy.deepcopy 进行深拷贝
    ISDEEPCOPY ==  1; 使用 array.copy 进行深拷贝
    ISDEEPCOPY ==  0; 仅对序列数组进行深拷贝
    ISDEEPCOPY == -1; 引用赋值
    """

    if isdeepcopy is None:
        isdeepcopy = kss.ISDEEPCOPY

    if kss.ISCUPY:
        import cupy as np

        psi = n2c(obj_w.psi)
        idxnz = n2c(obj_w.idxnz)
    else:
        import numpy as np

        psi = obj_w.psi
        idxnz = obj_w.idxnz

    if isdeepcopy == 2:
        import copy

        return copy.deepcopy(obj_w)

    elif isdeepcopy == 1:
        psi_copy = np.copy(psi)
        try:
            idxnz_copy = np.copy(idxnz)
        except:
            idxnz_copy = None

        return Wavefun(
            n1=obj_w.n1,
            n2=obj_w.n2,
            n3=obj_w.n3,
            psi=psi_copy,
            idxnz=idxnz_copy,
            iscompact=obj_w.iscompact,
            trans=obj_w.trans,
            occ=obj_w.occ,
        )

    elif isdeepcopy == 0:

        try:
            idxnz_copy = np.copy(idxnz)
        except:
            idxnz_copy = None

        return Wavefun(
            n1=obj_w.n1,
            n2=obj_w.n2,
            n3=obj_w.n3,
            psi=psi,
            idxnz=idxnz_copy,
            iscompact=obj_w.iscompact,
            trans=obj_w.trans,
            occ=obj_w.occ,
        )

    elif isdeepcopy == -1:
        return Wavefun(
            n1=obj_w.n1,
            n2=obj_w.n2,
            n3=obj_w.n3,
            psi=psi,
            idxnz=idxnz,
            iscompact=obj_w.iscompact,
            trans=obj_w.trans,
            occ=obj_w.occ,
        )
    else:
        raise Exception(
            "!!! Parameter setting error in kss.ISDEEPCOPY or copy_w :: isdeepcopy"
        )


def ncols(X):
    """
    获取波函数的列数，即 band 的数目
    """

    if X.label == "Wavefun":
        w = X.psi.shape[1]
    else:
        w = [ncols(Y) for Y in X.wavefunlist]

    return w


def qr_w(X, n):
    """
    对波函数进行 QR 分解
    """

    if X.trans:
        Xpsi = X.psi.conj().T
        Q, Rmat = qr(Xpsi, n)
        R = copy_w(X)
        R.psi = Rmat.conj().T
        R.trans = 1
        return Q, R
    else:
        Xpsi = X.psi
        Qmat, R = qr(Xpsi, n)
        Q = copy_w(X)
        Q.psi = Qmat
        return Q, R


def bsxfun(X, Y, otype="times"):
    def bsxfun0(a, b, o):
        """
        bsxfun built-in function
        """
        a = array_reshape(a, "1dto2d")
        b = array_reshape(b, "1dto2d")

        if o == "times":
            c = a * b
        elif o == "divide":
            c = a / b
        elif o == "plus":
            c = a + b
        elif o == "minus":
            c = a - b

        return c

    Xlabel = islabel(X)
    Ylabel = islabel(Y)

    if Xlabel == "Wavefun" and Ylabel == "Wavefun":
        Z = copy_w(X)
        Z.psi = bsxfun0(X.psi, Y.psi, otype)
        return Z

    if Xlabel == "Wavefun" and Ylabel == "NCT":
        Z = copy_w(X)
        Z.psi = bsxfun0(X.psi, Y, otype)
        return Z

    if Xlabel == "NCT" and Ylabel == "Wavefun":
        Z = copy_w(Y)
        Z.psi = bsxfun0(X, Y.psi, otype)
        return Z

    if Xlabel == "NCT" and Ylabel == "NCT":
        Z = bsxfun0(X, Y, otype)
        return Z


def ifft3_w(x):

    if not kss.UNIFY_FFT_3D:
        X = copy_w(x)
        if kss.ISCUPY:
            import cupy as cp

            fpsi = cp.zeros((X.n1 * X.n2 * X.n3, ncols(X)), dtype=cp.complex128)
        else:
            fpsi = np.zeros((X.n1 * X.n2 * X.n3, ncols(X)), dtype=np.complex128)

        if X.iscompact:
            fpsi[X.idxnz, :] = X.psi
            fpsi = fpsi.reshape((X.n1, X.n2, X.n3, ncols(X)), order="f")
            X.idxnz = None
        else:
            fpsi = X.psi.reshape((X.n1, X.n2, X.n3, ncols(X)), order="f")

        fpsi = ifft3(fpsi)
        X.psi = fpsi.reshape((X.n1 * X.n2 * X.n3, ncols(X)), order="f")
        X.iscompact = 0

        del fpsi

        return X
    else:
        X = copy_w(x)
        if kss.ISCUPY:
            import cupy as cp

            fpsi = cp.zeros((X.n1 * X.n2 * X.n3, 1), dtype=cp.complex128)
        else:
            fpsi = np.zeros((X.n1 * X.n2 * X.n3, 1), dtype=np.complex128)

        if X.iscompact:
            fpsi[X.idxnz, 0] = X.psi
            fpsi = fpsi.reshape((X.n1, X.n2, X.n3), order="f")
            X.idxnz = None
        else:
            fpsi = X.psi.reshape((X.n1, X.n2, X.n3), order="f")

        fpsi = ifft3(fpsi)
        X.psi = fpsi.reshape((X.n1 * X.n2 * X.n3, 1), order="f")
        X.iscompact = 0

        del fpsi

        return X


def fft3_w(x):

    if not kss.UNIFY_FFT_3D:
        X = copy_w(x)
        if X.iscompact:
            if kss.ISCUPY:
                import cupy as np
            else:
                import numpy as np

            fpsi = np.zeros((X.n1 * X.n2 * X.n3, ncols(X)), dtype=np.complex128)
            fpsi[X.idxnz, :] = X.psi
            fpsi = fpsi.reshape((X.n1, X.n2, X.n3, ncols(X)), order="f")
            X.idxnz = None
        else:
            fpsi = X.psi.reshape((X.n1, X.n2, X.n3, ncols(X)), order="f")

        fpsi = fft3(fpsi)
        X.psi = fpsi.reshape((X.n1 * X.n2 * X.n3, ncols(X)), order="f")
        X.iscompact = 0

        del fpsi

        return X
    else:
        X = copy_w(x)
        if X.iscompact:
            if kss.ISCUPY:
                import cupy as np
            else:
                import numpy as np

            fpsi = np.zeros((X.n1 * X.n2 * X.n3, 1), dtype=np.complex128)
            fpsi[X.idxnz, 0] = X.psi
            fpsi = fpsi.reshape((X.n1, X.n2, X.n3), order="f")
            X.idxnz = None
        else:
            fpsi = X.psi.reshape((X.n1, X.n2, X.n3), order="f")

        fpsi = fft3(fpsi)
        X.psi = fpsi.reshape((X.n1 * X.n2 * X.n3, 1), order="f")
        X.iscompact = 0

        del fpsi

        return X


def compress(X, idxnz):
    X.idxnz = idxnz
    X.psi = X.psi[idxnz, :]
    X.iscompact = 1

    return X


def norm_w(X):
    if kss.ISCUPY:
        import cupy as np
    else:
        import numpy as np

    Xlabel = islabel(X)
    if Xlabel == "Wavefun":
        beta = np.linalg.norm(X.psi)
    elif Xlabel == "NCT":
        beta = np.linalg.norm(X)

    return beta


def abs_w(X):
    if kss.ISCUPY:
        import cupy as np
    else:
        import numpy as np

    Xlabel = islabel(X)
    if Xlabel == "Wavefun":
        Xabs = copy_w(X)
        Xabs.psi = np.abs(X.psi)
    elif Xlabel == "NCT":
        Xabs = np.abs(X)

    return Xabs


def dot_w(X, Y, num=0):
    """
    矩阵乘
    # num = 0 --> Wavefun*NCT
    # num = 1 --> NCT*Wavefun
    """

    from src.util.pypwdft_math import ks_dot

    Xlabel = islabel(X)
    Ylabel = islabel(Y)

    if Xlabel != "Wavefun":
        raise Exception("The first parameter must be Wavefun")

    if Xlabel == "Wavefun" and Ylabel == "Wavefun":
        if X.trans:
            Xpsi = X.psi.conj().T
        else:
            Xpsi = X.psi

        if Y.trans:
            Ypsi = Y.psi.conj().T
        else:
            Ypsi = Y.psi

        Z = ks_dot(Xpsi, Ypsi)
        return Z

    elif Xlabel == "Wavefun" and Ylabel == "NCT" and num == 0:
        if X.trans:
            Z = ks_dot(X.psi.conj().T, Y)
        else:
            Z = copy_w(X)
            Z.psi = ks_dot(X.psi, Y)

        return Z

    elif Xlabel == "Wavefun" and Ylabel == "NCT" and num == 1:
        if X.trans:
            Z = copy_w(X)
            Z.psi = ks_dot(X.psi, Y.conj().T)
        else:
            if isinstance(Y, (int, complex, float)):
                Z = copy_w(X)
                Z.psi = ks_dot(Y, X.psi)
            else:
                Z = ks_dot(Y, X.psi)

        return Z


def div_w(X, R):
    if kss.ISCUPY:
        import cupy as np
    else:
        import numpy as np

    Z = copy_w(X)
    # TODO(Jun Gao): 这里处理 complex128 类型的数组应该使用 np.linalg.solve(R.conj().T, X.psi.conj().T).conj().T
    # 但是使用 np.linalg.solve(R.T, X.psi.T).T 也是等价的
    Z.psi = np.linalg.solve(R.T, X.psi.T).T

    return Z


def sum_w(X, num=1):
    # axis = 0 --> 每列加和 ；axis = 1 --> 每行加和

    if kss.ISCUPY:
        import cupy as np
    else:
        import numpy as np

    Xlabel = islabel(X)
    
    if Xlabel == "Wavefun":
        X_2d = array_reshape(X.psi, "1dto2d")
    else:
        X_2d = array_reshape(X, "1dto2d")
    
    if X_2d.shape[num] == 1:
        beta = array_reshape(X_2d, "2dto1d")
    else:
        beta = np.sum(X_2d, axis=num)

    return beta


def conj_w(X):
    Xconj = copy_w(X)
    Xconj.psi = X.psi.conj()

    return Xconj


def horzcat_w(X, Y, Z=None):

    Xlabel = islabel(X)
    Ylabel = islabel(Y)

    if Z is None:
        if Xlabel == "Wavefun" and Ylabel == "Wavefun":
            if kss.ISCUPY:
                import cupy as cp

                psi = cp.hstack((X.psi, Y.psi))
            else:
                psi = np.hstack((X.psi, Y.psi))
            if X.iscompact:
                Z = Wavefun(n1=X.n1, n2=X.n2, n3=X.n3, psi=psi, idxnz=X.idxnz)
            else:
                Z = Wavefun(n1=X.n1, n2=X.n2, n3=X.n3, psi=psi)

            Z.trans = X.trans
            return Z

        elif Xlabel == "NCT" and Ylabel == "NCT":
            if kss.ISCUPY:
                import cupy as cp

                Z = cp.hstack((X, Y))
            else:
                Z = np.hstack((X, Y))
            return Z
    else:
        if kss.ISCUPY:
            import cupy as cp

            psi = cp.hstack((X.psi, Y.psi, Z.psi))
        else:
            psi = np.hstack((X.psi, Y.psi, Z.psi))
        if X.iscompact:
            Z = Wavefun(n1=X.n1, n2=X.n2, n3=X.n3, psi=psi, idxnz=X.idxnz)
        else:
            Z = Wavefun(n1=X.n1, n2=X.n2, n3=X.n3, psi=psi)

        Z.trans = X.trans
        return Z
