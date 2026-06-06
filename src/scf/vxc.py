# -*- coding: utf-8 -*-
"""
Created on Thu May 25 22:29:18 2023

@author: Jun Gao
"""

import numpy as np
import time
from src.scf.iteraux import getgradrho
from src.util.constants import e2Def
from src.util.pypwdft_math import fft3, ifft3
from src.util.tools import c2n, n2c, cupy_free_all_blocks
from settings import kss


def VxcHSE06(mol, rho):
    """
    returns the HSE06 exchange correlation of the rho.
    """

    from settings import kss

    if kss.ISCUPY:
        import cupy as np
    else:
        import numpy as np

    e2 = e2Def()
    grho, grho2 = getgradrho(mol, rho)
    if kss.MANUAL_CUPY_FREE:
        cupy_free_all_blocks()

    vxc = np.zeros_like(rho, order="f")
    uxc = np.zeros_like(rho, order="f")
    uxcsr = np.zeros_like(rho, order="f")
    h2xc = np.zeros_like(rho, order="f")

    idxxc = np.abs(rho) > 1e-10
    rhoxc = np.abs(rho[idxxc])

    rs = np.power(((3 / (4 * np.pi)) / rhoxc), 1 / 3)
    vx, ux = VExchange_sla(rs)
    vc, uc = VCorrelation_pw(rs)

    vxc[idxxc] = e2 * (vx + vc)
    uxc[idxxc] = e2 * (ux + uc)

    idxcxc = np.logical_and(np.abs(rho) > 1e-6, grho2 > 1e-10)
    if np.count_nonzero(idxcxc):
        rhocxc = np.abs(rho[idxcxc])
        grho2cxc = grho2[idxcxc]

        v1gcx, v2gcx, ugcx = VGCExchange_pbx(rhocxc, grho2cxc)
        uxcsr[idxcxc], v1gcxsr, v2gcxsr = VGCExchange_pbxsr(rhocxc, grho2cxc)
        v1gcx = v1gcx - 0.25 * v1gcxsr
        v2gcx = v2gcx - 0.25 * v2gcxsr
        v1gcc, v2gcc, ugcc = VGCCorrelation_pbc(rhocxc, grho2cxc)

        vxc[idxcxc] = vxc[idxcxc] + e2 * (v1gcx + v1gcc)
        # TODO(Jun Gao): 如果修改 VGCExchange_pbx 的返回值，这里需要更改为 (ugcx/rhocxc + ugcc)
        uxc[idxcxc] = uxc[idxcxc] + e2 * (ugcx + ugcc)

        h2xc[idxcxc] = e2 * (v2gcx + v2gcc)

    h2xc = np.expand_dims(h2xc, axis=3)
    h2xcgrho2 = np.tile(h2xc, (1, 1, 1, 3)) * grho

    n1 = mol.n1
    n2 = mol.n2
    n3 = mol.n3

    grid2 = mol.gridrho
    idxnz2 = grid2.idxnz
    gkx2 = grid2.gkx
    gky2 = grid2.gky
    gkz2 = grid2.gkz

    if not kss.UNIFY_FFT_3D:
        hxc2g = fft3(h2xcgrho2).reshape((n1 * n2 * n3, 3), order="f")
    else:
        hxc2g = np.zeros((n1, n2, n3, 3), dtype=np.complex128)
        for i in range(3):
            hxc2g[:, :, :, i] = fft3(h2xcgrho2[:, :, :, i])
        hxc2g = hxc2g.reshape((n1 * n2 * n3, 3), order="f")

    gaux = 1j * (
        hxc2g[idxnz2, 0] * gkx2
        + hxc2g[idxnz2, 1] * gky2
        + hxc2g[idxnz2, 2] * gkz2
    )
    gauxfull = np.zeros((n1 * n2 * n3, 1), order="f")
    gauxfull[idxnz2] = gaux.reshape(-1, 1)
    v2xc = np.real(ifft3(np.reshape(gauxfull, (n1, n2, n3), order="f")))

    vxc = vxc - v2xc

    return vxc, uxc, rho, uxcsr


def VxcPBE(mol, rho):
    """
    returns the PBE exchange correlation
    """

    from settings import kss

    if kss.ISCUPY:
        import cupy as np
    else:
        import numpy as np

    e2 = e2Def()

    # grho 4-D; grho2 3-D
    grho, grho2 = getgradrho(mol, rho)
    if kss.MANUAL_CUPY_FREE:
        cupy_free_all_blocks()

    vxc = np.zeros(rho.shape, order="f")
    uxc = np.zeros(rho.shape, order="f")

    idxxc = (np.abs(rho) > 1e-10)
    rhoxc = np.abs(rho[idxxc])

    rs = ((3 / (4 * np.pi)) / rhoxc) ** (1 / 3)
    vx, ux = VExchange_sla(rs)
    vc, uc = VCorrelation_pw(rs)

    vxc[idxxc] = e2 * (vx + vc)
    uxc[idxxc] = e2 * (ux + uc)

    idxcxc = (np.abs(rho) > 1e-6) & (grho2 > 1e-10)
    rhocxc = np.abs(rho[idxcxc])
    grho2cxc = grho2[idxcxc]

    v1gcx, v2gcx, ugcx = VGCExchange_pbx(rhocxc, grho2cxc)
    v1gcc, v2gcc, ugcc = VGCCorrelation_pbc(rhocxc, grho2cxc)

    vxc[idxcxc] = vxc[idxcxc] + e2 * (v1gcx + v1gcc)
    # TODO(Jun Gao): 如果修改 VGCExchange_pbx 的返回值，这里需要更改为 (ugcx/rhocxc + ugcc)
    uxc[idxcxc] = uxc[idxcxc] + e2 * (ugcx + ugcc)

    h2xc = np.zeros(rho.shape, order="f")
    h2xc[idxcxc] = e2 * (v2gcx + v2gcc)

    h2xc = np.expand_dims(h2xc, axis=3)
    h2xcgrho2 = np.tile(h2xc, (1, 1, 1, 3)) * grho

    n1 = mol.n1
    n2 = mol.n2
    n3 = mol.n3
    grid2 = mol.gridrho
    idxnz2 = grid2.idxnz
    gkx2 = grid2.gkx
    gky2 = grid2.gky
    gkz2 = grid2.gkz

    if not kss.UNIFY_FFT_3D:
        hxc2g = fft3(h2xcgrho2).reshape((n1 * n2 * n3, 3), order="f")
    else:
        hxc2g = np.zeros((n1, n2, n3, 3), dtype=np.complex128)
        for i in range(3):
            hxc2g[:, :, :, i] = fft3(h2xcgrho2[:, :, :, i])
        hxc2g = hxc2g.reshape((n1 * n2 * n3, 3), order="f")

    gaux = 1j * (
        hxc2g[idxnz2, 0] * gkx2
        + hxc2g[idxnz2, 1] * gky2
        + hxc2g[idxnz2, 2] * gkz2
    )
    gauxfull = np.zeros((n1 * n2 * n3, 1), dtype=np.complex128)
    gauxfull[idxnz2] = gaux.reshape((-1, 1))
    v2xc = ifft3(gauxfull.reshape((n1, n2, n3), order="f")).real

    vxc = vxc - v2xc

    return vxc, uxc, rho


def VxcPZ(mol, rho):
    """
    returns the PZ exchange correlation of the rho.
    """

    e2 = e2Def()

    vxc = np.zeros_like(rho, order="f")
    uxc = np.zeros_like(rho, order="f")

    idxxc = rho > 1e-10
    rhoxc = rho[idxxc]

    rs = ((3 / (4 * np.pi)) / rhoxc) ** (1 / 3)
    vx, ux = VExchange_sla(rs)
    vc, uc = VCorrelation_pz(rs)

    vxc[idxxc] = e2 * (vx + vc)
    uxc[idxxc] = e2 * (ux + uc)
    return vxc, uxc, rho


def VExchange_sla(rs):
    """
    returns the Slater exchange with alpha=2/3 of the rs = (3/4*pi/rho)^(1/3).
    """

    falpha = -0.458165293283143

    vx = 4 / 3 * falpha / rs
    ux = falpha / rs

    return vx, ux


def VCorrelation_pw(rs):
    """
    returns the Perdew-Wang correlation of the rs = (3/4*pi/rho)^(1/3).
    """

    a = 0.031091
    a1 = 0.21370
    b1 = 7.5957
    b2 = 3.5876
    b3 = 1.6382
    b4 = 0.49294

    rs12 = np.sqrt(rs)
    rs32 = rs * rs12
    rs2 = rs**2
    om = 2 * a * (b1 * rs12 + b2 * rs + b3 * rs32 + b4 * rs2)
    dom = 2 * a * (0.5 * b1 * rs12 + b2 * rs + 1.5 * b3 * rs32 + 2 * b4 * rs2)
    olog = np.log(1 + 1 / om)
    uc = -2 * a * (1 + a1 * rs) * olog
    vc = -2 * a * (1 + 2 / 3 * a1 * rs) * olog - 2 / 3 * a * (
        1 + a1 * rs
    ) * dom / (om * (om + 1))

    return vc, uc


def VGCExchange_pbx(rho, grho2):
    """
    returns the PBE exchange gradient correction of the rho and the gradient
    square of rho.
    """

    c1 = 0.75 / np.pi
    c2 = 3.093667726280136
    c5 = 4 / 3

    k = 0.804
    if kss.isopensource:
        mu = 0.21951
    else:
        mu = 0.2195149727645171

    agrho = np.sqrt(grho2)
    kf = c2 * rho ** (1 / 3)
    dsg = 0.5 / kf
    s1 = agrho * dsg / rho

    # Energy
    f2 = 1 + s1 * s1 * mu / k
    fx = k - k / f2

    exunif = -c1 * kf
    ugcx = exunif * fx

    # Potential
    dxunif = exunif / 3

    dfx = 2 * mu * s1 / (f2**2)
    v1gcx = ugcx + dxunif * fx - exunif * dfx * c5 * s1
    v2gcx = exunif * dfx * dsg / agrho

    return v1gcx, v2gcx, ugcx


def VGCCorrelation_pbc(rho, grho2, ec=None, vc=None):
    """
    returns the PBE correlation gradient correction of the rho and the gradient
    square of rho.
    """

    if kss.isopensource:
        ga = 0.031091
        be = 0.066725
    else:
        ga = 0.03109069086965
        be = 0.06672455060314922

    xkf = 1.919158292677513
    xks = 1.128379167095513

    if ec is None and vc is None:
        rs = ((3 / (4 * np.pi)) / rho) ** (1 / 3)
        vc, ec = VCorrelation_pw(rs)

    ks = xks * np.sqrt(xkf / rs)
    t2 = grho2 / (2 * ks * rho) ** 2
    expe = np.exp(-ec / ga)
    af = be / ga * (1 / (expe - 1))
    bf = expe * (vc - ec)
    y = af * t2
    xy = (1 + y) / (1 + y + y * y)
    qy = y * y * (2 + y) / (1 + y + y * y) ** 2
    s1 = 1 + be / ga * t2 * xy
    h0 = ga * np.log(s1)
    dh0 = be * t2 / s1 * (-7 / 3 * xy - qy * (af * bf / be - 7 / 3))
    ddh0 = be / (2 * ks * ks * rho) * (xy - qy) / s1

    ugcc = h0
    v1gcc = h0 + dh0
    v2gcc = ddh0
    return v1gcc, v2gcc, ugcc


def VGCExchange_pbxsr(rho, grho2, omega=None):
    """
    returns the short range PBE exchange gradient correction of the rho and the
    gradient square of rho.
    """

    if omega is None:
        omega = 0.106

    if kss.ISNUMBA:
        from src.scf.pbexsrF import pbexsrF as xsr

        info1 = "pbexsrF"  # for-loops
    else:
        from src.scf.pbexsrV import pbexsrV as xsr

        info1 = "pbexsrV"  # vectorized

    info2 = "CuPy" if kss.ISCUPY else "NumPy"

    if kss.ISNUMBA and kss.ISCUPY:
        print(
            "!!! VGCExchange_pbxsr::It is recommended to use numba=0 when cupy=1"
        )
        rho = c2n(rho)
        grho2 = c2n(grho2)

    if not kss.ISNUMBA and not kss.ISCUPY:
        print(
            "!!! VGCExchange_pbxsr::It is recommended to use numba=1 when cupy=0"
        )

    stime = time.time()
    ugcxsr, v1gcxsr, v2gcxsr = xsr(rho, grho2, omega)
    etime = time.time()

    if kss.ISNUMBA and kss.ISCUPY:
        ugcxsr = n2c(ugcxsr)
        v1gcxsr = n2c(v1gcxsr)
        v2gcxsr = n2c(v2gcxsr)

    print(f"!!! Time for {info1}-{info2} is {(etime - stime): .4f} s")

    return ugcxsr, v1gcxsr, v2gcxsr


def VCorrelation_pz(rs):
    """
    returns the Perdew-Zunger correlation of the rs = (3/4*pi/rho)^(1/3).
    """

    a = 0.0311
    b = -0.048
    c = 0.0020
    d = -0.0116
    gc = -0.1423
    b1 = 1.0529
    b2 = 0.3334

    vc = np.zeros_like(rs, order="f")
    uc = np.zeros_like(rs, order="f")

    # high density formula
    idxl = rs < 1
    rsl = rs[idxl]
    lnrs = np.log(rsl)
    uc[idxl] = a * lnrs + b + c * rsl * lnrs + d * rsl
    vc[idxl] = (
        a * lnrs + (b - a / 3) + 2 / 3 * c * rsl * lnrs + (2 * d - c) / 3 * rsl
    )

    # interpolation formula
    idxg = rs >= 1
    rsg = rs[idxg]
    rs12 = np.sqrt(rsg)
    ox = 1 + b1 * rs12 + b2 * rsg
    dox = 1 + 7 / 6 * b1 * rs12 + 4 / 3 * b2 * rsg
    uc[idxg] = gc / ox
    vc[idxg] = uc[idxg] * dox / ox

    return vc, uc
