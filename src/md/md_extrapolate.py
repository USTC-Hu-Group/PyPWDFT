# -*- coding: utf-8 -*-
"""
Created on Sun Nov 30 13:40:45 2025

@author: Jun Gao
"""

from settings import kss
from src.util.pypwdft_math import qr


def md_extrapolate_rho(**kwargs):
    keys = kwargs.keys()

    if "iter_ion" in keys:
        iter_ion = kwargs["iter_ion"]
    else:
        raise Exception("! Wrong in md_extrapolate_rho :: iter_ion")

    if "info_his" in keys:
        info_his = kwargs["info_his"]
    else:
        raise Exception("! Wrong in md_extrapolate_rho :: info_his")

    if "extrapolate_type" in keys:
        extrapolate_type = kwargs["extrapolate_type"]
    else:
        raise Exception("! Wrong in md_extrapolate_rho :: extrapolate_type")

    if "rho_scf" in keys:
        rho_scf = kwargs["rho_scf"]
    else:
        raise Exception("! Wrong in md_extrapolate_rho :: rho_scf")

    if kss.ISCUPY:
        import cupy as np
    else:
        import numpy as np

    print("")
    print("Extrapolating the density.")

    max_hist = len(info_his)

    coef, _ = md_extrapolate_coef(iter_ion, max_hist, extrapolate_type)

    del info_his[-1]
    info_his = [rho_scf] + info_his

    rho_new = np.zeros_like(info_his[0])
    for i in range(max_hist):
        rho_new += coef[i] * info_his[i]

    return rho_new, info_his


def md_extrapolate_wfn(**kwargs):
    keys = kwargs.keys()

    if "iter_ion" in keys:
        iter_ion = kwargs["iter_ion"]
    else:
        raise Exception("! Wrong in md_extrapolate_rho :: iter_ion")

    if "info_his" in keys:
        info_his = kwargs["info_his"]
    else:
        raise Exception("! Wrong in md_extrapolate_rho :: info_his")

    if "extrapolate_type" in keys:
        extrapolate_type = kwargs["extrapolate_type"]
    else:
        raise Exception("! Wrong in md_extrapolate_rho :: extrapolate_type")

    if "wfn_pre" in keys:
        wfn_pre = kwargs["wfn_pre"]
    else:
        raise Exception("! Wrong in md_extrapolate_rho :: wfn_pre")

    if "wfn_scf" in keys:
        wfn_scf = kwargs["wfn_scf"]
    else:
        raise Exception("! Wrong in md_extrapolate_rho :: wfn_scf")

    if kss.ISCUPY:
        import cupy as np
    else:
        import numpy as np

    print("")
    print("Extrapolating the wave functions.")

    max_hist = len(info_his)

    coef, omega = md_extrapolate_coef(iter_ion, max_hist, extrapolate_type)

    wfn_aux = np.dot(wfn_scf, np.dot(wfn_scf.conj().T, wfn_pre))

    wfn_cor = omega * wfn_aux + (1 - omega) * wfn_pre

    del info_his[-1]
    info_his = [wfn_cor] + info_his

    wfn_pre = np.zeros_like(info_his[0])
    for i in range(max_hist):
        wfn_pre += coef[i] * info_his[i]

    wfn_new, _ = qr(wfn_pre, 0)

    return wfn_new, info_his, wfn_pre


def md_extrapolate_coef(iter_ion, max_hist, extrapolate_type):
    if kss.ISCUPY:
        import cupy as np
    else:
        import numpy as np

    coef = np.zeros((max_hist, 1))
    k = -1

    if extrapolate_type.upper() == "LINEAR":
        k = 1
        coef[0] = 2.0
        coef[1] = -1.0
    elif extrapolate_type.upper() == "ASPC2":
        k = 2
        if iter_ion < 3:
            coef[0] = 2.0
            coef[1] = -1.0
        else:
            coef[0] = 2.5
            coef[1] = -2.0
            coef[2] = 0.5
    elif extrapolate_type.upper() == "ASPC3":
        k = 3
        if iter_ion < 4:
            coef[0] = 2.0
            coef[1] = -1.0
        else:
            coef[0] = 2.8
            coef[1] = -2.8
            coef[2] = 1.2
            coef[3] = -0.2

    omega = (k + 1) / (2 * k + 1)

    print(
        f"Extrapolation coefficient with {extrapolate_type.upper()} = {coef[0, 0]} {coef[1, 0]} {coef[2, 0]} {coef[3, 0]}"
    )

    return coef, omega
