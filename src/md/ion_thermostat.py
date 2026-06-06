# -*- coding: utf-8 -*-
"""
Created on Sun Nov 30 13:39:48 2025

@author: Jun Gao
"""

from settings import kss
from src.util.constants import AU2FS


def ion_thermostat(obj):
    """
    Scale the velocity for NVT ensemble
    """

    if obj.thermostat_start:
        if obj.options.ion_thermostat.upper() == "NH":
            nose_hoover(obj)
        elif obj.options.ion_thermostat.upper() == "NHC":
            nose_hoover_chain(obj)
        elif obj.options.ion_thermostat.upper() == "LAN":
            langevin(obj)


def nose_hoover(obj):
    """
    Nose-Hoover thermostat
    """

    if kss.ISCUPY:
        import cupy as np
    else:
        import numpy as np

    dt = obj.md_time_step
    dt2 = dt / 2
    dt4 = dt / 4

    obj.nh_s_zeta[0] += (
        np.sum(obj.mass * obj.mol.xyzvel**2) - obj.dof * obj.ion_tbeta
    ) * (dt4 / obj.nh_qmass[0])

    obj.nh_s_eta[0] += obj.nh_s_zeta[0] * dt2

    factor = np.exp((-1 * dt2) * obj.nh_s_zeta[0])

    obj.mol.xyzvel *= factor

    obj.nh_s_zeta[0] += (
        np.sum(obj.mass * obj.mol.xyzvel**2) - obj.dof * obj.ion_tbeta
    ) * (dt4 / obj.nh_qmass[0])

    print("")
    print(f"Scaling factor for Nose-Hoover thermostat is {factor: .4f}")
    print(
        f"Qmass = {int(obj.nh_qmass[0])}; Zeta = {obj.nh_s_zeta[0]: .8e}; Eta = {obj.nh_s_eta[0]: .8e}"
    )


def nose_hoover_chain(obj):
    pass


def langevin(obj):
    """
    Langevin thermostat
    """

    if kss.ISCUPY:
        import cupy as np
    else:
        import numpy as np

    Ekin0 = np.sum(obj.mol.xyzvel**2 * obj.mass) / 2

    # O step
    obj.mol.xyzvel = (
        obj.lan_c1 * obj.mol.xyzvel
        + obj.lan_c2
        * np.random.randn(obj.lan_c2.shape[0], obj.lan_c2.shape[1])
    )

    Ekin1 = np.sum(obj.mol.xyzvel**2 * obj.mass) / 2
    obj.lan_e_noise += Ekin1 - Ekin0

    # A step
    obj.mol.xyzlist += obj.mol.xyzvel * (obj.md_time_step / 2)
