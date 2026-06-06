# -*- coding: utf-8 -*-
"""
Created on Sun Nov 30 13:39:31 2025

@author: Jun Gao
"""


def ion_move(obj, step):
    """
    Update position (or velocity)
    """

    if obj.options.ion_move.upper() == "VV":
        velocity_verlet(obj, step)


def velocity_verlet(obj, step):
    """
    Velocity Verlet algorithm to update position and velocity
    """

    dt = obj.md_time_step
    half_dt_mass = obj.half_dt_mass
    mol = obj.mol

    if step == 1:
        # step 1: update v_(t + 0.5delta_t) form v_t
        #         update x_(t + delta_t) or x_(t + 0.5delta_t) form x_t
        mol.xyzvel += mol.xyzforce * half_dt_mass

        if obj.thermostat_scheme == "middle":
            mol.xyzlist += mol.xyzvel * (dt / 2)
        else:
            mol.xyzlist += mol.xyzvel * dt
    elif step == 2:
        # step 2: update v_(t + delta_t) form v_(t + 0.5delta_t)
        mol.xyzvel += mol.xyzforce * half_dt_mass
    else:
        raise Exception("! Wrong in velocity_verlet :: step must be 1 or 2")
