# -*- coding: utf-8 -*-
"""
Created on Tue Nov 25 23:00:54 2025

@author: Jun Gao
"""

from settings import kss
from src.util.tools import array_reshape
from src.util.constants import HARTREE2K


def genV0(obj):
    """
    初始化原子速度 单位均为 au

    step1: 在 au 单位下生成 Maxwell-Boltzmann 速度分布

    step2: 依据几个基本条件完成速度修正
        1）总动量 = 0
        2）总角动量 = 0
        3）总动能与目标温度对应
    """

    v0 = init_mb_velocity(obj)

    v0 = correct_velocity(obj, v0)

    return v0


def init_mb_velocity(obj):
    """
    在 au 单位下生成 Maxwell-Boltzmann 速度分布。
    由能均分定理 <v^2> = kB * T / m 得到每分量的标准差 sigma = sqrt(kB * T / m)
    """

    if kss.ISCUPY:
        import cupy as np
    else:
        import numpy as np

    v0 = np.random.randn(obj.mol.natom, 3)
    v0 *= np.sqrt(obj.ion_tbeta / obj.mass)
    print("Generate the Maxwell-Boltzmann velocity distribution.")

    return v0


def correct_velocity(obj, v0):
    """
    依据几个基本条件完成速度修正
        1）总动量 = 0 -> COM
        2）总角动量 = 0 可选，周期性体系无需处理
        3）总动能与目标温度对应
    """

    if kss.ISCUPY:
        import cupy as np
    else:
        import numpy as np

    dof = obj.dof
    pos = obj.mol.xyzlist
    mass = obj.mass
    natom = obj.mol.natom
    ion_tbeta = obj.ion_tbeta

    total_mass = np.sum(mass)

    # 去除质心速度（线性动量）
    if obj.remove_com:
        v_com = np.sum(mass * v0, axis=0) / total_mass
        v0 -= v_com
        print("Remove the center-of-mass (COM) velocity.")

    # 去除刚体转动速度：求解 I * omega = L，然后从速度中减去 omega x r
    # 仅对孤立簇有明确意义；对周期体系不建议使用
    if obj.remove_rotation:
        pos_com = np.sum(mass * pos, axis=0) / total_mass
        r = pos - pos_com

        # angular momentum L = sum[r, (m v)]
        L = np.sum(np.cross(r, mass * v0), axis=0)
        L = array_reshape(L, "1dto2d")

        # inertia tensor I = sum[ m * (r^2 I - r r^T) ]
        I = np.zeros((3, 3))
        for i in range(natom):
            rr = np.dot(r[i], r[i])
            I += mass[i] * (rr * np.eye(3) - np.outer(r[i], r[i]))

        # solve I * omega = L, 用伪逆保证在退化情况下也能处理（例如线性分子）
        omega = np.dot(np.linalg.pinv(I), L)

        # subtract rigid rotation velocity: omega x r
        v0 -= np.cross(omega, r)
        print("Remove the rotational speed of the rigid body.")

    # 将速度整体缩放使体系温度变为目标温度
    T0 = np.sum(v0**2 * mass) / dof
    scale = np.sqrt(ion_tbeta / T0)
    v0 *= scale

    T1 = np.sum(v0**2 * mass) / dof
    T0_K = T0 * HARTREE2K
    T1_K = T1 * HARTREE2K
    print(
        f"Rescale the velocities from the {T0_K: .4f} K to the {T1_K: .4f} K."
    )

    return v0


def wrap_position(obj):
    """
    将坐标折回 晶胞/盒子 内

    box = supercell
    pos_unwrapped = pos_wrapped + frac_floor @ box
    pos_wrapped = pos_unwrapped - frac_floor @ box

    pos_frac = pos_unwrapped * inv(box).T
    frac_floor = int(floor(pos_frac)) 每个原子的整数像
    frac_wrapped = frac - frac_floor
    pos_wrapped = frac_wrapped * box
    """

    if kss.ISCUPY:
        import cupy as np
    else:
        import numpy as np

    pos_frac = np.dot(obj.mol.xyzlist, obj.supercell_inv.T)
    frac_floor = np.floor(pos_frac).astype(int)
    frac_wrapped = pos_frac - frac_floor
    pos_wrapped = np.dot(frac_wrapped, obj.supercell)

    return pos_wrapped, frac_floor


def update_md_etot(obj):
    """
    Update MD_Ekin(t + delta_t) MD_Etot(t + delta_t) MD_Edrift
    """

    if kss.ISCUPY:
        import cupy as np
    else:
        import numpy as np

    T_now = np.sum(obj.mol.xyzvel**2 * obj.mass) * (HARTREE2K / obj.dof)
    obj.temp_average = (
        obj.temp_average + (T_now - obj.temp_average) / obj.iter_ion
    )

    if obj.store_info:
        obj.Temp_list[obj.iter_ion - 1] = T_now

    p = np.sum(obj.mass * obj.mol.xyzvel, axis=0)

    print("")
    print(f"! Update MD_Info [iter {obj.iter_ion}]")
    print(f"MD_Temperature_instant    [K] = {T_now: .4f}")
    print(f"MD_Temperature_average    [K] = {obj.temp_average: .4f}")
    print(
        f"Momentum_xyz           [a.u.] = {p[0]: .4e} {p[1]: .4e} {p[2]: .4e}"
    )

    if not obj.thermostat_start:
        obj.Ekinetic = np.sum(0.5 * (obj.mol.xyzvel**2 * obj.mass))
        obj.Etot = obj.Ekinetic + obj.Epot
        if obj.iter_ion == 1:
            obj.Etot_init = obj.Etot
        obj.Edrift = (obj.Etot - obj.Etot_init) / obj.Etot_init

        if obj.store_info:
            obj.Etot_list[obj.iter_ion - 1] = obj.Etot
            obj.Edrift_list[obj.iter_ion - 1] = obj.Edrift

        print(f"MD_Ekin             [Hartree] = {obj.Ekinetic: .13e}")
        print(f"MD_Epot             [Hartree] = {obj.Epot: .13e}")
        print(f"MD_Etot             [Hartree] = {obj.Etot: .13e}")
        print(f"MD_Edrift                     = {obj.Edrift: .13e}")

    else:
        if obj.options.ion_thermostat.upper() == "NH":
            obj.Ekinetic = np.sum(0.5 * (obj.mol.xyzvel**2 * obj.mass))
            obj.Etot = (
                obj.Ekinetic
                + obj.Epot
                + (obj.nh_qmass[0] * obj.nh_s_zeta[0] ** 2) / 2
                + obj.dof * obj.ion_tbeta * obj.nh_s_eta[0]
            )
            if obj.iter_ion == 1:
                obj.Etot_init = obj.Etot
            obj.Edrift = (obj.Etot - obj.Etot_init) / obj.Etot_init

            if obj.store_info:
                obj.Etot_list[obj.iter_ion - 1] = obj.Etot
                obj.Edrift_list[obj.iter_ion - 1] = obj.Edrift

            print(f"MD_Ekin             [Hartree] = {obj.Ekinetic: .13e}")
            print(f"MD_Epot             [Hartree] = {obj.Epot: .13e}")
            print(f"MD_Etot             [Hartree] = {obj.Etot: .13e}")
            print(f"MD_Edrift                     = {obj.Edrift: .13e}")

        elif obj.options.ion_thermostat.upper() == "LAN":
            obj.Ekinetic = np.sum(0.5 * (obj.mol.xyzvel**2 * obj.mass))
            obj.Etot = obj.Ekinetic + obj.Epot
            obj.Etot_wo_noise = obj.Etot - obj.lan_e_noise
            if obj.iter_ion == 1:
                obj.Etot_init = obj.Etot
                obj.Etot_init_wo_noise = obj.Etot_wo_noise
            obj.Edrift = (obj.Etot - obj.Etot_init) / obj.Etot_init
            obj.Edrift_wo_noise = (
                obj.Etot_wo_noise - obj.Etot_init_wo_noise
            ) / obj.Etot_init_wo_noise

            if obj.store_info:
                obj.Etot_list[obj.iter_ion - 1] = obj.Etot_wo_noise
                obj.Edrift_list[obj.iter_ion - 1] = obj.Edrift_wo_noise

            print(f"MD_Ekin             [Hartree] = {obj.Ekinetic: .13e}")
            print(f"MD_Epot             [Hartree] = {obj.Epot: .13e}")
            print(f"MD_Enoise           [Hartree] = {obj.lan_e_noise: .13e}")
            print(f"MD_Etot             [Hartree] = {obj.Etot: .13e}")
            print(f"MD_Edrift                     = {obj.Edrift: .13e}")
            print(f"MD_Etot   w/o noise [Hartree] = {obj.Etot_wo_noise: .13e}")
            print(
                f"MD_Edrift w/o noise [Hartree] = {obj.Edrift_wo_noise: .13e}"
            )


def output_md_pos_vel(obj):
    """
    输出或者保存 速度/坐标 相关信息
    """

    if kss.ISCUPY:
        import cupy as np
    else:
        import numpy as np

    mol = obj.mol
    pos = mol.xyzlist
    vel = mol.xyzvel

    if obj.options.ion_thermostat.upper() in ["NH", "NHC"]:
        if obj.options.save_formot == "savez":
            np.savez(
                "md_last_pos_vel.npz",
                pos=pos,
                vel=vel,
                zeta=obj.nh_s_zeta,
                eta=obj.nh_s_eta,
            )
        elif obj.options.save_formot == "savez_c":
            np.savez_compressed(
                "md_last_pos_vel_c.npz",
                pos=pos,
                vel=vel,
                zeta=obj.nh_s_zeta,
                eta=obj.nh_s_eta,
            )
        else:
            np.save("md_last_pos.npy", pos)
            np.save("md_last_vel.npy", vel)
            np.save("md_nh_s_zeta.npy", obj.nh_s_zeta)
            np.save("md_nh_s_eta.npy", obj.nh_s_eta)
    else:
        if obj.options.save_formot == "savez":
            np.savez("md_last_pos_vel.npz", pos=pos, vel=vel)
        elif obj.options.save_formot == "savez_c":
            np.savez_compressed("md_last_pos_vel_c.npz", pos=pos, vel=vel)
        else:
            np.save("md_last_pos.npy", pos)
            np.save("md_last_vel.npy", vel)

    if obj.options.output_position:
        with open(obj.filepath + "Pos", "a") as file:
            file.write(f"BOMD iter {obj.iter_ion} Pos \n")
            for i in range(mol.natom):
                file.write(
                    f"{mol.atoms[mol.alist[i]].symbol.rjust(3)}  "
                    f"{mol.xyzlist[i][0]:> 15.8e}  "
                    f"{mol.xyzlist[i][1]:> 15.8e}  "
                    f"{mol.xyzlist[i][2]:> 15.8e}"
                    "\n"
                )
            file.write("\n")

    if obj.options.output_velocity:
        with open(obj.filepath + "Vel", "a") as file:
            file.write(f"BOMD iter {obj.iter_ion} Vel \n")
            for i in range(mol.natom):
                file.write(
                    f"{mol.atoms[mol.alist[i]].symbol.rjust(3)}  "
                    f"{mol.xyzvel[i][0]:> 15.8e}  "
                    f"{mol.xyzvel[i][1]:> 15.8e}  "
                    f"{mol.xyzvel[i][2]:> 15.8e}"
                    "\n"
                )
            file.write("\n")
