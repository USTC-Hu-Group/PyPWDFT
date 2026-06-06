# -*- coding: utf-8 -*-
"""
Created on Tue Nov 25 09:59:55 2025

@author: Jun Gao
"""

import os
import time
from setksopt import Setksopt
from src.scf.scf import scf
from src.util.tools import Hprint, array_reshape, n2c
from src.md.md_functions import (
    genV0,
    output_md_pos_vel,
    update_md_etot,
    wrap_position,
)
from src.md.ion_move import ion_move
from src.md.ion_thermostat import ion_thermostat
from src.md.md_extrapolate import md_extrapolate_rho, md_extrapolate_wfn
from src.scf.iteraux import getcharge
from src.util.tools import getpath
from src.util.constants import K2HARTREE, FS2AU, AMU2AU
from settings import kss


class BOMD:
    """ """

    def __init__(self, **kwargs):
        """
        kwargs：

        Required:
            mol;

        optional:
            opt;
        """

        self.label = "BOMD"
        self.mol = None
        self.options = None
        self.max_hist = 4
        self.maxioniter = None
        self.mass = None
        self.ion_tbeta = None
        self.ion_move = None
        self.ion_thermostat = None
        self.md_time_step = None
        self.info_his = None
        self.wfn_pre = None
        self.md_extrapolation_obj = None
        self.md_extrapolation_type = None
        self.nhc_nchain = None
        self.dof = None
        self.nh_s_zeta = None
        self.nh_s_eta = None
        self.nh_qmass = None
        # self.supercell_len = None
        self.Ekinetic = 0.0  # kinetic energy for ions
        self.Epot = 0.0  # potential energy for ions
        self.Etot_init = 0.0  # (kin+pot) total energy for ions for step 1
        self.Etot = 0.0  # (kin+pot) total energy for ions
        self.Edrift = 0.0
        self.Etot_list = None
        self.Temp_list = None
        self.Edrift_list = None
        self.temp_average = 0.0
        self.iter_ion = None
        self.thermostat_start = None
        self.thermostat_scheme = None

        # The parameters are not exposed to the users at present.
        self.remove_com = True
        self.remove_rotation = False
        self.store_info = 1

        self.setup(**kwargs)
        self.main_loop()

    def setup(self, **kwargs):
        if kss.ISCUPY:
            import cupy as np
        else:
            import numpy as np

        keys = kwargs.keys()

        if "mol" in keys:
            self.mol = kwargs["mol"]
            if self.mol.label not in ["Molecule", "Crystal"]:
                raise Exception("! Wrong input for BOMD.setup :: mol.label")
        else:
            raise Exception("! Wrong input for BOMD.setup :: mol")

        if "opt" in keys:
            self.options = kwargs["opt"]
            if self.options.label != "Setksopt":
                raise Exception(
                    "! Wrong input for IPIDriver.setup :: opt.label"
                )
            self.options.force = 1
        else:
            self.options = Setksopt()
            self.options.force = 1

        if self.options.md_extrapolation_obj.upper() not in ["RHO", "WFN"]:
            raise Exception(
                "! Wrong input for BOMD.setup :: md_extrapolation_obj"
            )
        self.md_extrapolation_obj = self.options.md_extrapolation_obj

        if self.options.md_extrapolation_type.upper() not in [
            "LINEAR",
            "ASPC2",
            "ASPC3",
        ]:
            raise Exception(
                "! Wrong input for BOMD.setup :: md_extrapolation_type"
            )
        self.md_extrapolation_type = self.options.md_extrapolation_type

        self.maxioniter = self.options.maxioniter
        if self.store_info:
            self.Etot_list = [0.0] * self.maxioniter
            self.Edrift_list = [0.0] * self.maxioniter
            self.Temp_list = [0.0] * self.maxioniter

        uniq_mass = [atom.amass for atom in self.mol.atoms]
        self.mass = [uniq_mass[i] for i in self.mol.alist]
        self.mass = array_reshape(np.array(self.mass), "1dto2d")
        self.mass *= AMU2AU
        self.md_time_step = self.options.md_time_step * FS2AU
        self.half_dt_mass = (0.5 * self.md_time_step) / self.mass

        self.ion_tbeta = self.options.ion_temperature * K2HARTREE

        self.dof = self.mol.natom * 3
        if self.remove_com:
            self.dof -= 3
        if self.remove_rotation:
            # 对于非线性分子，需减去 3；对于线性分子，需减去 2
            # 此处暂时不区分
            self.dof -= 3
        if self.dof <= 0:
            raise Exception("Degrees of freedom must be > 0")

        if self.options.ion_move.upper() not in ["VV"]:
            raise Exception("! Wrong input for BOMD.setup :: ion_move")

        if self.options.ion_thermostat.upper() == "NONE":
            self.thermostat_start = 0
        else:
            if self.options.ion_thermostat.upper() not in [
                "NH",
                "NHC",
                "LAN",
            ]:
                raise Exception(
                    "! Wrong input for BOMD.setup :: ion_thermostat"
                )
            else:
                self.thermostat_start = 1
                self.md_relax_time = self.options.md_relax_time * FS2AU

        if self.thermostat_start:
            if self.options.ion_thermostat.upper() == "LAN":
                # BAOAB form
                self.thermostat_scheme = "middle"
                self.lan_c1 = np.exp(
                    -1 * self.md_time_step / self.md_relax_time
                )
                self.lan_c2 = np.sqrt(
                    (1 - self.lan_c1**2) * self.ion_tbeta * (1 / self.mass)
                )
                self.lan_e_noise = 0.0
                print("")
                print(
                    "Scaling factor for Lanvegin thermostat with BAOAB form is ..."
                )
                print(f"c1 = {self.lan_c1}")
                print("c2 = ", self.lan_c2)

            if self.options.ion_thermostat.upper() in [
                "NH",
                "NHC",
            ]:
                self.thermostat_scheme = "side"
                self.nhc_nchain = (
                    self.options.nhc_nchain
                    if self.options.ion_thermostat.upper() == "NHC"
                    else 1
                )
                self.nh_s_zeta = np.zeros(self.nhc_nchain)
                self.nh_s_eta = np.zeros(self.nhc_nchain)
                self.nh_qmass = np.zeros(self.nhc_nchain)
                # Q = g * (kb * T) * t^2 / 2 * pi^2 referred to Siesta
                self.nh_qmass[0] = (
                    self.dof * self.ion_tbeta * (self.md_relax_time) ** 2
                ) / (2 * np.pi**2)
                for i in range(1, self.nhc_nchain):
                    self.nh_qmass[i] = (
                        self.ion_tbeta * (self.md_relax_time) ** 2
                    ) / (2 * np.pi**2)

        self.info_his = [0] * self.max_hist

        # self.supercell_len = [
        #     np.linalg.norm(self.mol.supercell[i, :]) for i in range(3)
        # ]
        if kss.ISCUPY:
            self.supercell = n2c(self.mol.supercell)
        else:
            self.supercell = self.mol.supercell.copy()
        self.supercell_inv = np.linalg.inv(self.supercell)

        # Initialization Pos and Vel
        if self.options.restart_md:
            if self.options.ion_thermostat.upper() in ["NH", "NHC"]:
                if self.options.save_formot == "savez":
                    data = np.load("md_last_pos_vel.npz")
                    pos = data["pos"]
                    vel = data["vel"]
                    zeta = data["zeta"]
                    eta = data["eta"]
                elif self.options.save_formot == "savez_c":
                    data = np.load("md_last_pos_vel_c.npz")
                    pos = data["pos"]
                    vel = data["vel"]
                    zeta = data["zeta"]
                    eta = data["eta"]
                else:
                    pos = np.load("md_last_pos.npy")
                    vel = np.load("md_last_vel.npy")
                    zeta = np.load("md_nh_s_zeta.npy")
                    eta = np.load("md_nh_s_eta.npy")

                self.mol.xyzlist = pos
                self.mol.xyzvel = vel
                self.nh_s_zeta = zeta
                self.nh_s_eta = eta
            else:
                if self.options.save_formot == "savez":
                    data = np.load("md_last_pos_vel.npz")
                    pos = data["pos"]
                    vel = data["vel"]
                elif self.options.save_formot == "savez_c":
                    data = np.load("md_last_pos_vel_c.npz")
                    pos = data["pos"]
                    vel = data["vel"]
                else:
                    pos = np.load("md_last_pos.npy")
                    vel = np.load("md_last_vel.npy")

                self.mol.xyzlist = pos
                self.mol.xyzvel = vel

            print("")
            print("!!! Initialize Pos and Vel from files ...")
        else:
            print("")
            print("!!! Initialize Vel ...")
            self.mol.xyzvel = genV0(self)

        if self.options.output_position or self.options.output_velocity:
            path_dict = getpath()
            filename = "Every"

            if kss.KSLOG_PATH == 1:
                path_kslog = os.path.join(path_dict["cwd"], filename)
            elif kss.KSLOG_PATH == 2:
                path_kslog = os.path.join(path_dict["exam_path"], filename)
            else:
                path_kslog = os.path.join(kss.KSLOG_PATH, filename)
            self.filepath = path_kslog

    def main_loop(self):

        # Single shot calculation first
        self.mol, H, X, info = scf(self.mol, self.options)
        self.options.banner = 0
        self.options.hybrid_pbe_first = 0

        if self.md_extrapolation_obj.upper() == "RHO":
            for i in range(self.max_hist):
                self.info_his[i] = H.rho.copy()
        elif self.md_extrapolation_obj.upper() == "WFN":
            for i in range(self.max_hist):
                self.info_his[i] = X.psi.copy()
            self.wfn_pre = X.psi.copy()

        time_md_aver = 0.0

        """
            --- M A I N    L O O P ---
        """
        for iter_ion in range(1, self.maxioniter + 1):

            self.iter_ion = iter_ion

            Hprint("BO Molecular Dynamics", 0)
            print(f"- BOMD iter {iter_ion} -")

            stime_md = time.time()

            if self.thermostat_scheme == "side":
                ion_thermostat(self)

            ion_move(self, step=1)

            if self.thermostat_scheme == "middle":
                ion_thermostat(self)

            # MD Extrapolation
            if self.md_extrapolation_obj.upper() == "RHO":
                rho_new, self.info_his = md_extrapolate_rho(
                    iter_ion=iter_ion,
                    info_his=self.info_his,
                    extrapolate_type=self.md_extrapolation_type,
                    rho_scf=H.rho,
                )
                self.options.X0 = X
                self.options.rho0 = rho_new
            elif self.md_extrapolation_obj.upper() == "WFN":
                wfn_new, self.info_his, self.wfn_pre = md_extrapolate_wfn(
                    iter_ion=iter_ion,
                    info_his=self.info_his,
                    extrapolate_type=self.md_extrapolation_type,
                    wfn_pre=self.wfn_pre,
                    wfn_scf=X.psi,
                )
                X.psi = wfn_new
                self.options.X0 = X
                self.options.rho0 = getcharge(self.mol, X, X.occ)

            # TODO(Jun Gao): 检查是否需要折回主胞
            # self.mol.xyzlist, _ = wrap_position(self)

            self.mol, H, X, info = scf(self.mol, self.options)

            self.Epot = float(info.Efree)

            ion_move(self, step=2)

            if self.thermostat_scheme == "side":
                ion_thermostat(self)

            output_md_pos_vel(self)

            update_md_etot(self)

            etime_md = time.time()
            delta_time_md = etime_md - stime_md

            time_md_aver = (
                time_md_aver + (delta_time_md - time_md_aver) / iter_ion
            )

            print(f"!!! Time for BOMD calculation is {delta_time_md: .4f} s")

            print(
                f"!!! Time_average for BOMD calculation is {time_md_aver: .4f} s"
            )
