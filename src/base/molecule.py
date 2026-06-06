# -*- coding: utf-8 -*-
"""
Created on Sat May 20 20:47:43 2023

@author: Jun Gao
"""

import numpy as np
from settings import kss
from src.util.constants import meDef
from src.base.ggrid import Ggrid
from src.util.tools import (
    Hprint,
    n2c,
    property_print,
    find_nearest_2357_smooth,
)


class Molecule:
    """
    MOLECULE PyPWDFT class for molecule

    Usage:

        mol = Molecule(supercell=C, atomlist=atomlist0, xyzlist=xyzlist,
                       ecutwfc=5, name='SiH4')

    The molecule class contains the following fields.
        Field     Explaination
      ----------------------------------------------------------
        name        Molecule name
        supercell   The cell of the molecule
        atoms       The atom list for distinct atoms
        alist       List of atom indices in atoms
        natom       Total number of atoms
        ntypes      The number of species of atoms
        natoms      The number of atoms for each distinct type of atom
        xyzlist     The list of x,y,z positions of the atoms
        ecutwfc     Energy cut for wavefunction
        ecutrho     Energy cut for density and potential (4*ecutwfc)
        gridwfc     Grid corresponds to ecutwfc
        gridrho     Grid corresponds to ecutrho
        n1,n2,n3    Number of discretization points in each dimension
        vext        External potential on the molecule
        nspin       Number of spins
        temperature The temperature of the system
        vol         The volumn of the system
        nel         The number of electrons in the molecule
        smear       Broadening method for occupations
        nbnd        The number of states
        funct       Exchange-Correlation functional type
        xyzforce    Atomic force (cartesian coordinates)
        xyzvel      Atomic velocity (cartesian coordinates)
        ppvar       a Ppvariable object
        ppfinfo     Pseudopotential file type

    """

    def __init__(self, **kwargs):
        """
        kwargs：

        Required:
            name; supercell; xyzlist; ecutwfc; atomlist;

        optional:
            ecutrho; n1; n2; n3; vext; nspin; temperature;
            vol; nel; nbnd; funct; ppfinfo;
        """

        self.label = "Molecule"
        self.name = None  # 体系名称
        self.natom = None  # 原子数
        self.ntypes = None  # 原子种类数
        self.supercell = None  # 超胞
        self.atoms = None  # 不重复的 atomlist，顺序从小到大（原子序数的大小）
        self.alist = None  # 旧列表在新列表的顺序，顺序依据 atomlist
        self.natoms = None  # 旧列表转换成新列表的合并同类型个数
        self.xyzlist = None  # 绝对坐标（笛卡尔坐标）
        self.ecutwfc = None  # 波函数截断能
        self.ecutrho = None
        self.gridwfc = None
        self.gridrho = None
        self.n1 = None
        self.n2 = None
        self.n3 = None
        self.vext = None
        self.nspin = None
        self.temperature = None
        self.vol = None
        self.nel = None
        self.nbnd = None
        self.venum = None
        self.__funct = None  # 泛函类型
        self.ppvar = None
        self.xyzforce = None
        self.xyzvel = None
        self.__ppfinfo = None
        self.is_nel_follow_pp = True  # 当 Periodic Table 和 赝势文件算出的 nel 不同时
        self.smear = "fd"
        self.setup(**kwargs)
        self.finalize(**kwargs)

    # ------------------------------------------------------------------------
    # 泛函参数设置，默认使用 "PBE"
    @property
    def funct(self):
        return self.__funct

    @funct.setter
    def funct(self, funct_type):
        if funct_type.upper() in [
            "HSE06",
            "PBE",
            "SLA-PW-PBX-PBC",
            "LDA",
            "PZ",
        ]:
            self.__funct = funct_type
        else:
            raise Exception(
                "! Wrong input for Molecule :: funct \
                            You need to select one of the following parameters : \
                                HSE06, PBE, SLA-PW-PBX-PBC, LDA, or PZ "
            )

    # ------------------------------------------------------------------------
    # 赝势文件参数设置，默认使用 ONCV 赝势
    @property
    def ppfinfo(self):
        return self.__ppfinfo

    @ppfinfo.setter
    def ppfinfo(self, ppfile_info):
        if isinstance(ppfile_info, (list, int)):

            if isinstance(ppfile_info, int):
                if ppfile_info == 1:
                    ppfile_info = [None, None]
                elif ppfile_info == 2:
                    ppfile_info = ["pz-hgh", "UPF"]
                else:
                    raise Exception(
                        "! Wrong input for Molecule :: ppfinfo \
                                    You need input a list:[' ',' '] or int:[1 or 2]"
                    )
            elif isinstance(ppfile_info, list):
                if ppfile_info[1] is not None:
                    ppfile_info[1] = ppfile_info[1].upper()

        else:
            raise Exception(
                "! Wrong input for Molecule :: ppfinfo \
                            You need input a list:[' ',' '] or int:[1 or 2]"
            )
        self.__ppfinfo = ppfile_info

    # ------------------------------------------------------------------------

    def setup(self, **kwargs):
        # Required parameter setting
        keys = kwargs.keys()

        if "name" in keys:
            self.name = kwargs["name"]
        else:
            raise Exception("! Wrong input for Molecule.setup :: name")

        if "supercell" in keys:
            self.supercell = kwargs["supercell"]
            if not isinstance(self.supercell, np.ndarray):
                self.supercell = np.array(self.supercell)
        else:
            raise Exception("! Wrong input for Molecule.setup :: supercell")

        if "xyzlist" in keys:
            self.xyzlist = kwargs["xyzlist"]
            if not isinstance(self.xyzlist, np.ndarray):
                self.xyzlist = np.array(self.xyzlist)
            if kss.ISCUPY:
                self.xyzlist = n2c(self.xyzlist)
        else:
            raise Exception("! Wrong input for Molecule.setup :: xyzlist")

        if "ecutwfc" in keys:
            self.ecutwfc = kwargs["ecutwfc"]
        else:
            raise Exception("! Wrong input for Molecule.setup :: ecutwfc")

        if "atomlist" in keys:
            self.natom = len(kwargs["atomlist"])
            anumlist = [i.anum for i in kwargs["atomlist"]]
            b, IA, alist = np.unique(
                anumlist, return_index=True, return_inverse=True
            )
            self.atoms = [kwargs["atomlist"][i] for i in IA]
            self.alist = alist
            self.ntypes = len(IA)
            self.natoms = []

            for j in range(self.ntypes):
                number = 0
                anum = anumlist[IA[j]]
                for k in range(self.natom):
                    if anumlist[k] == anum:
                        number = number + 1
                self.natoms.append(number)
            self.natoms = np.array(self.natoms)
        else:
            raise Exception("! Wrong input for Molecule.setup :: atomlist")

    def finalize(self, **kwargs):
        # Optional parameter setting
        keys = kwargs.keys()

        if "ecutrho" in keys:
            self.ecutrho = kwargs["ecutrho"]
        else:
            self.ecutrho = 4 * self.ecutwfc

        if "n1" in keys:
            self.n1 = kwargs["n1"]

        if "n2" in keys:
            self.n2 = kwargs["n2"]

        if "n3" in keys:
            self.n3 = kwargs["n3"]

        if not ("n1" in keys) and not ("n2" in keys) and not ("n3" in keys):
            fackpt = np.sqrt(self.ecutrho * 2 * meDef()) / np.pi
            j1, j2, j3 = np.ceil(
                fackpt * np.linalg.norm(self.supercell, ord=2, axis=1)
            )
            self.n1, self.n2, self.n3 = int(j1), int(j2), int(j3)

        if "opt_n123" in keys:
            if kwargs["opt_n123"]:
                # Algorithms highly optimized for input sizes that can be written in the
                # form ( (2**a) * (3**b) * (5**c) * (7**d) ). In general the smaller
                # the prime factor, the better the performance, i.e., powers of two are fastest.

                n123_temp = (self.n1, self.n2, self.n3)

                num_grid, comb = find_nearest_2357_smooth(n123_temp[0])
                if num_grid is not None:
                    print(
                        f"n1: {n123_temp[0]} -> {num_grid} = (2**{comb[0]} * 3**{comb[1]} * 5**{comb[2]} * 7**{comb[3]})"
                    )
                    self.n1 = num_grid

                n23 = [self.n2, self.n3]
                for i in range(1, 3):
                    if n123_temp[i] == n123_temp[0]:
                        n23[i - 1] = self.n1
                    elif (n123_temp[i] / n123_temp[0]) % 2 == 0:
                        n23[i - 1] = self.n1 * (n123_temp[i] / n123_temp[0])
                    else:
                        num_grid, comb = find_nearest_2357_smooth(n123_temp[i])
                        if num_grid is not None:
                            print(
                                f"n{i+1}: {n123_temp[i]} -> {num_grid} = (2**{comb[0]} * 3**{comb[1]} * 5**{comb[2]} * 7**{comb[3]})"
                            )
                            n23[i - 1] = num_grid
                self.n2, self.n3 = n23

                self.n1, self.n2, self.n3 = (
                    int(self.n1),
                    int(self.n2),
                    int(self.n3),
                )
                print(
                    f"n123: {n123_temp} -> ({self.n1}, {self.n2}, {self.n3})"
                )

        self.gridwfc = Ggrid(molecule=self, ecut=self.ecutwfc)
        self.gridrho = Ggrid(molecule=self, ecut=self.ecutrho)

        self.nr = self.n1 * self.n2 * self.n3
        self.ng = self.gridwfc.idxnz.shape[0]

        if "vext" in keys:
            self.vext = kwargs["vext"]
        else:
            self.vext = np.zeros((self.n1, self.n2, self.n3))

        if "nspin" in keys:
            self.nspin = kwargs["nspin"]
        else:
            self.nspin = 1

        if "temperature" in keys:
            self.temperature = kwargs["temperature"]
        else:
            self.temperature = 0.0

        if "vol" in keys:
            self.vol = kwargs["vol"]
        else:
            self.vol = np.linalg.det(self.supercell)

        if "nel" in keys:
            self.nel = kwargs["nel"]
        else:
            self.venum = [self.atoms[i].venum for i in range(self.ntypes)]
            self.venum = np.array(self.venum)
            self.nel = np.sum(self.natoms * self.venum)

        if "nbnd" in keys:
            self.nbnd = kwargs["nbnd"]
        else:
            self.nbnd = np.ceil(self.nel / 2)

        if "funct" in keys:
            self.funct = kwargs["funct"].upper()
        else:
            self.funct = "PBE"

        if "ppfinfo" in keys:
            self.ppfinfo = kwargs["ppfinfo"]
        else:
            self.ppfinfo = 1  # 默认使用 ppdata/default 下的 ONCV

        kss.min_gpu_memory = self.nbnd * self.ng * 16 * 10

    @property
    def info_print(self):
        if kss.DETAIL_LEVEL >= 2:
            Hprint("print the Molecule information ...")
            property_print(
                self,
                [
                    "name",
                    "natom",
                    "supercell",
                    "xyzlist",
                    "ecutwfc",
                    "funct",
                    "temperature",
                    "n1",
                    "n2",
                    "n3",
                    "nr",
                    "ng",
                    "ecutrho",
                    "nspin",
                    "nel",
                    "ppfinfo",
                ],
            )
        if kss.DETAIL_LEVEL >= 3:
            property_print(
                self,
                [
                    "ntypes",
                    "alist",
                    "natoms",
                    "vol",
                ],
            )
            property_print(self, ["vext"], "shape")
