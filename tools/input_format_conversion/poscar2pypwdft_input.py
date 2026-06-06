# -*- coding: utf-8 -*-
"""
Created on Tue May 27 21:31:23 2025

@author: Jun Gao
"""

import copy

input_file_name = "POSCAR"
output_file_name = "test_out.py"


class POS2PyPW:
    def __init__(self, input_file_name, output_file_name):
        self.input_file_name = input_file_name
        self.output_file_name = output_file_name
        self.fopen()
        self.readpos()
        self.pypw_print()
        self.fclose()

    def fopen(self):
        self.f_in = open(self.input_file_name, "r")
        self.f_out = open(self.output_file_name, mode="w", encoding="utf-8")

    def fclose(self):
        self.f_out.close()
        self.f_in.close()

    def write(self, buffer):
        self.f_out.write(buffer + "\n")

    def readpos(self):

        """
        read POSCAR file
        """

        content = self.f_in.read()
        lines = content.splitlines()

        # 输出抬头
        header = lines[0]
        self.write("#" + "-" * 30)
        self.write("# POSCAR 2 PyPWDFT")
        self.write("# Header: " + header)
        self.write("#" + "-" * 30)
        self.write("")

        zoom = lines[1]
        f_zoom = self.str2f(zoom)

        cell = [0] * 3
        for i in range(3):
            cell[i] = lines[2 + i].split()
        f_cell = self.str2f(cell)

        f_supercell = copy.deepcopy(f_cell)
        for i in range(3):
            for j in range(3):
                f_supercell[i][j] = f_supercell[i][j] * f_zoom * a2bohr

        atomname_list = lines[5].split()
        atomnum_list = lines[6].split()
        if len(atomname_list) != len(atomnum_list):
            raise Exception("! Wrong: len(atomname_list) != len(atomnum_list)")
        atomtype_num = len(atomname_list)

        atomtype_list = [0] * atomtype_num
        for i in range(atomtype_num):
            atomtype_list[i] = str(PeriodicTable_dict[atomname_list[i]])

        if lines[7] == "Selective dynamics":
            crd_type = lines[8]
            len0 = 9
        else:
            crd_type = lines[7]
            len0 = 8

        if crd_type == "Direct":
            isc2d = False
        elif crd_type == "Cartesian":
            isc2d = True
        else:
            raise Exception("POSCAR 格式有误")

        # 体系总原子数目
        atomlist_num = int(sum(self.str2f(atomnum_list)))
        atompos = [0] * atomlist_num
        for i in range(atomlist_num):
            atompos[i] = lines[i + len0].split()[0:3]
        f_atompos = self.str2f(atompos)

        if isc2d:
            import numpy as np

            supecell_inv = np.linalg.inv(np.array(f_supercell).T)
            atompos = np.array(f_atompos)
            for i in range(atomlist_num):
                atompos[i, :] = (supecell_inv @ atompos[i : i + 1, :].T).T
            for i in range(atomlist_num):
                for j in range(3):
                    f_atompos[i][j] = float(atompos[i][j])

        self.atomname_list = atomname_list  # 第六行 元素名称列表
        self.atomnum_list = atomnum_list  # 第七行 元素数目列表
        self.atomtype_num = atomtype_num  # 体系原子种类数目
        self.atomtype_list = atomtype_list  # 体系原子序数列表 对应第六行
        self.f_supercell = f_supercell  # 晶格
        self.f_atompos = f_atompos  # 原子坐标
        self.atomlist_num = atomlist_num  # 原子总数目 sum(atomnum_list)
        self.header = header

    def pypw_print(self):

        self.write('# path = r"/your/pypwdft/path"')
        self.write("# import sys")
        self.write("# sys.path.append(path)")
        self.write("# from pypwdft_startup import program_initialization")
        self.write("# program_initialization(0, path)")
        self.write("")

        self.write("from settings import kss")
        self.write(
            "kss.setup(detail=2, scipy=1, fftw=0, cupy=0, numba=0, tqdm=0)"
        )
        self.write("kss.setup(fft_ovr=1, dcopy=-1)")
        self.write("kss.setup(klft=2)")
        self.write("kss.setup(cpfree=1, fft3=1)")
        self.write("")

        self.write("import numpy as np")
        self.write("from atom import Atom")
        self.write("from molecule import Molecule")
        self.write("from setksopt import Setksopt")
        self.write("from logger import kslog")
        self.write("from scf import scf")
        self.write("")

        self.write("# kslog.start")

        self.write("")
        for i in range(len(self.atomname_list)):
            self.write(f'a{i+1} = Atom("{self.atomname_list[i]}")')

        self.write("")
        atomlist0 = "atomlist0 = "
        for i in range(len(self.atomname_list)):
            atomlist0 += f"[a{i+1}]*{self.atomnum_list[i]} + "
        self.write(atomlist0[0 : len(atomlist0) - 3])

        self.write("")
        self.write("C = [")
        for i in range(3):
            self.write(
                f" [{self.f_supercell[i][0]:> 12.8f},{self.f_supercell[i][1]:> 12.8f},{self.f_supercell[i][2]:> 12.8f} ,],"
            )
        self.write("]; C = np.array(C)")

        self.write("")
        self.write("redxyz = [")
        for i in range(self.atomlist_num):
            self.write(
                f" [{self.f_atompos[i][0]:> 12.8f},{self.f_atompos[i][1]:> 12.8f},{self.f_atompos[i][2]:> 12.8f} ,],"
            )
        self.write("]; redxyz = np.array(redxyz) ")

        self.write("")
        self.write("xyzlist = np.dot(redxyz,C)")

        self.write("")
        self.write(
            "mol = Molecule(supercell=C, atomlist=atomlist0, xyzlist=xyzlist,"
        )
        self.write(
            f"                ecutwfc=10, name='{self.header}', funct='PBE')"
        )

        self.write("")
        self.write("options = Setksopt()")
        self.write(
            "options.setup(maxscfiter=100, maxcgiter=30, maxphiiter=10)"
        )
        self.write("options.setup(scftol=1e-7, cgtol=1e-7, phitol=1e-5)")
        self.write("options.setup(maxkeriter=3, maxkertol=1e-4)")
        self.write("options.mixtype = 'broyden3'")
        self.write("options.what2mix = 'rho'")
        self.write("options.eigmethod='davidson_qe'")

        self.write("")
        self.write("mol,H,X,info = scf(mol, options)")

        self.write("")
        self.write("# import cProfile")
        self.write(
            "# cProfile.run('mol,H,X,info = scf(mol, options)', filename='result.out')"
        )

        self.write("")
        self.write("# kslog.end")

    def str2f(self, a):
        if isinstance(a, str):
            b = float(a)
        elif isinstance(a, (list, tuple)) and not isinstance(
            a[0], (list, tuple)
        ):
            b = copy.deepcopy(a)
            for i in range(len(a)):
                b[i] = float(a[i])
        elif isinstance(a, (list, tuple)) and isinstance(a[0], (list, tuple)):
            b = copy.deepcopy(a)
            for i in range(len(a)):
                for j in range(len(a[i])):
                    b[i][j] = float(a[i][j])
        else:
            raise Exception("! Wrong input for str2f fuction")

        return b


# ---------------------------------------------------------------------------------------
# ---------------------------------------------------------------------------------------

bohr2a = 0.529177249
a2bohr = 1 / 0.529177249
PeriodicTable_dict = {
    "H": 1,
    "He": 2,
    "Li": 3,
    "Be": 4,
    "B": 5,
    "C": 6,
    "N": 7,
    "O": 8,
    "F": 9,
    "Ne": 10,
    "Na": 11,
    "Mg": 12,
    "Al": 13,
    "Si": 14,
    "P": 15,
    "S": 16,
    "Cl": 17,
    "Ar": 18,
    "K": 19,
    "Ca": 20,
    "Sc": 21,
    "Ti": 22,
    "V": 23,
    "Cr": 24,
    "Mn": 25,
    "Fe": 26,
    "Co": 27,
    "Ni": 28,
    "Cu": 29,
    "Zn": 30,
    "Ga": 31,
    "Ge": 32,
    "As": 33,
    "Se": 34,
    "Br": 35,
    "Kr": 36,
    "Rb": 37,
    "Sr": 38,
    "Y": 39,
    "Zr": 40,
    "Nb": 41,
    "Mo": 42,
    "Tc": 43,
    "Ru": 44,
    "Rh": 45,
    "Pd": 46,
    "Ag": 47,
    "Cd": 48,
    "In": 49,
    "Sn": 50,
    "Sb": 51,
    "Te": 52,
    "I": 53,
    "Xe": 54,
    "Cs": 55,
    "Ba": 56,
    "La": 57,
    "Ce": 58,
    "Pr": 59,
    "Nd": 60,
    "Pm": 61,
    "Sm": 62,
    "Eu": 63,
    "Gd": 64,
    "Tb": 65,
    "Dy": 66,
    "Ho": 67,
    "Er": 68,
    "Tm": 69,
    "Yb": 70,
    "Lu": 71,
    "Hf": 72,
    "Ta": 73,
    "W": 74,
    "Rr": 75,
    "Os": 76,
    "Ir": 77,
    "Pt": 78,
    "Au": 79,
    "Hg": 80,
    "Tl": 81,
    "Pb": 82,
    "Bi": 83,
    "Po": 84,
    "At": 85,
    "Rn": 86,
    "Fr": 87,
    "Ra": 88,
    "Ac": 89,
    "Th": 90,
    "Pa": 91,
    "U": 92,
    "Np": 93,
    "Pu": 94,
    "Am": 95,
    "Cm": 96,
    "Bk": 97,
    "Cf": 98,
    "Es": 99,
    "Fm": 100,
    "Md": 101,
    "No": 102,
    "Lr": 103,
    "Rf": 104,
    "Db": 105,
    "Sg": 106,
    "Bh": 107,
    "Hs": 108,
    "Mt": 109,
    "Ds": 110,
    "Rg": 111,
    "Cn": 112,
    "Uut": 113,
    "Fl": 114,
    "Uup": 115,
    "Lv": 116,
    "Uus": 117,
    "Uuo": 118,
}

if __name__ == "__main__":
    POS2PyPW(input_file_name, output_file_name)
