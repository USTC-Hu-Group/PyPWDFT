# -*- coding: utf-8 -*-
"""
Created on Mon Dec 25 20:17:12 2023

@author: Jun Gao
"""

import os
import numpy as np
from setksopt import Setksopt
from settings import kss
from src.util.tools import getpath, tobytes
from src.scf.scf import scf
from src.util.constants import HARTREE2EV, BOHR2ANG


class NAMDDriver:
    """
    We provide an NAMDDriver class that interfaces PyPWDFT and NAMD.

    PyPWDFT output the various result data obtained by scf calculation
    into a binary file according to the standard WAVECAR file format,
    so that the various non-adiabatic dynamics software that interfaces
    with vasp can run smoothly without changing its own code.

    Usage:
        NAMDDriver(mol=mol, opt=options)

    When calling the NAMDDriver class, the mol argument is required,
    and other arguments such as opt;prec;iftext fname;fwritetype;fpath are optional.

    The NAMDDriver class contains the following fields.
        Field        Explaination
    ----------------------------------------------------------
        mol          Molecule class
        opt          Setksopt class
        prec         Single or double precision (wave functions)
        iftext       Whether to output a text file whose content is the same
                     as that of a binary file. The output path is the same as the binary file
        fname        Binary file name (!!! Default is "WAVECAR")
        fwritetype   How to write binary files (!!! Default is "w")
        fpath        The output path of the binary file
                    (!!! The default path follows the kslog setting in kss)
        nband_min    Minimum nband output to WAVECAR (!!! Default all output)
        nband_max    Maximum nband output to WAVECAR (!!! Default all output)

    """

    def __init__(self, **kwargs):
        """
        kwargs：

        Required:
            mol;

        optional:
            opt; prec; iftext; fname; fwritetype; fpath; nband_min; nband_max
        """

        self.label = "NAMDDriver"
        self.mol = None
        self.options = None
        self.prec = None
        self.iftext = None
        self.filename = None
        self.filepath = None
        self.file_writetype = None
        self.nband_min = None
        self.nband_max = None

        self.content = None
        self.text = None

        self.setup(**kwargs)
        self.output()

    def setup(self, **kwargs):
        keys = kwargs.keys()

        if "mol" in keys:
            self.mol = kwargs["mol"]
            if self.mol.label == "Molecule":
                self.ismol = 1
            elif self.mol.label == "Crystal":
                self.ismol = 0
            else:
                raise Exception(
                    "! Wrong input for NAMDDriver.setup :: mol.label"
                )
        else:
            raise Exception("! Wrong input for NAMDDriver.setup :: mol")

        if "opt" in keys:
            self.options = kwargs["opt"]
            if self.options.label != "Setksopt":
                raise Exception(
                    "! Wrong input for NAMDDriver.setup :: opt.label"
                )
        else:
            self.options = Setksopt()

        if "prec" in keys:
            self.prec = kwargs["prec"].lower()
        else:
            self.prec = "s"
        if self.prec not in ["s", "d"]:
            raise Exception("! Wrong input for NAMDDriver.setup :: prec")

        if "iftext" in keys:
            self.iftext = kwargs["iftext"]
        else:
            self.iftext = 0
        if self.iftext not in [0, 1]:
            raise Exception("! Wrong input for NAMDDriver.setup :: iftext")

        if "fname" in keys:
            self.filename = kwargs["fname"]
        else:
            self.filename = "WAVECAR"

        if "fwritetype" in keys:
            self.file_writetype = kwargs["fwritetype"]
        else:
            self.file_writetype = "w"
        if self.file_writetype in ["w", "a"]:
            self.file_writetype = self.file_writetype + "b"

        if "fpath" in keys:
            self.filepath = kwargs["fpath"]
        else:
            path_dict = getpath()

            if kss.KSLOG_PATH == 1:
                path_kslog = os.path.join(path_dict["cwd"], self.filename)
            elif kss.KSLOG_PATH == 2:
                path_kslog = os.path.join(
                    path_dict["exam_path"], self.filename
                )
            else:
                path_kslog = os.path.join(kss.KSLOG_PATH, self.filename)
            self.filepath = path_kslog

        if "nband_min" in keys:
            self.nband_min = kwargs["nband_min"]
        else:
            self.nband_min = None

        if "nband_max" in keys:
            self.nband_max = kwargs["nband_max"]
        else:
            self.nband_max = None

    def output(self):
        mol, H, X, info = scf(self.mol, self.options)
        self.mol = mol
        self.H = H
        self.X = X
        self.info = info

        print("SCF calculate end ...")

        """ get rtag with prec """
        if self.prec == "s":
            rtag = 45200
            nbyte = 8
        else:
            rtag = 45210
            nbyte = 16

        """ get parameter from scf or info """
        nspin = mol.nspin

        if self.nband_min is None and self.nband_max is None:
            nband = mol.nbnd
            nmin = 0
            nmax = nband
        else:
            nband = self.nband_max - self.nband_min + 1
            nmin = self.nband_min - 1
            nmax = self.nband_max

        ecut = HARTREE2EV * mol.ecutwfc
        supercell = BOHR2ANG * mol.supercell

        if self.ismol:
            nkpts = 1
            max_npw = X.psi.shape[0]
        else:
            nkpts = mol.nkpts
            max_npw = max([x.psi.shape[0] for x in X.wavefunlist])

        rdum = max_npw * nbyte

        f = open(self.filepath, self.file_writetype)

        if self.iftext:
            ft = open(self.filepath + "TEXT", "w")

        rec = 0
        f.seek(rec * rdum)
        f.write(tobytes(rdum))
        f.write(tobytes(nspin))
        f.write(tobytes(rtag))
        if self.iftext:
            ft.write(f"rec: {rec + 1}\n")
            ft.write(f"rdum = {rdum}; nspin = {nspin}; rtag = {rtag}\n")
            ft.write("\n")

        rec = 1
        f.seek(rec * rdum)
        f.write(tobytes(nkpts))
        f.write(tobytes(nband))
        f.write(tobytes(ecut))
        f.write(tobytes(supercell))
        if self.iftext:
            ft.write(f"rec: {rec + 1}\n")
            ft.write(f"nkpts = {nkpts}; nband = {nband}; ecut = {ecut};\n")
            ft.write(f"supercell = {supercell}\n")
            ft.write("\n")

        if self.ismol:
            npw = X.psi.shape[0]
            kshift = np.float64([0, 0, 0])

            eig = info.Eigvals[nmin:nmax]
            wks = np.float64([0] * nband)
            occ = X.occ[nmin:nmax]

            rec += 1
            f.seek(rec * rdum)
            f.write(tobytes(npw))
            f.write(tobytes(kshift))
            for i in range(nband):
                f.write(tobytes(eig[i]))
                f.write(tobytes(wks[i]))
                f.write(tobytes(occ[i]))
            if self.iftext:
                ft.write(f"rec: {rec + 1}\n")
                ft.write(f"npw = {npw};\n")
                ft.write(f"kshift = {kshift}\n")
                ft.write(f"eig = {eig}\n")
                ft.write(f"wks = {wks}\n")
                ft.write(f"occ = {occ}\n")
                ft.write("\n")

            for i in range(nband):
                rec += 1
                f.seek(rec * rdum)

                if self.prec == "s":
                    xpsi = X.psi[:, nmin + i].astype(np.complex64)
                else:
                    xpsi = X.psi[:, nmin + i].astype(np.complex128)

                f.write(tobytes(xpsi))
                if self.iftext:
                    ft.write(f"rec: {rec + 1}\n")
                    ft.write(f"psi = {xpsi};\n")
                    ft.write("\n")
        else:
            for k in range(nkpts):
                npw = X.wavefunlist[k].psi.shape[0]
                kshift = mol.kshift

                eig = info.Eigvals[nmin:nmax, k]
                wks = np.float64([0] * nband)
                occ = X.wavefunlist[k].occ[nmin:nmax]

                rec += 1
                f.seek(rec * rdum)
                f.write(tobytes(npw))
                f.write(tobytes(kshift))
                for i in range(nband):
                    f.write(tobytes(eig[i]))
                    f.write(tobytes(wks[i]))
                    f.write(tobytes(occ[i]))
                if self.iftext:
                    ft.write(f"rec: {rec + 1}\n")
                    ft.write(f"npw = {npw};\n")
                    ft.write(f"kshift = {kshift}\n")
                    ft.write(f"eig = {eig}\n")
                    ft.write(f"wks = {wks}\n")
                    ft.write(f"occ = {occ}\n")
                    ft.write("\n")

                for i in range(nband):
                    rec += 1
                    f.seek(rec * rdum)

                    if self.prec == "s":
                        xpsi = (
                            X.wavefunlist[k]
                            .psi[:, nmin + i]
                            .astype(np.complex64)
                        )
                    else:
                        xpsi = (
                            X.wavefunlist[k]
                            .psi[:, nmin + i]
                            .astype(np.complex128)
                        )

                    f.write(tobytes(xpsi))
                    if self.iftext:
                        ft.write(f"rec: {rec + 1}\n")
                        ft.write(f"psi = {xpsi};\n")
                        ft.write("\n")

        f.close()
        if self.iftext:
            ft.close()
