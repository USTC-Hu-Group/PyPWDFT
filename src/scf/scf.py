# -*- coding: utf-8 -*-
"""
Created on Sun May 21 17:44:10 2023

@author: Jun Gao
"""

import time
import warnings
import numpy as np
from setksopt import Setksopt
from src.pp.ppvariable import Ppvariable
from src.util.tools import (
    Hprint,
    islabel,
    banner,
    get_nthreads,
    cupy_free_all_blocks,
    get_memory_usage,
    get_array_memory,
    format_bytes,
    c2n,
)
from src.util.pypwdft_math import sumel
from src.base.ham import Ham
from src.base.blochham import BlochHam
from src.base.blochwavefun import assignoccs
from src.scf.iteraux import (
    genX0,
    genprec,
    getcharge,
    reportconverge,
    getocc,
    rhoerr_qe,
)
from src.base.wavefun import ncols, Wavefun
from src.scf.energy import (
    getEewald,
    getEalphat,
    getEcoul,
    getEcor,
    getExc,
    getExx,
    getEntropy,
    getExxgkk_ecutrho,
)
from src.scf.potential import getVhart, getVhxc, getVtot, getVexx
from src.scf.mixing import potmixing
from src.diag.diagonalization import diagonalization
from src.util.info import Info
from src.force.force import getFtot
from src.force.force_old import getFtot_old
from src.util.constants import K2HARTREE
from settings import kss
from logger import kslog


def scf(mol, options=None):
    """
    Adopts Self Consistent Field (SCF) iteration to find the ground state minimum
    total energy and the corresponding wave functions.

    For non-hybrid functionals, it just calls scf_inner function;

    Parameters
    ----------
    mol : Molecule
        a Molecule object.
    options : Setksopt, optional
        a PyPWDFT options class.

    Returns
    -------
    mol : Molecule
        a Molecule object.
    H : Ham
        Hamiltonian.
    X : Wavefun
        Wave functions.
    info : Info
        stores some information about the results of each iteration of SCF.

    """

    kss.initialize

    info = Info()

    if options is None:
        options = Setksopt()

    if options.banner:
        if kss.DETAIL_LEVEL >= 2:
            banner()
            Hprint("Basic Information", 0)
            kss.info_print
            options.info_print

        for atom in mol.atoms:
            atom.info_print
        mol.gridwfc.info_print
        mol.gridrho.info_print
        mol.info_print

    Hprint("SCF Calculate", 0)

    kslog.flush

    if mol.ppvar is None:
        """Set timer for setup Ppvariable"""
        stime_setpp = time.time()
        mol.ppvar = Ppvariable(mol)
        etime_setpp = time.time()
        Hprint(
            f"!!! Time for setup Ppvariable is {(etime_setpp - stime_setpp): .4f} s",
            1,
        )
    else:
        Hprint(
            "!!! The pseudopotential file has been read in the following path :",
            1,
        )
        for i in range(len(mol.ppvar.ppfile)):
            print(mol.ppvar.ppfile[i])

    if options.restart_den_wfn:
        # isRestartDensity+isRestartWfn > isRestartDensity >> isRestartWfn > Do not restart
        if kss.ISCUPY:
            import cupy as np
        else:
            import numpy as np

        if options.save_formot == "savez":
            data = np.load("den_wfn.npz")
            rho = data["rho"]
            psi = data["psi"]
            occ = data["occ"]
        elif options.save_formot == "savez_c":
            data = np.load("den_wfn_c.npz")
            rho = data["rho"]
            psi = data["psi"]
            occ = data["occ"]
        else:
            rho = np.load("den.npy")
            psi = np.load("wfn.npy")
            occ = np.load("occ.npy")

        options.rho0 = rho
        options.X0 = Wavefun(
            psi=psi, n1=mol.n1, n2=mol.n2, n3=mol.n3, idxnz=mol.gridwfc.idxnz
        )
        options.X0.occ = occ
        options.hybrid_pbe_first = 0

    if mol.funct not in ["HSE06"]:
        Hprint(f"Regular SCF for Pure DFT with {mol.funct}", 1)
        mol, H, X, info = scf_inner(mol, options, info)
    else:
        Hprint("Regular Hybrid SCF with PBE for Initialization", 1)

        mol, H, X, info = scf_outer(mol, options, info)

    if options.output_den_wfn:
        if kss.ISCUPY:
            import cupy as np
        else:
            import numpy as np

        if options.save_formot == "savez":
            np.savez("den_wfn.npz", rho=H.rho, psi=X.psi, occ=X.occ)
        elif options.save_formot == "savez_c":
            np.savez_compressed(
                "den_wfn_c.npz", rho=H.rho, psi=X.psi, occ=X.occ
            )
        else:
            np.save("den.npy", H.rho)
            np.save("wfn.npy", X.psi)
            np.save("occ.npy", X.occ)

    return mol, H, X, info


def scf_inner(mol, options, info):
    """
    The inner Self Consistent Field iteration.
    The potential or rho is used to detect whether the convergence threshold is reached.

    For non-hybrid functionals, it just calls scf_inner function;

    Parameters
    ----------
    mol : Molecule
        a Molecule object.
    options : Setksopt
        a PyPWDFT options class.
    info : Info
        stores some information about the results of each iteration of SCF.

    Returns
    -------
    mol : Molecule
        a Molecule object.
    H : Ham
        Hamiltonian.
    X : Wavefun
        Wave functions.
    info : Info
        stores some information about the results of each iteration of SCF.

    """

    if kss.ISCUPY:
        import cupy as np
    else:
        import numpy as np

    """ Set timer for cputime """
    scputime_scf0 = time.process_time()

    """ Set timer for scf0 """
    stime_scf0 = time.time()

    # Initialize input variables
    force = options.force
    maxscfiter = options.maxscfiter
    scftol = options.scftol
    what2mix = options.what2mix
    mixtype = options.mixtype
    mixdim = options.mixdim
    betamix = options.betamix
    brank = options.brank
    maxkeriter = options.maxkeriter
    maxkertol = options.maxkertol
    X = options.X0
    rho = options.rho0

    iscryst = islabel(mol) == "Crystal"
    ishybrid = options.ishybrid
    smear = mol.smear
    Tbeta = mol.temperature * K2HARTREE

    # Initialize Hamiltonian, Wavefun, and Preconditioners
    """ Set timer for scfinit """
    stime_scfinit = time.time()
    mol, H, X, Hprec, nocc = scfinit(mol, rho=rho, x=X)
    etime_scfinit = time.time()

    # calculate Ewald and Ealphat
    """ Set timer for getEewald """
    stime_getEewald = time.time()
    Eewald = getEewald(mol, options.force)
    etime_getEewald = time.time()
    Ealphat = getEalphat(mol)

    if kss.MANUAL_CUPY_FREE:
        cupy_free_all_blocks()

    vion = H.vion
    vext = H.vext
    vtot = H.vtot
    rho = H.rho

    # Initialize output variables
    Etotvec = np.zeros((maxscfiter, 1))
    scferr = np.zeros((maxscfiter, 1))
    dfmat = None
    dvmat = None
    cdfmat = None

    if iscryst:
        nkpts = mol.nkpts
        wks = mol.wks
        nXcols = ncols(X)
        ev = np.zeros(int(sumel(nXcols)))
        H.eband = [np.zeros(i) for i in nXcols]
    else:
        H.eband = np.zeros((ncols(X)))

    if ishybrid:
        Vexx = options.Vexx
        H.vexx = Vexx
        H.ishybrid = options.ishybrid

    vhart = getVhart(mol, rho)
    if kss.MANUAL_CUPY_FREE:
        cupy_free_all_blocks()
    Ecoul_old = getEcoul(mol, np.abs(rho), vhart)
    Hprint(f"Beging SCF calculation for {mol.name} ...", 1)

    """
        --- M A I N    L O O P ---
    """
    for iterscf in range(1, maxscfiter + 1):

        kslog.flush

        Hprint(f"SCF iter {iterscf}", 3)
        kss.scf_inner_iter = iterscf

        if kss.MANUAL_CUPY_FREE:
            cupy_free_all_blocks()
        get_memory_usage(f"Memory monitoring for scf_inner {iterscf} ...")

        print(f"eigtol = {options.cgtol: .4e}")

        rhoin = rho
        vtotin = vtot

        if iscryst:
            idx = np.array([-1])
            for ik in range(nkpts):
                print(f"------------- nkpts:{ik} -------------")
                idx = idx[-1] + np.array(range(1, nXcols[ik] + 1))
                X[ik], ev[idx] = diagonalization(
                    mol, H[ik], X[ik], Hprec[ik], options
                )
                H.eband[ik] = ev[idx]
        else:
            X, ev = diagonalization(mol, H, X, Hprec, options)
            H.eband = ev
        if kss.MANUAL_CUPY_FREE:
            cupy_free_all_blocks()

        occ, mol.efermi = getocc(ev, nocc, Tbeta, smear)

        if iscryst:
            idx = np.array([-1])
            for ik in range(nkpts):
                idx = idx[-1] + np.array(range(1, nXcols[ik] + 1))
                X[ik].occ = occ[idx]
        else:
            X.occ = occ

        # Update density function rho
        rho = getcharge(mol, X, occ)

        H.rho = rho

        if what2mix == "rho":
            # TODO(Jun Gao): 这里是否需要 2 * rhoerr_qe(mol, rho, rhoin)，需要验证
            rhoerr = rhoerr_qe(mol, rho, rhoin)
            scferr[iterscf - 1] = rhoerr
            print(f"Rel Rho Err     = {rhoerr: .8e}")

            rho, dfmat, dvmat, cdfmat = potmixing(
                mol,
                rhoin,
                rho,
                iterscf,
                mixtype,
                betamix,
                dfmat,
                dvmat,
                cdfmat,
                mixdim,
                brank,
                maxkeriter,
                maxkertol,
                rhoerr,
            )

        Entropy = getEntropy(ev, mol.efermi, Tbeta, smear) * Tbeta * 2

        if iscryst:
            Entropy = Entropy / nkpts

        # Kinetic energy and some additional energy terms
        if iscryst:
            idx = np.array([-1])
            for ik in range(nkpts):
                idx = idx[-1] + np.array(range(1, nXcols[ik] + 1))
                ev[idx] = ev[idx] * wks[ik]

        Ekin = 2 * np.sum(ev * occ)

        Ecor = getEcor(mol, rho, vtot, vion, vext)

        # Compute Hartree and exchange correlation energy and potential
        # using the new charge density; update the total potential
        vhart, vxc, uxc2, rho, uxcsr = getVhxc(mol, rho)

        # Update total potential
        vtot = getVtot(mol, vion, vext, vhart, vxc)

        if what2mix == "pot":
            vtoterr = rhoerr_qe(mol, vtot, vtotin)
            scferr[iterscf - 1] = vtoterr
            print(f"Rel Rho Err     = {vtoterr: .8e}")

            vtot, dfmat, dvmat, cdfmat = potmixing(
                mol,
                vtotin,
                vtot,
                iterscf,
                mixtype,
                betamix,
                dfmat,
                dvmat,
                cdfmat,
                mixdim,
                brank,
                maxkeriter,
                maxkertol,
                vtoterr,
            )

        H.vtot = vtot

        # Calculate the potential energy based on the new potential
        Ecoul = getEcoul(mol, rho, vhart)
        Exc = getExc(mol, rho, uxc2, uxcsr)
        Etot = Entropy + Ekin + Eewald + Ealphat + Ecor + Ecoul + Exc

        if ishybrid:
            Exx = getExx(X, Vexx, mol)
            Etot = Etot - Exx

        Etotvec[iterscf - 1] = Etot

        # Convergence check
        print(f"Total Energy    = {Etot: .13f}")

        cvg, resfro = reportconverge(
            H, X, iterscf, maxscfiter, scferr[iterscf - 1], scftol
        )
        if cvg:
            info.scf_inner_converge = True
            break

        deltaE = np.abs(Ecoul - Ecoul_old)
        Ecoul_old = Ecoul

        if options.cgtol_dynamic:
            options.cgtol = min(options.cgtol, 0.01 * deltaE / max(1.0, nocc))
            options.cgtol = max(options.cgtol, 1e-10)

    etime_scf0 = time.time()
    ecputime_scf0 = time.process_time()

    # -------------------------------------------------------------
    ttime_scfinit = etime_scfinit - stime_scfinit
    ttime_getEewald = etime_getEewald - stime_getEewald
    ttime_scf0 = etime_scf0 - stime_scf0
    ttime_cpu = ecputime_scf0 - scputime_scf0
    # -------------------------------------------------------------

    H.dv = vtot - vtotin

    if iscryst:
        X = assignoccs(X, occ)
    else:
        X.occ = occ

    if force:
        stime_force = time.time()
        if kss.isopensource:
            mol.xyzforce = getFtot_old(mol, H, X, rho)
        else:
            mol.xyzforce = getFtot(mol, H, X, rho)
        etime_force = time.time()
        ttime_force = etime_force - stime_force
        info.Force = mol.xyzforce
        Hprint("------------------ Forces for atoms ------------------", 1)
        for i in range(mol.natom):
            print(
                f"{mol.atoms[mol.alist[i]].symbol.rjust(3)}:  "
                f"{mol.xyzforce[i][0]:> 15.8e} "
                f"{mol.xyzforce[i][1]:> 15.8e} "
                f"{mol.xyzforce[i][2]:> 15.8e}"
            )
        Hprint(f"!!! Time for forces is {(ttime_force): .4f} s", 1)

    # -------------------------------------------------------------

    Hprint(f"!!! NUM_THREADS for numpy/scipy/pyfftw : {get_nthreads()}", 1)

    Hprint(
        f"!!! Time for scfinit is {(ttime_scfinit): .4f} s "
        f"{(100 * ttime_scfinit/ ttime_scf0): .4f} %",
        1,
    )

    Hprint(
        f"!!! Time for getEewald is {(ttime_getEewald): .4f} s "
        f"{(100 * ttime_getEewald / ttime_scf0): .4f} %",
        1,
    )

    Hprint(
        f"!!! Time for getVxc is {(kss.getvxc[-1]): .4f} s "
        f"{(100 * kss.getvxc[-1] / ttime_scf0): .4f} %",
        1,
    )

    Hprint(
        f"!!! Time for dot in kseigs is {(kss.dot_time[-1]): .4f} s "
        f"{(100 * kss.dot_time[-1] / ttime_scf0): .4f} %",
        1,
    )

    Hprint(
        f"!!! Time for fft/ifft is {(kss.fft_time[-1]): .4f} s "
        f"{(100 * kss.fft_time[-1] / ttime_scf0): .4f} %",
        1,
    )

    Hprint(
        f"!!! Time for kseigs[{kss.kseigs_name}] is {(kss.kseigs_time[-1]): .4f} s "
        f"{(100 * kss.kseigs_time[-1] / ttime_scf0): .4f} %",
        1,
    )

    Hprint(
        f"!!! Time for kseigs[{kss.kseigs_name}] each step is {(kss.kseigs_time[-1] / iterscf): .4f} s ",
        1,
    )

    Hprint(f"!!! Time for scf0 is {(ttime_scf0): .4f} s", 1)
    Hprint(f"!!! Cputime for scf0 is {(ttime_cpu): .4f} s", 1)

    # -------------------------------------------------------------

    if iscryst:
        info.Eigvals = ev.reshape((mol.nbnd, mol.nkpts), order="f")
        options.ev0 = H.eband
    else:
        info.Eigvals = ev
        # info.rho = rho
        options.ev0 = ev

    info.Etotvec = Etotvec[0:iterscf].copy()
    info.SCFerrvec = scferr[0:iterscf].copy()
    info.Etot = Etot
    info.Entropy = Entropy
    info.Efree = info.Etotvec[-1] - Tbeta * Entropy
    info.Eoneelectron = Ekin + Ecor
    info.Ehart = Ecoul
    info.Exc = Exc
    info.Eewald = Eewald
    info.Efermi = mol.efermi

    print("")
    print(f"Etot           [Hartree] = {Etot: .13e}")
    print(f"Entropy        [Hartree] = {Entropy: .13e}")
    print(f"Ekin           [Hartree] = {Ekin: .13e}")
    print(f"Eewald         [Hartree] = {Eewald: .13e}")
    print(f"Ealphat        [Hartree] = {Ealphat: .13e}")
    print(f"Ecor           [Hartree] = {Ecor: .13e}")
    print(f"Ehart          [Hartree] = {Ecoul: .13e}")
    print(f"Exc            [Hartree] = {Exc: .13e}")
    print(f"Eone-electron  [Hartree] = {Ekin + Ecor: .13e}")
    print("-" * 47)
    print(f"||HX-XD||_F              = {resfro: .13e}")
    print(f"Etot                [Ry] = {Etot*2: .13e}")
    print(f"Entropy             [Ry] = {Entropy*2: .13e}")
    print(f"Ekin                [Ry] = {Ekin*2: .13e}")
    print(f"Eewald              [Ry] = {Eewald*2: .13e}")
    print(f"Ealphat             [Ry] = {Ealphat*2: .13e}")
    print(f"Ecor                [Ry] = {Ecor*2: .13e}")
    print(f"Ehart               [Ry] = {Ecoul*2: .13e}")
    print(f"Exc                 [Ry] = {Exc*2: .13e}")
    print(f"Eone-electron       [Ry] = {(Ekin + Ecor)*2: .13e}")

    if kss.MANUAL_CUPY_FREE:
        del dfmat
        del dvmat
        del cdfmat
        del H.vnlmat
        del H.vnlsign

    cupy_free_all_blocks()
    get_memory_usage("Memory monitoring for scf_inner end ...", 1)

    if kss.ISCUPY:
        max_size, unit_name = format_bytes(kss.max_gpu_usage)
        print(
            f"Max GPU usage for scf_inner/scf_outer is {max_size :> 8.2f} {unit_name}"
        )

    return mol, H, X, info


def scf_outer(mol, options, info):
    """
    The outer Self Consistent Field iteration.
    The Efock is used to detect whether the convergence threshold is reached.

    Only hybrid functionals, it will call scf_outer function;

    Parameters
    ----------
    mol : Molecule
        a Molecule object.
    options : Setksopt
        a PyPWDFT options class.
    info : Info
        stores some information about the results of each iteration of SCF.

    Returns
    -------
    mol : Molecule
        a Molecule object.
    H : Ham
        Hamiltonian.
    X : Wavefun
        Wave functions.
    info : Info
        stores some information about the results of each iteration of SCF.

    """

    """Set timer for cputime"""
    scputime_hybrid = time.process_time()

    """Set timer for Hybrid SCF calculation"""
    stime_hybrid = time.time()

    if options.hybrid_pbe_first:
        funct = mol.funct
        mol.funct = "PBE"
        mol, H, X, info = scf_inner(mol, options, info)
        mol.funct = funct
        options.X0 = X
        options.rho = H.rho

    """
    Hybrid Nested Iterations
    """
    maxPhiIter = options.maxphiiter
    phiTol = options.phitol

    options.ishybrid = 1
    options.exxgkk = getExxgkk_ecutrho(mol, options)
    Vexx, mol, options = getVexx(options.X0, mol, options)
    fock0 = getExx(options.X0, Vexx, mol)

    if kss.MANUAL_CUPY_FREE:
        cupy_free_all_blocks()

    Hprint(f"Beging Hybrid SCF calculation for {mol.name} ...", 1)

    """
        --- M A I N    L O O P ---
    """
    for iterphi in range(1, maxPhiIter + 1):
        Hprint(f"Phi iter {iterphi}", 4)
        kss.scf_outer_iter = iterphi
        kss.list_append

        stime_hybrid_once = time.time()

        if iterphi > 1:
            options.X0 = X
            options.rho0 = H.rho

        options.Vexx = Vexx

        mol, H, X, info = scf_inner(mol, options, info)

        fock1 = getExx(X, Vexx, mol)

        if kss.MANUAL_CUPY_FREE:
            del mol.zeta
            cupy_free_all_blocks()

        Vexx, mol, options = getVexx(X, mol, options)

        fock2 = getExx(X, Vexx, mol)

        dfock = abs(fock1 - 0.5 * (fock0 + fock2)) * 4

        info.Etot += fock2 - fock1
        info.Efree += fock2 - fock1

        fock0 = fock2

        etime_hybrid_once = time.time()

        Hprint(
            f"!!! Time for {iterphi}th scf_outer is {(etime_hybrid_once - stime_hybrid_once): .4f} s",
            1,
        )

        print("-" * 47)
        print("Additional hybrid functional information ...")
        print(f"Etot           [Hartree] = {info.Etot: .13e}")
        print(f"Efock          [Hartree] = {fock2: .13e}")
        print(f"Etot                [Ry] = {info.Etot*2: .13e}")
        print(f"Efock               [Ry] = {fock2*2: .13e}")
        print(f"dfock                    = {dfock: .13e}")

        if dfock < phiTol:
            info.scf_outer_converge = True
            print("")
            print(f"HSE Convergence is reached in {iterphi} steps!")
            break
        else:
            if iterphi == maxPhiIter:
                print("")
                print(
                    f"! Warning: HSE Not converge when iterate {maxPhiIter} times!"
                )

    info.Efock = fock2

    etime_hybrid = time.time()
    ecputime_hybrid = time.process_time()

    # -------------------------------------------------------------
    ttime_hybrid = etime_hybrid - stime_hybrid
    ttime_cpu = ecputime_hybrid - scputime_hybrid

    dot_time_total = sum(kss.dot_time)
    fft_time_total = sum(kss.fft_time)
    diag_time_total = sum(kss.kseigs_time)
    getvxc_time_total = sum(kss.getvxc)
    vexx_time_total = sum(kss.vexx_time)
    # -------------------------------------------------------------

    Hprint(
        f"!!! Time for getVxc is {(getvxc_time_total): .4f} s "
        f"{(100 * getvxc_time_total / ttime_hybrid): .4f} %",
        1,
    )

    Hprint(
        f"!!! Time for dot in kseigs is {(dot_time_total): .4f} s "
        f"{(100 * dot_time_total / ttime_hybrid): .4f} %",
        1,
    )

    Hprint(
        f"!!! Time for fft/ifft is {(fft_time_total): .4f} s "
        f"{(100 * fft_time_total / ttime_hybrid): .4f} %",
        1,
    )

    Hprint(
        f"!!! Time for Vexx is {(vexx_time_total): .4f} s "
        f"{(100 * vexx_time_total / ttime_hybrid): .4f} %",
        1,
    )

    Hprint(
        f"!!! Time for kseigs[{kss.kseigs_name}] is {(diag_time_total): .4f} s "
        f"{(100 * diag_time_total / ttime_hybrid): .4f} %",
        1,
    )

    Hprint(
        f"!!! Time for Hybrid SCF calculation is {(ttime_hybrid): .4f} s",
        1,
    )

    Hprint(
        f"!!! Cputime for Hybrid SCF calculation is {(ttime_cpu): .4f} s",
        1,
    )

    print("")
    print(f"Etot           [Hartree] = {info.Etot: .13e}")
    print(f"Efock          [Hartree] = {fock2: .13e}")
    print(f"Etot                [Ry] = {info.Etot*2: .13e}")
    print(f"Efock               [Ry] = {fock2*2: .13e}")

    if kss.ISCUPY:
        max_size, unit_name = format_bytes(kss.max_gpu_usage)
        print(
            f"Max GPU usage for scf_outer/scf_inner is {max_size :> 8.2f} {unit_name}"
        )

    return mol, H, X, info


def scfinit(mol, **kwargs):
    """
    generates the initial Hamiltonian, wave functions, preconditioner of the
    corresponding Hamiltonian and number of occupied orbits.

    Usage:
        1--kwargs：mol, H, X, Hprec, nocc = scfinit(mol)
        2--kwargs：mol, H, X, Hprec, nocc = scfinit(mol, rho=rho)
        3--kwargs：mol, H, X, Hprec, nocc = scfinit(mol, x=X)
        4--kwargs：mol, H, X, Hprec, nocc = scfinit(mol, rho=rho, x=X)
        5--kwargs：mol, H, X, Hprec, nocc = scfinit(mol, rho=rho, x=X, ncol=ncol)

        6--kwargs：cry, H, X, Hprec, nocc = scfinit(cry)
        7--kwargs：cry, H, X, Hprec, nocc = scfinit(cry, rho=rho)
        8--kwargs：cry, H, X, Hprec, nocc = scfinit(cry, x=BX)
        9--kwargs：cry, H, X, Hprec, nocc = scfinit(cry, rho=rho, x=BX)
       10--kwargs：cry, H, X, Hprec, nocc = scfinit(cry, rho=rho, x=BX, ncol=ncol)
    """

    keys = kwargs.keys()
    if mol.ppvar is None:
        mol.ppvar = Ppvariable(mol)

    if kss.ISCUPY:
        ppvar_venums = c2n(mol.ppvar.venums[0])
    else:
        ppvar_venums = mol.ppvar.venums[0]
    ne = np.sum(mol.natoms * ppvar_venums)
    if ne != mol.nel:
        warnings.warn(
            f"The number of valence electrons in Ppfile: {ne} is different fron Periodic Table: {mol.nel}"
        )
        if mol.is_nel_follow_pp:
            print(
                f"!!! Update the number of valence electrons from {mol.nel} to {ne}"
            )
            mol.nel = int(ne)

    if mol.temperature > 0:
        tmul = 1
    else:
        tmul = 0

    nempty = tmul * round(max(4, 0.2 * mol.nel / 2))

    if mol.label == "Crystal":
        nocc = mol.nel / 2 * np.ones((mol.nkpts * mol.nspin, 1), order="f")
        ncol = max(
            mol.nbnd,
            np.ceil(mol.nel / 2 + nempty),
        ) * np.ones((mol.nkpts * mol.nspin, 1), order="f")

        if len(keys) == 0:
            rho = None
            X = None
        elif len(keys) == 1:
            if "x" in keys:
                rho = None
                X = kwargs["x"]
            else:
                rho = kwargs["rho"]
                X = None
        elif len(keys) == 2:
            rho = kwargs["rho"]
            X = kwargs["x"]
        else:
            rho = kwargs["rho"]
            X = kwargs["x"]
            ncol = np.ceil(kwargs["ncol"])

        if rho is None:
            H = BlochHam(cry=mol)
        else:
            H = BlochHam(cry=mol, rho=rho)

    else:
        nocc = (mol.nel / 2) * mol.nspin
        ncol = max(
            mol.nbnd,
            np.ceil(nocc / mol.nspin + nempty),
        )

        if len(keys) == 0:
            rho = None
            X = None
        elif len(keys) == 1:
            if "x" in keys:
                rho = None
                X = kwargs["x"]
            else:
                rho = kwargs["rho"]
                X = None
        elif len(keys) == 2:
            rho = kwargs["rho"]
            X = kwargs["x"]
        else:
            rho = kwargs["rho"]
            X = kwargs["x"]
            ncol = np.ceil(kwargs["ncol"])

        if rho is None:
            H = Ham(mol=mol)
        else:
            H = Ham(mol=mol, rho=rho)

    mol.nbnd = int(np.max(ncol))

    if X is None:
        X = genX0(mol, ncol)
    elif not (ncols(X) <= nocc + nempty):
        warnings.warn("The given initial X is not valid.")

    if kss.MANUAL_CUPY_FREE:
        cupy_free_all_blocks()
        get_array_memory(X.psi, "X0.psi")
        get_memory_usage("Memory monitoring for genX0 end ...", 1)

    Hprec = genprec(H)

    nocc = int(sumel(nocc))

    if kss.MANUAL_CUPY_FREE:
        cupy_free_all_blocks()

    return mol, H, X, Hprec, nocc
