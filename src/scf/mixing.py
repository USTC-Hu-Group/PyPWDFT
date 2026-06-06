# -*- coding: utf-8 -*-
"""
Created on Sun Jun 25 18:34:35 2023

@author: Jun Gao
"""

import numpy as np
from src.util.tools import n2c, flatten, array_reshape, auto_expand_hstack
from src.util.pypwdft_math import fft3, ifft3
from src.scf.iteraux import transform_rho, rho_mix, rho_ddot


def potmixing(
    mol,
    vin,
    vout,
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
    scferr,
):
    """
    Entry point for selecting different potential mixing algorithms

    Parameters
    ----------
    mol : Molecule
        a Molecule object.
    vin : array_like
        input potential.
    vout : array_like
        output potential produced from eigenvalue calculation.
    iterscf : int
        current SCF iteration number.
    mixtype : str
        potential mixing algorithms.
    betamix : float
        mixing parameter between 0 and 1.
    dfmat : array_like
        work array that stores the changes in function evaluations.
        The dimension of df is n1*n2*n3 by mixdim, where n1, n2, n3 = vin.shape
        if Anderson or Pulay mixing is used.
        If Broyden mixing is used, the second dimension is mixdim*brank.
    dvmat : array_like
        work array that stores the changes in input potentials.
        Its dimension is the same as that of df.
    cdfmat : array_like
        work array that stores the changes in input potentials.
        Its dimension is n123*brank by mixdim.
    mixdim : int
        the number of columns in df and dv. This is the the mixing memory.
        Only information from the previous mixdim iterations are used.
    brank : int
        The number of secand equations satisfied by a Broyden update.
        This is also the rank of one Broyden update.
    maxkeriter : int
        The maximum steps for Kerker mixing for pretreatment.
    maxkertol : float
        The maximum precision for Kerker mixing for pretreatment.
    scferr : float
        self-consistency error.

    Returns
    -------
    vin : array_like
        new potential to be used for the next SCF iteration.
    dfmat : array_like
        updated work array that keeps the changes in function evaluations.
    dvmat : array_like
        updated work array that keeps the changes in input potentials.
    cdfmat : array_like
        work array that stores the changes in input potentials.
        Its dimension is n123*brank by mixdim.

    """

    if betamix == 0:
        betamix = 0.8

    mixtype = mixtype.upper()

    from settings import kss

    if iterscf <= maxkeriter and scferr >= maxkertol:
        vnew = kerkmix(mol, vin, vout)

        print(f"! Using KerKer mixing for pretreatment {iterscf}th")
        kss.keruesditer = iterscf
    else:
        if iterscf == 1:
            kss.keruesditer = 0

        iterscf -= kss.keruesditer

        if mixtype == "PULAY":
            vnew, dfmat, dvmat = pulaymix(
                vin, vout, betamix, dfmat, dvmat, iterscf, mixdim
            )

        elif mixtype == "ANDERSON":
            vnew, dfmat, dvmat = andersonmix(
                vin, vout, betamix, dfmat, dvmat, iterscf, mixdim
            )

        elif mixtype == "BROYDEN3":
            vnew, dfmat, dvmat, cdfmat = broydenmix3(
                mol,
                vin,
                vout,
                betamix,
                dfmat,
                dvmat,
                cdfmat,
                iterscf,
                mixdim,
                brank,
            )

        elif mixtype == "BROYDEN2":
            # the type II (or what is known as the bad) Broyden
            vnew, dfmat, dvmat = broydenmix2(
                vin, vout, betamix, dfmat, dvmat, iterscf, mixdim, brank
            )

        elif mixtype == "BROYDEN1":
            # the type I (or what is known as the good) Broyden
            vnew, dfmat, dvmat, cdfmat = broydenmix1(
                vin,
                vout,
                betamix,
                dfmat,
                dvmat,
                cdfmat,
                iterscf,
                mixdim,
                brank,
            )

        elif mixtype == "JOHNSON":
            vnew, dfmat, dvmat = johnsonmix(
                vin, vout, dfmat, dvmat, iterscf, mixdim, brank
            )

        elif mixtype == "KERKER":
            vnew = kerkmix(mol, vin, vout)

        elif mixtype == "SIMPLE":
            vnew = simplemix(vin, vout, betamix)

        elif mixtype == "OFF":
            # no mixing at all
            vnew = vout

        else:
            print(f"! Invalid mixing type {mixtype} !")
            print("! Using Anderson mixing by default with beta = 0.8 ...")

            vnew, dfmat, dvmat = andersonmix(
                vin, vout, 0.8, dfmat, dvmat, iterscf, mixdim
            )

        print(f"! Using {mixtype} mixing {iterscf}th")

    return vnew, dfmat, dvmat, cdfmat


def andersonmix(vin, vout, beta, df, dv, iter0, mixdim):
    """
    Anderson mixing for accelerating the SCF iteration

    Anderson mixing is a special case for Broyden mixing

    The mixing can be expressed by vnew = vin - beta* Jinv * r
    where r = vout - vin, and Jinv is an approximation to the inverse of the Jacobian.

    For Anderson mixing, Jinv is defined to be Jinv = I + (dv - df)*pinv(df)
    This expression can be derived from  min_Jinv || Jinv - I ||_F s.t. dv =  Jinv*df

    Parameters
    ----------
    vin : array_like
        input potential.
    vout : array_like
        output potential produced from eigenvalue calculation.
    beta : float
        mixing parameter between 0 and 1.
    df : array_like
        work array that stores the changes in function evaluations.
        The dimension of df is n1*n2*n3 by mixdim, where n1, n2, n3 = vin.shape
        if Anderson or Pulay mixing is used.
        If Broyden mixing is used, the second dimension is mixdim*brank.
    dv : array_like
        work array that stores the changes in input potentials.
        Its dimension is the same as that of df.
    iter0 : int
        current SCF iteration number.
    mixdim : int
        the number of columns in df and dv. This is the the mixing memory.
        Only information from the previous mixdim iterations are used.

    Returns
    -------
    vnew : array_like
        new potential to be used for the next SCF iteration.
    df : array_like
        updated work array that keeps the changes in function evaluations.
    dv : array_like
        updated work array that keeps the changes in input potentials.

    """

    from settings import kss

    if kss.ISCUPY:
        import cupy as np
    else:
        import numpy as np

    n1, n2, n3 = vin.shape
    n123 = n1 * n2 * n3

    # function evaluation overwrites vout
    vout = vout - vin

    iter_used = min(iter0 - 1, mixdim)  # 这里不减1，切片要求
    ipos = (
        int(iter0 - 1 - np.floor(abs(iter0 - 2) / mixdim) * mixdim) - 1
    )  # 这里减1

    if iter0 > 1:
        df[:, ipos] = df[:, ipos] - flatten(vout)
        dv[:, ipos] = dv[:, ipos] - flatten(vin)

    # TODO(Jun Gao): 需要检查是否需要深拷贝； vinsave = vin.copy(); voutsave = vout.copy()
    # 不用深拷贝 因为 vin 的地址已经被更新
    vinsave = vin
    voutsave = vout

    if iter0 > 1:
        if kss.isopensource:
            B = np.dot(df[:, 0:iter_used].T, df[:, 0:iter_used])
            if isinstance(B, (int, float, complex)):
                b = B
                B = np.zeros((1, 1))
                B[0, 0] = b

            B = (B + B.conj().T) / 2
            work = np.dot(
                df[:, 0:iter_used].conj().T, vout.reshape((n123, 1), order="f")
            )
            gammas = np.dot(np.linalg.pinv(B), work).real
        else:
            gammas = np.dot(
                np.linalg.pinv(df[:, 0:iter_used]),
                vout.reshape((n123, 1), order="f"),
            )

        for i in range(iter_used):
            vin = vin - gammas[i] * dv[:, i].reshape((n1, n2, n3), order="f")
            vout = vout - gammas[i] * df[:, i].reshape((n1, n2, n3), order="f")

    inext = int(iter0 - np.floor(abs(iter0 - 1) / mixdim) * mixdim) - 1  # 这里减1

    df = auto_expand_hstack(df, voutsave.reshape((n123, 1), order="f"), inext)
    dv = auto_expand_hstack(dv, vinsave.reshape((n123, 1), order="f"), inext)

    vnew = vin + beta * vout

    return vnew, df, dv


def broydenmix3(mol, vin, vout, beta, df, dv, cdf, iter0, mixdim, brank):
    """
    Broyden mixing (QE) for accelerating the SCF iteration

    Parameters
    ----------
    mol : Molecule
        a Molecule object.
    vin : array_like
        input potential.
    vout : array_like
        output potential produced from eigenvalue calculation.
    beta : TYPE
        DESCRIPTION.
    beta : float
        mixing parameter between 0 and 1.
    df : array_like
        work array that stores the changes in function evaluations.
        The dimension of df is n1*n2*n3 by mixdim, where n1, n2, n3 = vin.shape
        if Anderson or Pulay mixing is used.
        If Broyden mixing is used, the second dimension is mixdim*brank.
    dv : array_like
        work array that stores the changes in input potentials.
        Its dimension is the same as that of df.
    cdf : array_like
        work array that stores the changes in input potentials.
        Its dimension is n123*brank by mixdim.
    iter0 : int
        current SCF iteration number.
    mixdim : int
        the number of columns in df and dv. This is the the mixing memory.
        Only information from the previous mixdim iterations are used.
    brank : int
        The number of secand equations satisfied by a Broyden update.

    Returns
    -------
    vnew : array_like
        new potential to be used for the next SCF iteration.
    df : array_like
        updated work array that keeps the changes in function evaluations.
    dv : array_like
        updated work array that keeps the changes in input potentials.
    cdf : array_like
        work array that stores the changes in input potentials.
        Its dimension is n123*brank by mixdim.

    """

    from settings import kss

    if kss.ISCUPY:
        import cupy as np
    else:
        import numpy as np

    vin = transform_rho(mol, vin, "real2rec")
    vout = transform_rho(mol, vout, "real2rec")

    vin = array_reshape(vin, mode="1dto2d")
    vout = array_reshape(vout, mode="1dto2d")

    vin = vin * 2
    vout = vout * 2

    if brank > mixdim:
        brank = mixdim

    vout = rho_mix(mol, -1, vout, vin)

    iter_used = min(iter0 - 1, brank)  # 这里不减1，切片要求
    ipos = (
        int(iter0 - 1 - np.floor(abs(iter0 - 2) / brank) * brank) - 1
    )  # 这里减1

    if iter0 > 1:
        df = auto_expand_hstack(df, rho_mix(mol, -1, cdf[:, 0:1], vout), ipos)
        dv = auto_expand_hstack(dv, rho_mix(mol, -1, cdf[:, 1:2], vin), ipos)

    cdf = np.hstack((vout, vin))

    if iter_used > 0:
        betamix = np.zeros((iter_used, iter_used))

        for i in range(iter_used):
            for j in range(iter_used):
                betamix[i, j] = rho_ddot(mol, df[:, j], df[:, i])
                betamix[j, i] = betamix[i, j]

        betamix = np.linalg.inv(betamix)
        work = np.zeros((iter_used, 1))

        for i in range(iter_used):
            work[i] = rho_ddot(mol, df[:, i], array_reshape(vout, "2dto1d"))

        for i in range(iter_used):
            gamma0 = np.dot(betamix[:, i].T, work)
            vin = rho_mix(mol, -gamma0, vin, dv[:, i : i + 1])
            vout = rho_mix(mol, -gamma0, vout, df[:, i : i + 1])

    vnew = rho_mix(mol, beta, vin, vout)
    vnew = transform_rho(mol, vnew, "rec2real")

    vnew = vnew / 2

    return vnew, df, dv, cdf


def pulaymix(vin, vout, beta, dvmat, vmat, iter0, mixdim):
    """
    Pulay mixing for accelerating the SCF iteration

    Parameters
    ----------
    vin : array_like
        input potential.
    vout : array_like
        output potential produced from eigenvalue calculation.
    beta : float
        mixing parameter between 0 and 1.
    dvmat : array_like
        work array that stores the previous vout - vin.
        Its dimension is the same as that of vmat.
    vmat : array_like
        work array that stores the previous input potentials.
        The dimension of vmat is n1*n2*n3 by mixdim, where n1, n2, n3 = vin.shape.
    iter0 : int
        current SCF iteration number.
    mixdim : int
        the number of columns in df and dv. This is the the mixing memory.
        Only information from the previous mixdim iterations are used.

    Returns
    -------
    vnew : array_like
        new potential to be used for the next SCF iteration.
    dvmat : array_like
        updated work array that keeps the changes in function evaluations.
    vmat : array_like
        updated work array that keeps the changes in input potentials.

    """

    n1, n2, n3 = vin.shape
    n123 = n1 * n2 * n3

    # construct and modify vmat and dvmat
    if iter0 <= mixdim:
        vmat = auto_expand_hstack(
            vmat, vin.reshape((n123, 1), order="f"), iter0 - 1
        )
        dvmat = auto_expand_hstack(
            dvmat, (vout - vin).reshape((n123, 1), order="f"), iter0 - 1
        )
    else:
        # append vin and vout-vin at the end of vmat and dvmat
        vmat = np.hstack((vmat, vin.reshape((n123, 1), order="f")))
        dvmat = np.hstack((dvmat, (vout - vin).reshape((n123, 1), order="f")))

        # delete the first leading column
        vmat = vmat[:, 1:]
        dvmat = dvmat[:, 1:]

    thresh = 1.0e-14
    if iter0 > 1:
        ibeg = 1
        iend = min(iter0, mixdim)

        A = dvmat[:, ibeg:iend]
        b = dvmat[:, ibeg - 1 : ibeg]
        ncols = A.shape[1]
        A = np.tile(b, (1, ncols)) - A
        U, S, V = np.linalg.svd(A, full_matrices=0)
        V = V.T
        S = np.diag(S)

        while S[ncols - 1][ncols - 1] < thresh * S[0][0]:
            ibeg += 1
            if ibeg > iend - 1:
                import warnings

                warnings.warn("Warning: no mixing...")
                vnew = vout
                return

            A = dvmat[:, ibeg:iend]
            b = dvmat[:, ibeg - 1 : ibeg]
            ncols = A.shape[1]
            A = np.tile(b, (1, ncols)) - A
            U, S, V = np.linalg.svd(A, full_matrices=0)
            V = V.T

        g2 = np.dot(V, (np.linalg.solve(S, np.dot(U.conj().T, b))))
        g1 = (1 - np.sum(g2, 0)).reshape(1, -1)
        g = np.vstack((g1, g2))
        vnew = np.dot(
            vmat[:, ibeg - 1 : iend] + beta * dvmat[:, ibeg - 1 : iend], g
        ).reshape((n1, n2, n3), order="f")
    else:
        vnew = vout

    return vnew, dvmat, vmat


def broydenmix1(vin, vout, beta, df, dv, cdf, iter0, mixdim, brank):
    """
    Broyden mixing (I) for accelerating the SCF iteration

    Parameters
    ----------
    vin : array_like
        input potential.
    vout : array_like
        output potential produced from eigenvalue calculation.
    beta : float
        mixing parameter between 0 and 1.
    df : array_like
        work array that stores the changes in function evaluations.
        The dimension of df is n1*n2*n3 by mixdim, where n1, n2, n3 = vin.shape
        if Anderson or Pulay mixing is used.
        If Broyden mixing is used, the second dimension is mixdim*brank.
    dv : array_like
        work array that stores the changes in input potentials.
        Its dimension is the same as that of df.
    cdf : array_like
        work array that stores the changes in input potentials.
        Its dimension is n123*brank by mixdim.
    iter0 : int
        current SCF iteration number.
    mixdim : int
        the number of columns in df and dv. This is the the mixing memory.
        Only information from the previous mixdim iterations are used.
    brank : int
        The number of secand equations satisfied by a Broyden update.

    Returns
    -------
    vnew : array_like
        new potential to be used for the next SCF iteration.
    df : array_like
        updated work array that keeps the changes in function evaluations.
    dv : array_like
        updated work array that keeps the changes in input potentials.
    cdf : array_like
        work array that stores the changes in input potentials.
        Its dimension is n123*brank by mixdim.

    """

    from settings import kss

    if kss.ISCUPY:
        import cupy as np
    else:
        import numpy as np

    if brank > mixdim:
        print(f"brank = {brank}, mixdim = {mixdim}")
        raise Exception(
            "The rank of the Broyden update must be larger than the mixing memory size"
        )

    n1, n2, n3 = vin.shape
    n123 = n1 * n2 * n3

    # Note that the sign convention used in this function is different
    # from that used in other mixing functions !!!
    # function evaluation overwrites vout
    vout = vin - vout
    vupd = beta * vout.reshape((n123, 1), order="f")

    if iter0 > 1:
        # compute the changes in function evaluations and steps (changes in potentials)
        if iter0 <= mixdim:
            dv[:, iter0 - 2] = -dv[:, iter0 - 2] + vin.reshape(
                (n123,), order="f"
            )
        else:
            dv[:, mixdim - 1] = -dv[:, mixdim - 1] + vin.reshape(
                (n123,), order="f"
            )

        # the difference between the current and the previous function value
        df = -df + vout.reshape((n123, 1), order="f")

        # Construct C*df
        yvec = beta * df
        if iter0 > brank + 1:
            print(f"Rank-{brank} update...")
            for jbr in range(1, iter0 - brank):
                jsel = np.arange(jbr, jbr + brank) - 1
                jbr -= 1
                dvmcdf = dv[:, jsel] - cdf[:, jbr : jbr + 1].reshape(
                    (n123, brank), order="f"
                )
                G = np.dot(
                    dv[:, jsel].conj().T,
                    cdf[:, jbr : jbr + 1].reshape((n123, brank), order="f"),
                )
                yvec = yvec + np.dot(
                    dvmcdf,
                    (np.linalg.solve(G, (np.dot(dv[:, jsel].conj().T, yvec)))),
                )

            if brank > 1:
                cdf0 = cdf[:, jbr].reshape((n123, brank), order="f")
                cdf0 = cdf0[:, 1:brank]
                cdf0 = cdf0 + np.dot(
                    dvmcdf,
                    (np.linalg.solve(G, (np.dot(dv[:, jsel].conj().T, cdf0)))),
                )
                cdf = np.hstack(
                    (
                        cdf,
                        np.hstack((cdf0, yvec)).reshape(
                            (n123 * brank, 1), order="f"
                        ),
                    )
                )
            else:
                cdf = np.hstack((cdf, yvec))

            # Compute the potential update
            for jbr in range(1, iter0 - brank + 1):
                jsel = np.arange(jbr, jbr + brank) - 1
                jbr -= 1
                dvmcdf = dv[:, jsel] - cdf[:, jbr : jbr + 1].reshape(
                    (n123, brank), order="f"
                )
                G = np.dot(
                    dv[:, jsel].conj().T,
                    cdf[:, jbr : jbr + 1].reshape((n123, brank), order="f"),
                )
                vupd = vupd + np.dot(
                    dvmcdf,
                    (np.linalg.solve(G, (np.dot(dv[:, jsel].conj().T, vupd)))),
                )
        else:
            # perform rank-1 update until there are enough potential vectors to mix
            print("Rank-1 update...")

            # Save all initial df vectors in the first column of cdf
            for jbr in range(0, iter0 - 2):
                ibeg = (jbr) * n123
                iend = (jbr + 1) * n123
                dvmcdf = dv[:, jbr : jbr + 1] - cdf[ibeg:iend, 0:1]
                G = np.dot(dv[:, jbr : jbr + 1].conj().T, cdf[ibeg:iend, 0:1])
                yvec = yvec + np.dot(
                    dvmcdf,
                    (
                        np.linalg.solve(
                            G, (np.dot(dv[:, jbr : jbr + 1].conj().T, yvec))
                        )
                    ),
                )
            ibeg = n123 * (iter0 - 2)
            iend = n123 * (iter0 - 1)

            if cdf is None:
                cdf = np.asarray(yvec)
            try:
                cdf[ibeg:iend, 0:1] = yvec
            except:
                cdf = np.vstack((cdf, yvec))

            for jbr in range(0, iter0 - 1):
                ibeg = (jbr) * n123
                iend = (jbr + 1) * n123
                dvmcdf = dv[:, jbr : jbr + 1] - cdf[ibeg:iend, 0:1]
                G = np.dot(dv[:, jbr : jbr + 1].conj().T, cdf[ibeg:iend, 0:1])
                vupd = vupd + np.dot(
                    dvmcdf,
                    (
                        np.linalg.solve(
                            G, (np.dot(dv[:, jbr : jbr + 1].conj().T, vupd))
                        )
                    ),
                )

    if iter0 <= mixdim:
        dv = auto_expand_hstack(
            dv, vin.reshape((n123, 1), order="f"), iter0 - 1
        )
    else:
        # append a new column at the end
        dv = np.hstack((dv, vin.reshape((n123, 1), order="f")))

        # delete the first leading column
        dv = dv[:, 1:]

    df = vout.reshape((n123, 1), order="f")
    vnew = vin - vupd.reshape((n1, n2, n3), order="f")

    return vnew, df, dv, cdf


def broydenmix2(vin, vout, beta, df, dv, iter0, mixdim, brank):
    """
    Broyden mixing (II) for accelerating the SCF iteration

    Parameters
    ----------
    vin : array_like
        input potential.
    vout : array_like
        output potential produced from eigenvalue calculation.
    beta : float
        mixing parameter between 0 and 1.
    df : array_like
        work array that stores the changes in function evaluations.
        The dimension of df is n1*n2*n3 by mixdim, where n1, n2, n3 = vin.shape
        if Anderson or Pulay mixing is used.
        If Broyden mixing is used, the second dimension is mixdim*brank.
    dv : array_like
        work array that stores the changes in input potentials.
        Its dimension is the same as that of df.
    iter0 : int
        current SCF iteration number.
    mixdim : int
        the number of columns in df and dv. This is the the mixing memory.
        Only information from the previous mixdim iterations are used.
    brank : int
        The number of secand equations satisfied by a Broyden update.

    Returns
    -------
    vnew : array_like
        new potential to be used for the next SCF iteration.
    df : array_like
        updated work array that keeps the changes in function evaluations.
    dv : array_like
        updated work array that keeps the changes in input potentials.

    """

    from settings import kss

    if kss.ISCUPY:
        import cupy as np
    else:
        import numpy as np

    if brank > mixdim:
        print(f"brank = {brank}, mixdim = {mixdim}")
        raise Exception(
            "The rank of the Broyden update must be larger than the mixing memory size"
        )

    n1, n2, n3 = vin.shape
    n123 = n1 * n2 * n3

    # Note that the sign convention used in this function is different
    # from that used in other mixing functions!!!
    # function evaluation overwrites vout
    vout = vin - vout
    bragg = np.zeros((n123, 1))
    fnew = beta * vout.reshape((n123, 1), order="f")

    if iter0 > 1:
        # compute the changes in function evaluations and steps (changes in potentials)
        if iter0 <= mixdim:
            df[:, iter0 - 2] = -df[:, iter0 - 2] + vout.reshape(
                (n123,), order="f"
            )
            dv[:, iter0 - 2] = -dv[:, iter0 - 2] + vin.reshape(
                (n123,), order="f"
            )
        else:
            df[:, mixdim - 1] = -df[:, mixdim - 1] + vout.reshape(
                (n123,), order="f"
            )
            dv[:, mixdim - 1] = -dv[:, mixdim - 1] + vin.reshape(
                (n123,), order="f"
            )

    if iter0 > 1:
        if iter0 <= mixdim:
            jlast = iter0 - 1
        else:
            jlast = mixdim

        if iter0 <= brank:
            ncols = iter0 - 1
        else:
            ncols = brank

        for jbr in range(jlast, ncols - 1, -1):
            # select the columns used in the update
            colsel = np.arange(jbr - ncols, jbr)  # -1
            # bragg accumulates the Broyden approximation to inv(Jocobian)*vout
            gamma = np.dot(np.linalg.pinv(df[:, colsel]), fnew)
            # bragg = bragg - dv[:, colsel] * gamma
            # fnew = fnew - df[:, colsel] * gamma
            bragg = bragg - np.dot(dv[:, colsel], gamma)
            fnew = fnew - np.dot(df[:, colsel], gamma)

    if iter0 <= mixdim:
        df = auto_expand_hstack(
            df, vout.reshape((n123, 1), order="f"), iter0 - 1
        )
        dv = auto_expand_hstack(
            dv, vin.reshape((n123, 1), order="f"), iter0 - 1
        )
    else:
        # append vin and vin at the end of df and dv
        df = np.hstack((df, vout.reshape((n123, 1), order="f")))
        dv = np.hstack((dv, vin.reshape((n123, 1), order="f")))

        # delete the first leading column
        df = df[:, 1:]
        dv = dv[:, 1:]

    vnew = vin - (beta * fnew - bragg).reshape((n1, n2, n3), order="f")

    return vnew, df, dv


def johnsonmix(vin, vout, df, dv, iter0, mixdim, brank):
    """
    Johnson mixing for accelerating the SCF iteration

    Parameters
    ----------
    vin : array_like
        input potential.
    vout : array_like
        output potential produced from eigenvalue calculation.
    df : array_like
        work array that stores the changes in function evaluations.
        The dimension of df is n1*n2*n3 by mixdim, where n1, n2, n3 = vin.shape
        if Anderson or Pulay mixing is used.
        If Broyden mixing is used, the second dimension is mixdim*brank.
    dv : array_like
        work array that stores the changes in input potentials.
        Its dimension is the same as that of df.
        Its dimension is n123*brank by mixdim.
    iter0 : int
        current SCF iteration number.
    mixdim : int
        the number of columns in df and dv. This is the the mixing memory.
        Only information from the previous mixdim iterations are used.
    brank : int
        The number of secand equations satisfied by a Broyden update.

    Returns
    -------
    vnew : array_like
        new potential to be used for the next SCF iteration.
    df : array_like
        updated work array that keeps the changes in function evaluations.
    dv : array_like
        updated work array that keeps the changes in input potentials.

    """

    from settings import kss

    if kss.ISCUPY:
        import cupy as np
    else:
        import numpy as np

    if brank > mixdim:
        print(f"brank = {brank}, mixdim = {mixdim}")
        raise Exception(
            "The rank of the Johnson update must be larger than the mixing memory size"
        )

    n1, n2, n3 = vin.shape
    n123 = n1 * n2 * n3
    w0 = 0.02
    w1 = 1.0

    # Note that the sign convention used in this function is different
    # from that used in other mixing functions!!!
    # function evaluation overwrites vout
    vout = vin - vout
    bragg = np.zeros((n123, 1))
    fnew = vout.reshape((n123, 1), order="f")

    if iter0 > 1:
        # compute the changes in function evaluations and steps (changes in potentials)
        if iter0 <= mixdim:
            df[:, iter0 - 2] = (
                (-df[:, iter0 - 2] + vout.reshape((n123,), order="f"))
                * w1
                / w0
            )
            dv[:, iter0 - 2] = (
                (-dv[:, iter0 - 2] + vin.reshape((n123,), order="f")) * w1 / w0
            )
        else:
            df[:, mixdim - 1] = (
                (-df[:, mixdim - 1] + vout.reshape((n123,), order="f"))
                * w1
                / w0
            )
            dv[:, mixdim - 1] = (
                (-dv[:, mixdim - 1] + vin.reshape((n123,), order="f"))
                * w1
                / w0
            )

    if iter0 > 1:
        if iter0 <= mixdim:
            jlast = iter0 - 1
        else:
            jlast = mixdim

        for jbr in range(jlast, brank - 1, -1):
            # select the columns used in the update
            colsel = np.arange(jbr - brank, jbr)  # -1
            # bragg accumulates the Broyden approximation to inv(Jocobian)*vout
            if isinstance(colsel, int):
                neye = 1
            else:
                neye = len(colsel)
            cmat = np.eye(neye) + np.dot(df[:, colsel].conj().T, df[:, colsel])
            gamma = np.linalg.solve(cmat, np.dot(df[:, colsel].conj().T, fnew))
            bragg = bragg - np.dot(dv[:, colsel], gamma)
            fnew = fnew - np.dot(df[:, colsel], gamma)

    if iter0 <= mixdim:
        df = auto_expand_hstack(
            df, vout.reshape((n123, 1), order="f"), iter0 - 1
        )
        dv = auto_expand_hstack(
            dv, vin.reshape((n123, 1), order="f"), iter0 - 1
        )
    else:
        # append vin and vin at the end of df and dv
        df = np.hstack((df, vout.reshape((n123, 1), order="f")))
        dv = np.hstack((dv, vin.reshape((n123, 1), order="f")))

        # delete the first leading column
        df = df[:, 1:]
        dv = dv[:, 1:]

    vnew = vin - (fnew - bragg).reshape((n1, n2, n3), order="f")

    return vnew, df, dv


def kerkmix(mol, vin, vout):
    """
    Construct a new 3D potential by mixing the potentials
    vin and vout using Kerker's recipe;

    Parameters
    ----------
    mol : Molecule
        a Molecule object.
    vin : array_like
        input potential.
    vout : array_like
        output potential produced from eigenvalue calculation.

    Returns
    -------
    vnew : array_like
        new potential to be used for the next SCF iteration.

    """

    from settings import kss

    n1, n2, n3 = vin.shape

    vres = vout - vin
    rfft = fft3(vres)
    grid2 = mol.gridrho
    inz = grid2.idxnz
    gkk2 = grid2.gkk

    if kss.ISCUPY:
        import cupy as np

        inz = n2c(inz)
    else:
        import numpy as np

    mat_rfft = flatten(rfft)

    mat_rfft[inz] = (0.8 * (gkk2 / 2) / ((gkk2 / 2) + 0.5) - 0.8) * mat_rfft[
        inz
    ]

    izr = gkk2 == 0
    mat_rfft[inz[izr]] = -mat_rfft[inz[izr]] / 2.0
    rfft = mat_rfft.reshape((n1, n2, n3), order="f")

    vcor = ifft3(rfft).astype(np.float64)
    vnew = vin + vcor + 0.8 * vres

    return vnew


def simplemix(vin, vout, betamix):
    """
    simple mixing for accelerating the SCF iteration

    Parameters
    ----------
    vin : array_like
        input potential.
    vout : array_like
        output potential produced from eigenvalue calculation.
    betamix : float
        mixing parameter between 0 and 1.

    Returns
    -------
    vnew : array_like
        new potential to be used for the next SCF iteration.

    """

    vnew = vin + betamix * (vout - vin)

    return vnew
