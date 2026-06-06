# -*- coding: utf-8 -*-
"""
Created on Thu Aug 24 15:06:45 2023

@author: Lizhong Fu; Jun Gao
"""

import numpy as np
from src.util.tools import numba_decorator


@numba_decorator
def pbexsrF(RHO, GRHO, OMEGA):

    n = RHO.size
    SX = np.zeros(n)
    V1X = np.zeros(n)
    V2X = np.zeros(n)
    # TODO(Jun Gao): 此处若显式的使用 prange 会报错，说明此处 numba 并没有成功的进行并行化，待解决
    for i in range(n):
        SX[i], V1X[i], V2X[i] = pbexsr(RHO[i], GRHO[i], OMEGA)

    return SX, V1X, V2X


@numba_decorator
def qe_erf(x):
    """
    for abs(x) le 0.47 erf is calculated directly
    for abs(x) gt 0.47 erf is calculated via erf(x)=1-erfc(x)
    """

    p1 = (
        2.426679552305318e2,
        2.197926161829415e1,
        6.996383488619136,
        -3.560984370181538e-2,
    )
    q1 = (
        2.150588758698612e2,
        9.116490540451490e1,
        9.116490540451490e1,
        1.000000000000000,
    )

    if np.abs(x) > 6.0:
        # erf[6]=1-10^(-17) cannot be distinguished from 1
        qe_erf = np.sign(x)
    else:
        if np.abs(x) <= 0.47:
            x2 = x * x
            qe_erf = (
                x
                * (p1[0] + x2 * (p1[1] + x2 * (p1[2] + x2 * p1[3])))
                / (q1[0] + x2 * (q1[1] + x2 * (q1[2] + x2 * q1[3])))
            )
        else:
            qe_erf = 1.0 - qe_erfc(x)
    return qe_erf


@numba_decorator
def qe_erfc(x):
    """
    erfc(x) = 1-erf(x)  - See comments in erf
    """

    p2 = (
        3.004592610201616e2,
        4.519189537118719e2,
        3.393208167343437e2,
        1.529892850469404e2,
        4.316222722205674e1,
        7.211758250883094,
        5.641955174789740e-1,
        -1.368648573827167e-7,
    )
    q2 = (
        3.004592609569833e2,
        7.909509253278980e2,
        9.313540948506096e2,
        6.389802644656312e2,
        2.775854447439876e2,
        7.700015293522947e1,
        1.278272731962942e1,
        1.000000000000000,
    )
    p3 = (
        -2.996107077035422e-3,
        -4.947309106232507e-2,
        -2.269565935396869e-1,
        -2.786613086096478e-1,
        -2.231924597341847e-2,
    )
    q3 = (
        1.062092305284679e-2,
        1.913089261078298e-1,
        1.051675107067932,
        1.987332018171353,
        1.000000000000000,
    )

    pim1 = 0.56418958354775629
    # ( pim1= sqrt(1/pi) )
    ax = np.abs(x)

    if ax > 26.0:
        # erfc(26.0)=10^(-296); erfc( 9.0)=10^(-37);
        qe_erfc = 0.0
    elif ax > 4.0:
        x2 = x * x
        xm2 = (1.0 / ax) ** 2
        qe_erfc = (
            (1.0 / ax)
            * np.exp(-x2)
            * (
                pim1
                + xm2
                * (
                    p3[0]
                    + xm2
                    * (p3[1] + xm2 * (p3[2] + xm2 * (p3[3] + xm2 * p3[4])))
                )
                / (
                    q3[0]
                    + xm2
                    * (q3[1] + xm2 * (q3[2] + xm2 * (q3[3] + xm2 * q3[4])))
                )
            )
        )
    elif ax > 0.47:
        x2 = x**2
        qe_erfc = (
            np.exp(-x2)
            * (
                p2[0]
                + ax
                * (
                    p2[1]
                    + ax
                    * (
                        p2[2]
                        + ax
                        * (
                            p2[3]
                            + ax
                            * (
                                p2[4]
                                + ax * (p2[5] + ax * (p2[6] + ax * p2[7]))
                            )
                        )
                    )
                )
            )
            / (
                q2[0]
                + ax
                * (
                    q2[1]
                    + ax
                    * (
                        q2[2]
                        + ax
                        * (
                            q2[3]
                            + ax
                            * (
                                q2[4]
                                + ax * (q2[5] + ax * (q2[6] + ax * q2[7]))
                            )
                        )
                    )
                )
            )
        )
    else:
        qe_erfc = 1.0 - qe_erf(ax)

    # erf(-x)=-erf(x)  =>  erfc(-x) = 2-erfc(x)
    if x < 0.0:
        qe_erfc = 2.0 - qe_erfc

    return qe_erfc


@numba_decorator
def expint(n, x):
    """
    Evaluates the exponential integral E_n(x)
    Parameters: maxit is the maximum allowed number of iterations,
    eps is the desired relative error, not smaller than the machine precision,
    big is a number near the largest representable floating-point number,
    Inspired from Numerical Recipes
    """

    maxit = 200
    eps = 1.0e-12

    # big = np.finfo(type(x)).max * eps
    big = 1.7976931348623157e308 * eps
    euler = 0.577215664901532860606512

    if n == 0:
        expint = np.exp(-x) / x
        return expint
    nm1 = n - 1

    if x == 0.0:
        expint = 1.0 / nm1
    elif x > 1.0:
        b = x + n
        c = big
        d = 1.0 / b
        h = d

        for i in range(1, maxit + 1):
            a = -i * (nm1 + i)
            b = b + 2.0
            d = 1.0 / (a * d + b)
            c = b + a / c
            de = c * d
            h = h * de
            if np.abs(de - 1.0) <= eps:
                break
        expint = h * np.exp(-x)
    else:
        if nm1 != 0:
            expint = 1.0 / nm1
        else:
            expint = -np.log(x) - euler
        fact = 1.0

        for i in range(1, maxit + 1):
            fact = -fact * x / i
            if i != nm1:
                de = -fact / (i - nm1)
            else:
                iarsum = 0.0
                for k in range(1, nm1 + 1):
                    iarsum = iarsum + 1.0 / k

                de = fact * (-np.log(x) - euler + iarsum)
            expint = expint + de
            if np.abs(de) < np.abs(expint) * eps:
                break

    return expint


@numba_decorator
def wpbe_analy_erfc_approx_grad(rho, s, omega):
    """
    wPBE Enhancement Factor (erfc approx.,analytical, gradients)
    """

    Zero = 0
    One = 1
    Two = 2
    Three = 3
    Four = 4
    Five = 5
    Six = 6
    Seven = 7
    Eight = 8
    Nine = 9
    Ten = 10
    Fifteen = 15
    Sixteen = 16
    r36 = 36
    r64 = 64
    r81 = 81
    r256 = 256
    r384 = 384
    # r864 = 864
    # r1944 = 1944
    # r4374 = 4374
    r27 = 27
    # r48 = 48
    # r120 = 120
    r128 = 128
    r144 = 144
    r288 = 288
    r324 = 324
    # r512 = 512
    r729 = 729
    r20 = 20
    r32 = 32
    r243 = 243
    r2187 = 2187
    r6561 = 6561
    r40 = 40
    r12 = 12
    r25 = 25
    r30 = 30
    r54 = 54
    r75 = 75
    r105 = 105
    r135 = 135
    r1215 = 1215
    r15309 = 15309

    """
    General constants
    """
    f12 = 0.5
    f13 = One / Three
    f14 = 0.25
    # f18 = 0.125

    # f23 = Two * f13
    # f43 = Two * f23

    f32 = 1.5
    # f72 = 3.5
    f34 = 0.75
    f94 = 2.25
    f98 = 1.125
    f1516 = Fifteen / Sixteen

    pi = np.arccos(-One)
    pi2 = pi * pi
    # pi_23 = pi2**f13
    srpi = np.sqrt(pi)

    # Three_13 = Three**f13

    """
    Constants from fit
    """
    ea1 = -1.128223946706117
    ea2 = 1.452736265762971
    ea3 = -1.243162299390327
    ea4 = 0.971824836115601
    ea5 = -0.568861079687373
    ea6 = 0.246880514820192
    ea7 = -0.065032363850763
    ea8 = 0.008401793031216

    eb1 = 1.455915450052607

    """
    Constants for PBE hole
    """
    A = 1.0161144e0
    B = -3.7170836e-1
    C = -7.7215461e-2
    D = 5.7786348e-1
    E = -5.1955731e-2
    X = -Eight / Nine

    """
    Constants for fit of H(s) (PBE)
    """
    Ha1 = 9.79681e-3
    Ha2 = 4.10834e-2
    Ha3 = 1.87440e-1
    Ha4 = 1.20824e-3
    Ha5 = 3.47188e-2

    """
    Constants for F(H) (PBE)
    """
    Fc1 = 6.4753871e0
    Fc2 = 4.7965830e-1

    """
    Constants for polynomial expansion for EG for small s
    """
    EGa1 = -2.628417880e-2
    EGa2 = -7.117647788e-2
    EGa3 = 8.534541323e-2

    """
    Constants for large x expansion of exp(x)*ei(-x)
    """
    expei1 = 4.03640e0
    expei2 = 1.15198e0
    expei3 = 5.03627e0
    expei4 = 4.19160e0

    """
    Cutoff criterion below which to use polynomial expansion
    """
    EGscut = 8.0e-2
    wcutoff = 1.4e1
    expfcutoff = 7.0e2

    """
    Calculate prelim variables
    """
    xkf = (Three * pi2 * rho) ** f13
    # xkfrho = xkf * rho

    A2 = A * A
    A3 = A2 * A
    # A4 = A3 * A
    A12 = np.sqrt(A)
    A32 = A12 * A
    A52 = A32 * A
    # A72 = A52 * A

    w = omega / xkf
    w2 = w * w
    w3 = w2 * w
    w4 = w2 * w2
    w5 = w3 * w2
    w6 = w5 * w
    w7 = w6 * w
    w8 = w7 * w

    d1rw = -(One / (Three * rho)) * w

    X = -Eight / Nine

    s2 = s * s
    s3 = s2 * s
    s4 = s2 * s2
    s5 = s4 * s
    s6 = s5 * s

    """
    Calculate wPBE enhancement factor
    """
    Hnum = Ha1 * s2 + Ha2 * s4
    Hden = One + Ha3 * s4 + Ha4 * s5 + Ha5 * s6

    H = Hnum / Hden

    d1sHnum = Two * Ha1 * s + Four * Ha2 * s3
    d1sHden = Four * Ha3 * s3 + Five * Ha4 * s4 + Six * Ha5 * s5

    d1sH = (Hden * d1sHnum - Hnum * d1sHden) / (Hden * Hden)

    F = Fc1 * H + Fc2
    d1sF = Fc1 * d1sH

    """
    Change exponent of Gaussian if we're using the simple approx.
    """
    if w > wcutoff:
        eb1 = 2.0e0

    """
    Calculate helper variables (should be moved later on...)
    """
    Hsbw = s2 * H + eb1 * w2
    Hsbw2 = Hsbw * Hsbw
    Hsbw3 = Hsbw2 * Hsbw
    Hsbw4 = Hsbw3 * Hsbw
    Hsbw12 = np.sqrt(Hsbw)
    Hsbw32 = Hsbw12 * Hsbw
    Hsbw52 = Hsbw32 * Hsbw
    Hsbw72 = Hsbw52 * Hsbw

    d1sHsbw = d1sH * s2 + Two * s * H
    d1rHsbw = Two * eb1 * d1rw * w

    DHsbw = D + s2 * H + eb1 * w2
    DHsbw2 = DHsbw * DHsbw
    DHsbw3 = DHsbw2 * DHsbw
    DHsbw4 = DHsbw3 * DHsbw
    DHsbw5 = DHsbw4 * DHsbw
    DHsbw12 = np.sqrt(DHsbw)
    DHsbw32 = DHsbw12 * DHsbw
    DHsbw52 = DHsbw32 * DHsbw
    DHsbw72 = DHsbw52 * DHsbw
    DHsbw92 = DHsbw72 * DHsbw

    HsbwA94 = f94 * Hsbw / A
    HsbwA942 = HsbwA94 * HsbwA94
    HsbwA943 = HsbwA942 * HsbwA94
    HsbwA945 = HsbwA943 * HsbwA942
    HsbwA9412 = np.sqrt(HsbwA94)

    DHs = D + s2 * H
    DHs2 = DHs * DHs
    DHs3 = DHs2 * DHs
    DHs4 = DHs3 * DHs
    DHs72 = DHs3 * np.sqrt(DHs)
    DHs92 = DHs72 * DHs

    d1sDHs = Two * s * H + s2 * d1sH

    DHsw = DHs + w2
    DHsw2 = DHsw * DHsw
    DHsw52 = np.sqrt(DHsw) * DHsw2
    DHsw72 = DHsw52 * DHsw

    d1rDHsw = Two * d1rw * w

    if s > EGscut:
        G_a = srpi * (
            Fifteen * E
            + Six * C * (One + F * s2) * DHs
            + Four * B * (DHs2)
            + Eight * A * (DHs3)
        ) * (One / (Sixteen * DHs72)) - f34 * pi * np.sqrt(A) * np.exp(
            f94 * H * s2 / A
        ) * (
            One - qe_erf(f32 * s * np.sqrt(H / A))
        )

        d1sG_a = (
            (One / r32)
            * srpi
            * (
                (r36 * (Two * H + d1sH * s) / (A12 * np.sqrt(H / A)))
                + (One / DHs92)
                * (
                    -Eight * A * d1sDHs * DHs3
                    - r105 * d1sDHs * E
                    - r30 * C * d1sDHs * DHs * (One + s2 * F)
                    + r12 * DHs2 * (-B * d1sDHs + C * s * (d1sF * s + Two * F))
                )
                - (
                    (
                        r54
                        * np.exp(f94 * H * s2 / A)
                        * srpi
                        * s
                        * (Two * H + d1sH * s)
                        * qe_erfc(f32 * np.sqrt(H / A) * s)
                    )
                    / A12
                )
            )
        )

        G_b = (f1516 * srpi * s2) / DHs72

        d1sG_b = (Fifteen * srpi * s * (Four * DHs - Seven * d1sDHs * s)) / (
            r32 * DHs92
        )

        EG = -(f34 * pi + G_a) / G_b

        d1sEG = (-Four * d1sG_a * G_b + d1sG_b * (Four * G_a + Three * pi)) / (
            Four * G_b * G_b
        )

    else:
        EG = EGa1 + EGa2 * s2 + EGa3 * s4
        d1sEG = Two * EGa2 * s + Four * EGa3 * s3

    """
    Calculate the terms needed in any case
    """

    term2 = (
        DHs2 * B + DHs * C + Two * E + DHs * s2 * C * F + Two * s2 * EG
    ) / (Two * DHs3)

    d1sterm2 = (
        -Six * d1sDHs * (EG * s2 + E)
        + DHs2 * (-d1sDHs * B + s * C * (d1sF * s + Two * F))
        + Two
        * DHs
        * (Two * EG * s - d1sDHs * C + s2 * (d1sEG - d1sDHs * C * F))
    ) / (Two * DHs4)

    term3 = (
        -w
        * (
            Four * DHsw2 * B
            + Six * DHsw * C
            + Fifteen * E
            + Six * DHsw * s2 * C * F
            + Fifteen * s2 * EG
        )
        / (Eight * DHs * DHsw52)
    )

    d1sterm3 = (
        w
        * (
            Two
            * d1sDHs
            * DHsw
            * (
                Four * DHsw2 * B
                + Six * DHsw * C
                + Fifteen * E
                + Three * s2 * (Five * EG + Two * DHsw * C * F)
            )
            + DHs
            * (
                r75 * d1sDHs * (EG * s2 + E)
                + Four
                * DHsw2
                * (d1sDHs * B - Three * s * C * (d1sF * s + Two * F))
                - Six
                * DHsw
                * (
                    -Three * d1sDHs * C
                    + s
                    * (
                        Ten * EG
                        + Five * d1sEG * s
                        - Three * d1sDHs * s * C * F
                    )
                )
            )
        )
        / (Sixteen * DHs2 * DHsw72)
    )

    d1rterm3 = (
        -Two
        * d1rw
        * DHsw
        * (
            Four * DHsw2 * B
            + Six * DHsw * C
            + Fifteen * E
            + Three * s2 * (Five * EG + Two * DHsw * C * F)
        )
        + w
        * d1rDHsw
        * (
            r75 * (EG * s2 + E)
            + Two * DHsw * (Two * DHsw * B + Nine * C + Nine * s2 * C * F)
        )
    ) / (Sixteen * DHs * DHsw72)

    term4 = (
        -w3
        * (DHsw * C + Five * E + DHsw * s2 * C * F + Five * s2 * EG)
        / (Two * DHs2 * DHsw52)
    )

    d1sterm4 = (
        w3
        * (
            Four
            * d1sDHs
            * DHsw
            * (DHsw * C + Five * E + s2 * (Five * EG + DHsw * C * F))
            + DHs
            * (
                r25 * d1sDHs * (EG * s2 + E)
                - Two * DHsw2 * s * C * (d1sF * s + Two * F)
                + DHsw
                * (
                    Three * d1sDHs * C
                    + s
                    * (
                        -r20 * EG
                        - Ten * d1sEG * s
                        + Three * d1sDHs * s * C * F
                    )
                )
            )
        )
    ) / (Four * DHs3 * DHsw72)

    d1rterm4 = (
        w2
        * (
            -Six
            * d1rw
            * DHsw
            * (DHsw * C + Five * E + s2 * (Five * EG + DHsw * C * F))
            + w
            * d1rDHsw
            * (r25 * (EG * s2 + E) + Three * DHsw * C * (One + s2 * F))
        )
    ) / (Four * DHs2 * DHsw72)

    term5 = -w5 * (E + s2 * EG) / (DHs3 * DHsw52)

    d1sterm5 = (
        w5
        * (
            Six * d1sDHs * DHsw * (EG * s2 + E)
            + DHs
            * (
                -Two * DHsw * s * (Two * EG + d1sEG * s)
                + Five * d1sDHs * (EG * s2 + E)
            )
        )
    ) / (Two * DHs4 * DHsw72)

    d1rterm5 = (
        w4 * Five * (EG * s2 + E) * (-Two * d1rw * DHsw + d1rDHsw * w)
    ) / (Two * DHs3 * DHsw72)

    if (s > 0.0e0) or (w > 0.0e0):

        t10 = (f12) * A * np.log(Hsbw / DHsbw)
        t10d1 = f12 * A * (One / Hsbw - One / DHsbw)
        d1st10 = d1sHsbw * t10d1
        d1rt10 = d1rHsbw * t10d1

    """
    Calculate exp(x)*f(x) depending on size of x
    """
    if HsbwA94 < expfcutoff:
        piexperf = pi * np.exp(HsbwA94) * qe_erfc(HsbwA9412)
        # expei    = Exp(HsbwA94)*Ei(-HsbwA94)
        expei = np.exp(HsbwA94) * (-expint(1, HsbwA94))
    else:
        piexperf = pi * (
            One / (srpi * HsbwA9412)
            - One / (Two * np.sqrt(pi * HsbwA943))
            + Three / (Four * np.sqrt(pi * HsbwA945))
        )

        expei = (
            -(One / HsbwA94)
            * (HsbwA942 + expei1 * HsbwA94 + expei2)
            / (HsbwA942 + expei3 * HsbwA94 + expei4)
        )

    """
    Calculate the derivatives (based on the orig. expression)
    """
    piexperfd1 = -(Three * srpi * np.sqrt(Hsbw / A)) / (Two * Hsbw) + (
        Nine * piexperf
    ) / (Four * A)
    d1spiexperf = d1sHsbw * piexperfd1
    d1rpiexperf = d1rHsbw * piexperfd1

    expeid1 = f14 * (Four / Hsbw + (Nine * expei) / A)
    d1sexpei = d1sHsbw * expeid1
    d1rexpei = d1rHsbw * expeid1

    if w == Zero:
        # Fall back to original expression for the PBE hole
        t1 = -f12 * A * expei
        d1st1 = -f12 * A * d1sexpei
        d1rt1 = -f12 * A * d1rexpei

        # write(*,*) s, t1, t10, d1st1,d1rt1,d1rt10

        if s > 0.0e0:
            term1 = t1 + t10
            d1sterm1 = d1st1 + d1st10
            d1rterm1 = d1rt1 + d1rt10

            Fx_wpbe = X * (term1 + term2)

            d1sfx = X * (d1sterm1 + d1sterm2)
            d1rfx = X * d1rterm1
        else:
            Fx_wpbe = 1.0e0
            """
            % This is checked to be true for term1
            % How about the other terms???
            """
            d1sfx = 0.0e0
            d1rfx = 0.0e0

    elif w > wcutoff:
        # Use simple Gaussian approximation for large w

        # print *,rho,s," LARGE w"

        term1 = -f12 * A * (expei + np.log(DHsbw) - np.log(Hsbw))

        term1d1 = -A / (Two * DHsbw) - f98 * expei
        d1sterm1 = d1sHsbw * term1d1
        d1rterm1 = d1rHsbw * term1d1

        Fx_wpbe = X * (term1 + term2 + term3 + term4 + term5)

        d1sfx = X * (d1sterm1 + d1sterm2 + d1sterm3 + d1sterm4 + d1sterm5)

        d1rfx = X * (d1rterm1 + d1rterm3 + d1rterm4 + d1rterm5)
    else:
        # For everything else, use the full blown expression
        # First, we calculate the polynomials for the first term

        np1 = (
            -f32 * ea1 * A12 * w
            + r27 * ea3 * w3 / (Eight * A12)
            - r243 * ea5 * w5 / (r32 * A32)
            + r2187 * ea7 * w7 / (r128 * A52)
        )

        d1rnp1 = (
            -f32 * ea1 * d1rw * A12
            + (r81 * ea3 * d1rw * w2) / (Eight * A12)
            - (r1215 * ea5 * d1rw * w4) / (r32 * A32)
            + (r15309 * ea7 * d1rw * w6) / (r128 * A52)
        )

        np2 = (
            -A
            + f94 * ea2 * w2
            - r81 * ea4 * w4 / (Sixteen * A)
            + r729 * ea6 * w6 / (r64 * A2)
            - r6561 * ea8 * w8 / (r256 * A3)
        )

        d1rnp2 = (
            f12 * (Nine * ea2 * d1rw * w)
            - (r81 * ea4 * d1rw * w3) / (Four * A)
            + (r2187 * ea6 * d1rw * w5) / (r32 * A2)
            - (r6561 * ea8 * d1rw * w7) / (r32 * A3)
        )

        # The first term is

        t1 = f12 * (np1 * piexperf + np2 * expei)
        d1st1 = f12 * (d1spiexperf * np1 + d1sexpei * np2)
        d1rt1 = f12 * (
            d1rnp2 * expei
            + d1rpiexperf * np1
            + d1rexpei * np2
            + d1rnp1 * piexperf
        )

        # The factors for the main polynomoal in w and their derivatives

        f2 = (f12) * ea1 * srpi * A / DHsbw12
        f2d1 = -ea1 * srpi * A / (Four * DHsbw32)
        d1sf2 = d1sHsbw * f2d1
        d1rf2 = d1rHsbw * f2d1

        f3 = (f12) * ea2 * A / DHsbw
        f3d1 = -ea2 * A / (Two * DHsbw2)
        d1sf3 = d1sHsbw * f3d1
        d1rf3 = d1rHsbw * f3d1

        f4 = ea3 * srpi * (-f98 / Hsbw12 + f14 * A / DHsbw32)
        f4d1 = (
            ea3
            * srpi
            * ((Nine / (Sixteen * Hsbw32)) - (Three * A / (Eight * DHsbw52)))
        )
        d1sf4 = d1sHsbw * f4d1
        d1rf4 = d1rHsbw * f4d1

        f5 = (
            ea4
            * (One / r128)
            * (-r144 * (One / Hsbw) + r64 * (One / DHsbw2) * A)
        )
        f5d1 = ea4 * ((f98 / Hsbw2) - (A / DHsbw3))
        d1sf5 = d1sHsbw * f5d1
        d1rf5 = d1rHsbw * f5d1

        f6 = (
            ea5
            * (
                Three
                * srpi
                * (
                    Three * DHsbw52 * (Nine * Hsbw - Two * A)
                    + Four * Hsbw32 * A2
                )
            )
            / (r32 * DHsbw52 * Hsbw32 * A)
        )
        f6d1 = (
            ea5
            * srpi
            * (
                (r27 / (r32 * Hsbw52))
                - (r81 / (r64 * Hsbw32 * A))
                - ((Fifteen * A) / (Sixteen * DHsbw72))
            )
        )
        d1sf6 = d1sHsbw * f6d1
        d1rf6 = d1rHsbw * f6d1

        f7 = (
            ea6
            * (((r32 * A) / DHsbw3 + (-r36 + (r81 * s2 * H) / A) / Hsbw2))
            / r32
        )
        d1sf7 = (
            ea6
            * (
                Three
                * (
                    r27 * d1sH * DHsbw4 * Hsbw * s2
                    + Eight * d1sHsbw * A * (Three * DHsbw4 - Four * Hsbw3 * A)
                    + r54 * DHsbw4 * s * (Hsbw - d1sHsbw * s) * H
                )
            )
            / (r32 * DHsbw4 * Hsbw3 * A)
        )
        d1rf7 = (
            ea6
            * d1rHsbw
            * (
                (f94 / Hsbw3)
                - ((Three * A) / DHsbw4)
                - ((r81 * s2 * H) / (Sixteen * Hsbw3 * A))
            )
        )

        f8 = (
            ea7
            * (
                -Three
                * srpi
                * (
                    -r40 * Hsbw52 * A3
                    + Nine
                    * DHsbw72
                    * (r27 * Hsbw2 - Six * Hsbw * A + Four * A2)
                )
            )
            / (r128 * DHsbw72 * Hsbw52 * A2)
        )
        f8d1 = (
            ea7
            * srpi
            * (
                (r135 / (r64 * Hsbw72))
                + (r729 / (r256 * Hsbw32 * A2))
                - (r243 / (r128 * Hsbw52 * A))
                - ((r105 * A) / (r32 * DHsbw92))
            )
        )
        d1sf8 = d1sHsbw * f8d1
        d1rf8 = d1rHsbw * f8d1

        f9 = (
            r324 * ea6 * eb1 * DHsbw4 * Hsbw * A
            + ea8
            * (
                r384 * Hsbw3 * A3
                + DHsbw4 * (-r729 * Hsbw2 + r324 * Hsbw * A - r288 * A2)
            )
        ) / (r128 * DHsbw4 * Hsbw3 * A2)
        f9d1 = -((r81 * ea6 * eb1) / (Sixteen * Hsbw3 * A)) + ea8 * (
            (r27 / (Four * Hsbw4))
            + (r729 / (r128 * Hsbw2 * A2))
            - (r81 / (Sixteen * Hsbw3 * A))
            - ((r12 * A / DHsbw5))
        )
        d1sf9 = d1sHsbw * f9d1
        d1rf9 = d1rHsbw * f9d1

        t2t9 = (
            f2 * w
            + f3 * w2
            + f4 * w3
            + f5 * w4
            + f6 * w5
            + f7 * w6
            + f8 * w7
            + f9 * w8
        )
        d1st2t9 = (
            d1sf2 * w
            + d1sf3 * w2
            + d1sf4 * w3
            + d1sf5 * w4
            + d1sf6 * w5
            + d1sf7 * w6
            + d1sf8 * w7
            + d1sf9 * w8
        )
        d1rt2t9 = (
            d1rw * f2
            + d1rf2 * w
            + Two * d1rw * f3 * w
            + d1rf3 * w2
            + Three * d1rw * f4 * w2
            + d1rf4 * w3
            + Four * d1rw * f5 * w3
            + d1rf5 * w4
            + Five * d1rw * f6 * w4
            + d1rf6 * w5
            + Six * d1rw * f7 * w5
            + d1rf7 * w6
            + Seven * d1rw * f8 * w6
            + d1rf8 * w7
            + Eight * d1rw * f9 * w7
            + d1rf9 * w8
        )

        # The final value of term1 for 0 < omega < wcutoff is:

        term1 = t1 + t2t9 + t10

        d1sterm1 = d1st1 + d1st2t9 + d1st10
        d1rterm1 = d1rt1 + d1rt2t9 + d1rt10

        # The final value for the enhancement factor and its
        # derivatives is:

        Fx_wpbe = X * (term1 + term2 + term3 + term4 + term5)

        d1sfx = X * (d1sterm1 + d1sterm2 + d1sterm3 + d1sterm4 + d1sterm5)

        d1rfx = X * (d1rterm1 + d1rterm3 + d1rterm4 + d1rterm5)

    return Fx_wpbe, d1rfx, d1sfx


@numba_decorator
def pbexsr(RHO, GRHO, OMEGA):
    """
    NOTE, here sx is the total energy density,
    not just the gradient correction energy density as e.g. in pbex()
    And the same goes for the potentials V1X, V2X
    """

    # SMALL = 1e-20
    # SMAL2 = 1e-08
    US = 0.161620459673995492
    AX = -0.738558766382022406
    # UM = 0.2195149727645171
    # UK = 0.8040
    # UL = UM / UK
    f1 = -1.10783814957303361
    alpha = 2.0 / 3.0

    RS = RHO ** (1.0 / 3.0)
    VX = (4.0 / 3.0) * f1 * alpha * RS
    AA = GRHO
    RR = 1.0 / (RHO * RS)
    EX = AX / RR
    S2 = AA * RR * RR * US * US

    S = np.sqrt(S2)
    if S > 8.3:
        S = 8.572844 - 18.796223 / S2
    FX, D1X, D2X = wpbe_analy_erfc_approx_grad(RHO, S, OMEGA)
    SX = EX * FX
    DSDN = -4.0 / 3.0 * S / RHO
    V1X = VX * FX + (DSDN * D2X + D1X) * EX
    DSDG = US * RR
    V2X = EX * 1.0 / np.sqrt(AA) * DSDG * D2X

    return SX, V1X, V2X
