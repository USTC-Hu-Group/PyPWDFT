# -*- coding: utf-8 -*-
"""
Created on Tue Oct 28 19:58:57 2025

@author: Wenxin Peng; Jun Gao
"""


from settings import kss

if kss.ISCUPY:
    import cupy as np
else:
    import numpy as np


def pbexsrV(RHO, GRHO, OMEGA):
    """
    vectorized version of pbexsrF
    """

    return pbexsr(RHO, GRHO, OMEGA)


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

    ax = np.abs(x)

    erf = np.zeros_like(x)

    idxl = ax > 6.0
    erf[idxl] = np.sign(x[idxl])

    idxs = ax <= 0.47
    x2 = x[idxs] * x[idxs]
    erf[idxs] = (
        x[idxs]
        * (p1[0] + x2 * (p1[1] + x2 * (p1[2] + x2 * p1[3])))
        / (q1[0] + x2 * (q1[1] + x2 * (q1[2] + x2 * q1[3])))
    )

    idxm = ~idxl & ~idxs
    if np.count_nonzero(idxm):
        erf[idxm] = 1 - qe_erfc(x[idxm])
    return erf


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
    qe_erfc = np.zeros_like(x)
    """ax > 26.0"""
    idxll = ax > 26.0
    # erfc(26.0)=10^(-296); erfc( 9.0)=10^(-37);
    qe_erfc[idxll] = 0.0
    """ax > 4.0&ax<=26.0"""
    idxl = (ax > 4.0) & (ax <= 26.0)
    x2 = x[idxl] * x[idxl]
    xm2 = (1.0 / ax[idxl]) ** 2
    qe_erfc[idxl] = (
        (1.0 / ax[idxl])
        * np.exp(-x2)
        * (
            pim1
            + xm2
            * (
                p3[0]
                + xm2 * (p3[1] + xm2 * (p3[2] + xm2 * (p3[3] + xm2 * p3[4])))
            )
            / (
                q3[0]
                + xm2 * (q3[1] + xm2 * (q3[2] + xm2 * (q3[3] + xm2 * q3[4])))
            )
        )
    )
    """ax > 0.47&ax<=4.0"""
    idxm = (ax > 0.47) & (ax <= 4.0)
    x2 = x[idxm] ** 2
    qe_erfc[idxm] = (
        np.exp(-x2)
        * (
            p2[0]
            + ax[idxm]
            * (
                p2[1]
                + ax[idxm]
                * (
                    p2[2]
                    + ax[idxm]
                    * (
                        p2[3]
                        + ax[idxm]
                        * (
                            p2[4]
                            + ax[idxm]
                            * (p2[5] + ax[idxm] * (p2[6] + ax[idxm] * p2[7]))
                        )
                    )
                )
            )
        )
        / (
            q2[0]
            + ax[idxm]
            * (
                q2[1]
                + ax[idxm]
                * (
                    q2[2]
                    + ax[idxm]
                    * (
                        q2[3]
                        + ax[idxm]
                        * (
                            q2[4]
                            + ax[idxm]
                            * (q2[5] + ax[idxm] * (q2[6] + ax[idxm] * q2[7]))
                        )
                    )
                )
            )
        )
    )

    """ax<=0.47"""
    idxs = ax <= 0.47
    if np.count_nonzero(idxs):
        qe_erfc[idxs] = 1.0 - qe_erf(ax[idxs])

    # erf(-x)=-erf(x)  =>  erfc(-x) = 2-erfc(x)
    idzx = x < 0.0
    qe_erfc[idzx] = 2.0 - qe_erfc[idzx]

    return qe_erfc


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
    expint = np.zeros_like(x, dtype=np.float64)
    n = np.float64(n)
    if n == 0:
        expint = np.exp(-x) / x
        return expint
    nm1 = n - 1

    """x==0.0"""
    idxs = x == 0.0
    if np.any(idxs):
        expint[idxs] = 1.0 / nm1

    """x>1.0"""
    idxl = x > 1.0
    b = x[idxl] + n
    c = np.full_like(b, big, dtype=np.float64)
    d = 1 / b
    h = d

    for i in range(1, maxit + 1):
        a = -i * (nm1 + i)
        b = b + 2.0
        d = 1.0 / (a * d + b)
        c = b + a / c
        de = c * d
        h = h * de
        if np.all(np.abs(de - 1.0) <= eps):
            break

    expint[idxl] = h * np.exp(-x[idxl])

    """x<=1&x!=0"""
    idxm = (x <= 1) & (x != 0)

    if nm1 != 0:
        expint[idxm] = 1.0 / nm1
    else:
        expint[idxm] = -np.log(x[idxm]) - euler

    fact = np.full_like(x[idxm], 1.0, dtype=np.float64)
    "tobeexam"

    for i in range(1, maxit + 1):
        fact = -fact * x[idxm] / i
        if i != nm1:
            de = -fact / (i - nm1)
        else:
            iarsum = 0.0
            for k in range(1, nm1 + 1):
                iarsum = iarsum + 1.0 / k

            de = fact * (-np.log(x[idxm]) - euler + iarsum)
        expint[idxm] = expint[idxm] + de
        if np.all(np.abs(de) < np.abs(expint[idxm]) * eps):
            break

    return expint


def wpbe_analy_erfc_approx_grad(rho, s, omega):
    """
    wPBE Enhancement Factor (erfc approx.,analytical, gradients)
    """
    # Zero = 0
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
    eb1 = eb1 * np.ones_like(rho)
    eb1[w > wcutoff] = 2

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
    idxsl = s > EGscut
    idxss = s <= EGscut
    EG = np.zeros_like(s)
    d1sEG = np.zeros_like(s)
    EG[idxsl] = -(f34 * pi + G_a[idxsl]) / G_b[idxsl]

    d1sEG[idxsl] = (
        -Four * d1sG_a[idxsl] * G_b[idxsl]
        + d1sG_b[idxsl] * (Four * G_a[idxsl] + Three * pi)
    ) / (Four * G_b[idxsl] * G_b[idxsl])

    EG[idxss] = EGa1 + EGa2 * s2[idxss] + EGa3 * s4[idxss]
    d1sEG[idxss] = Two * EGa2 * s[idxss] + Four * EGa3 * s3[idxss]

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

    """
    Calculate exp(x)*f(x) depending on size of x
    """
    idxhs = HsbwA94 < expfcutoff
    idxhl = HsbwA94 >= expfcutoff
    piexperf = np.zeros_like(s)
    expei = np.zeros_like(s)
    piexperf[idxhs] = pi * np.exp(HsbwA94[idxhs]) * qe_erfc(HsbwA9412[idxhs])

    expei[idxhs] = np.exp(HsbwA94[idxhs]) * (-expint(1, HsbwA94[idxhs]))

    piexperf[idxhl] = pi * (
        One / (srpi * HsbwA9412[idxhl])
        - One / (Two * np.sqrt(pi * HsbwA943[idxhl]))
        + Three / (Four * np.sqrt(pi * HsbwA945[idxhl]))
    )

    expei[idxhl] = (
        -(One / HsbwA94[idxhl])
        * (HsbwA942[idxhl] + expei1 * HsbwA94[idxhl] + expei2)
        / (HsbwA942[idxhl] + expei3 * HsbwA94[idxhl] + expei4)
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

    # 线性化
    idxws = w == 0
    idxws_iz = idxws & (s == 0)
    idxws_nz = idxws & (s > 0)
    idxwl = w > wcutoff
    idxwm = (w != 0) & (w <= wcutoff)

    idxt10 = idxws_nz | idxwm
    t10 = np.zeros_like(s)
    d1st10 = np.zeros_like(s)
    d1rt10 = np.zeros_like(s)
    t10[idxt10] = f12 * A * np.log(Hsbw[idxt10] / DHsbw[idxt10])
    t10d1 = f12 * A / Hsbw[idxt10] - f12 * A / DHsbw[idxt10]
    d1st10[idxt10] = d1sHsbw[idxt10] * t10d1
    d1rt10[idxt10] = d1rHsbw[idxt10] * t10d1

    Fx_wpbe = np.zeros_like(s)
    d1sfx = np.zeros_like(s)
    d1rfx = np.zeros_like(s)
    # Fall back to original expression for the PBE hole
    """w == 0 & s == 0"""
    Fx_wpbe[idxws_iz] = 1
    d1sfx[idxws_iz] = 0
    d1rfx[idxws_iz] = 0
    """w == 0 & s > 0"""
    t1 = -f12 * A * expei[idxws_nz]
    d1st1 = -f12 * A * d1sexpei[idxws_nz]
    d1rt1 = -f12 * A * d1rexpei[idxws_nz]

    # write(*,*) s, t1, t10, d1st1,d1rt1,d1rt10

    term1 = t1 + t10[idxws_nz]
    d1sterm1 = d1st1 + d1st10[idxws_nz]
    d1rterm1 = d1rt1 + d1rt10[idxws_nz]

    Fx_wpbe[idxws_nz] = X * (term1 + term2[idxws_nz])

    d1sfx[idxws_nz] = X * (d1sterm1 + d1sterm2[idxws_nz])
    d1rfx[idxws_nz] = X * d1rterm1

    # Use simple Gaussian approximation for large w

    # print *,rho,s," LARGE w"
    """w > wcutoff"""
    term1 = (
        -f12 * A * (expei[idxwl] + np.log(DHsbw[idxwl]) - np.log(Hsbw[idxwl]))
    )

    term1d1 = -A / (Two * DHsbw[idxwl]) - f98 * expei[idxwl]
    d1sterm1 = d1sHsbw[idxwl] * term1d1
    d1rterm1 = d1rHsbw[idxwl] * term1d1

    Fx_wpbe[idxwl] = X * (
        term1 + term2[idxwl] + term3[idxwl] + term4[idxwl] + term5[idxwl]
    )

    d1sfx[idxwl] = X * (
        d1sterm1
        + d1sterm2[idxwl]
        + d1sterm3[idxwl]
        + d1sterm4[idxwl]
        + d1sterm5[idxwl]
    )

    d1rfx[idxwl] = X * (
        d1rterm1 + d1rterm3[idxwl] + d1rterm4[idxwl] + d1rterm5[idxwl]
    )

    # For everything else, use the full blown expression
    # First, we calculate the polynomials for the first term
    """ 0 < w <= wcutoff"""
    w = w[idxwm]
    d1rw = d1rw[idxwm]
    np1 = (
        -f32 * ea1 * A12 * w
        + r27 * ea3 * w3[idxwm] / (Eight * A12)
        - r243 * ea5 * w5[idxwm] / (r32 * A32)
        + r2187 * ea7 * w7[idxwm] / (r128 * A52)
    )

    d1rnp1 = (
        -f32 * ea1 * d1rw * A12
        + (r81 * ea3 * d1rw * w2[idxwm]) / (Eight * A12)
        - (r1215 * ea5 * d1rw * w4[idxwm]) / (r32 * A32)
        + (r15309 * ea7 * d1rw * w6[idxwm]) / (r128 * A52)
    )

    np2 = (
        -A
        + f94 * ea2 * w2[idxwm]
        - r81 * ea4 * w4[idxwm] / (Sixteen * A)
        + r729 * ea6 * w6[idxwm] / (r64 * A2)
        - r6561 * ea8 * w8[idxwm] / (r256 * A3)
    )

    d1rnp2 = (
        f12 * (Nine * ea2 * d1rw * w)
        - (r81 * ea4 * d1rw * w3[idxwm]) / (Four * A)
        + (r2187 * ea6 * d1rw * w5[idxwm]) / (r32 * A2)
        - (r6561 * ea8 * d1rw * w7[idxwm]) / (r32 * A3)
    )

    # The first term is

    t1 = f12 * (np1 * piexperf[idxwm] + np2 * expei[idxwm])
    d1st1 = f12 * (d1spiexperf[idxwm] * np1 + d1sexpei[idxwm] * np2)
    d1rt1 = f12 * (
        d1rnp2 * expei[idxwm]
        + d1rpiexperf[idxwm] * np1
        + d1rexpei[idxwm] * np2
        + d1rnp1 * piexperf[idxwm]
    )
    d1sHsbw = d1sHsbw[idxwm]
    d1rHsbw = d1rHsbw[idxwm]
    Hsbw = Hsbw[idxwm]
    Hsbw2 = Hsbw2[idxwm]
    Hsbw3 = Hsbw3[idxwm]
    Hsbw4 = Hsbw4[idxwm]
    Hsbw12 = Hsbw12[idxwm]
    Hsbw32 = Hsbw32[idxwm]
    Hsbw52 = Hsbw52[idxwm]
    Hsbw72 = Hsbw72[idxwm]

    # The factors for the main polynomoal in w and their derivatives

    f2 = (f12) * ea1 * srpi * A / DHsbw12[idxwm]
    f2d1 = -ea1 * srpi * A / (Four * DHsbw32[idxwm])
    d1sf2 = d1sHsbw * f2d1
    d1rf2 = d1rHsbw * f2d1

    f3 = (f12) * ea2 * A / DHsbw[idxwm]
    f3d1 = -ea2 * A / (Two * DHsbw2[idxwm])
    d1sf3 = d1sHsbw * f3d1
    d1rf3 = d1rHsbw * f3d1

    f4 = ea3 * srpi * (-f98 / Hsbw12 + f14 * A / DHsbw32[idxwm])
    f4d1 = (
        ea3
        * srpi
        * (
            (Nine / (Sixteen * Hsbw32))
            - (Three * A / (Eight * DHsbw52[idxwm]))
        )
    )
    d1sf4 = d1sHsbw * f4d1
    d1rf4 = d1rHsbw * f4d1

    f5 = (
        ea4
        * (One / r128)
        * (-r144 * (One / Hsbw) + r64 * (One / DHsbw2[idxwm]) * A)
    )
    f5d1 = ea4 * ((f98 / Hsbw2) - (A / DHsbw3[idxwm]))
    d1sf5 = d1sHsbw * f5d1
    d1rf5 = d1rHsbw * f5d1

    f6 = (
        ea5
        * (
            Three
            * srpi
            * (
                Three * DHsbw52[idxwm] * (Nine * Hsbw - Two * A)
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
            - ((Fifteen * A) / (Sixteen * DHsbw72[idxwm]))
        )
    )
    d1sf6 = d1sHsbw * f6d1
    d1rf6 = d1rHsbw * f6d1

    f7 = (
        ea6
        * (
            (
                (r32 * A) / DHsbw3[idxwm]
                + (-r36 + (r81 * s2[idxwm] * H[idxwm]) / A) / Hsbw2
            )
        )
        / r32
    )
    d1sf7 = (
        ea6
        * (
            Three
            * (
                r27 * d1sH[idxwm] * DHsbw4[idxwm] * Hsbw * s2
                + Eight
                * d1sHsbw
                * A
                * (Three * DHsbw4[idxwm] - Four * Hsbw3 * A)
                + r54
                * DHsbw4[idxwm]
                * s[idxwm]
                * (Hsbw - d1sHsbw * s[idxwm])
                * H[idxwm]
            )
        )
        / (r32 * DHsbw4[idxwm] * Hsbw3 * A)
    )
    d1rf7 = (
        ea6
        * d1rHsbw
        * (
            (f94 / Hsbw3)
            - ((Three * A) / DHsbw4[idxwm])
            - ((r81 * s2[idxwm] * H[idxwm]) / (Sixteen * Hsbw3 * A))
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
                * DHsbw72[idxwm]
                * (r27 * Hsbw2 - Six * Hsbw * A + Four * A2)
            )
        )
        / (r128 * DHsbw72[idxwm] * Hsbw52 * A2)
    )
    f8d1 = (
        ea7
        * srpi
        * (
            (r135 / (r64 * Hsbw72))
            + (r729 / (r256 * Hsbw32 * A2))
            - (r243 / (r128 * Hsbw52 * A))
            - ((r105 * A) / (r32 * DHsbw92[idxwm]))
        )
    )
    d1sf8 = d1sHsbw * f8d1
    d1rf8 = d1rHsbw * f8d1

    f9 = (
        r324 * ea6 * eb1[idxwm] * DHsbw4[idxwm] * Hsbw * A
        + ea8
        * (
            r384 * Hsbw3 * A3
            + DHsbw4[idxwm] * (-r729 * Hsbw2 + r324 * Hsbw * A - r288 * A2)
        )
    ) / (r128 * DHsbw4[idxwm] * Hsbw3 * A2)
    f9d1 = -(r81 * ea6 * eb1[idxwm] / (Sixteen * Hsbw3 * A)) + ea8 * (
        (r27 / (Four * Hsbw4))
        + (r729 / (r128 * Hsbw2 * A2))
        - (r81 / (Sixteen * Hsbw3 * A))
        - ((r12 * A / DHsbw5[idxwm]))
    )
    d1sf9 = d1sHsbw * f9d1
    d1rf9 = d1rHsbw * f9d1

    t2t9 = (
        f2 * w
        + f3 * w2[idxwm]
        + f4 * w3[idxwm]
        + f5 * w4[idxwm]
        + f6 * w5[idxwm]
        + f7 * w6[idxwm]
        + f8 * w7[idxwm]
        + f9 * w8[idxwm]
    )
    d1st2t9 = (
        d1sf2 * w
        + d1sf3 * w2[idxwm]
        + d1sf4 * w3[idxwm]
        + d1sf5 * w4[idxwm]
        + d1sf6 * w5[idxwm]
        + d1sf7 * w6[idxwm]
        + d1sf8 * w7[idxwm]
        + d1sf9 * w8[idxwm]
    )
    d1rt2t9 = (
        d1rw * f2
        + d1rf2 * w
        + Two * d1rw * f3 * w
        + d1rf3 * w2[idxwm]
        + Three * d1rw * f4 * w2[idxwm]
        + d1rf4 * w3[idxwm]
        + Four * d1rw * f5 * w3[idxwm]
        + d1rf5 * w4[idxwm]
        + Five * d1rw * f6 * w4[idxwm]
        + d1rf6 * w5[idxwm]
        + Six * d1rw * f7 * w5[idxwm]
        + d1rf7 * w6[idxwm]
        + Seven * d1rw * f8 * w6[idxwm]
        + d1rf8 * w7[idxwm]
        + Eight * d1rw * f9 * w7[idxwm]
        + d1rf9 * w8[idxwm]
    )

    # The final value of term1 for 0 < omega < wcutoff is:

    term1 = t1 + t2t9 + t10[idxwm]

    d1sterm1 = d1st1 + d1st2t9 + d1st10[idxwm]
    d1rterm1 = d1rt1 + d1rt2t9 + d1rt10[idxwm]

    # The final value for the enhancement factor and its
    # derivatives is:

    Fx_wpbe[idxwm] = X * (
        term1 + term2[idxwm] + term3[idxwm] + term4[idxwm] + term5[idxwm]
    )

    d1sfx[idxwm] = X * (
        d1sterm1
        + d1sterm2[idxwm]
        + d1sterm3[idxwm]
        + d1sterm4[idxwm]
        + d1sterm5[idxwm]
    )

    d1rfx[idxwm] = X * (
        d1rterm1 + d1rterm3[idxwm] + d1rterm4[idxwm] + d1rterm5[idxwm]
    )

    return Fx_wpbe, d1rfx, d1sfx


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
    VX = ((4.0 / 3.0) * f1 * alpha) * RS
    AA = GRHO
    RR = 1.0 / (RHO * RS)
    EX = AX / RR
    S2 = AA * RR * RR * US * US

    S = np.sqrt(S2)
    S[S > 8.3] = 8.572844 - 18.796223 / S2[S > 8.3]
    FX, D1X, D2X = wpbe_analy_erfc_approx_grad(RHO, S, OMEGA)
    SX = EX * FX
    DSDN = -4.0 / 3.0 * S / RHO
    V1X = VX * FX + (DSDN * D2X + D1X) * EX
    DSDG = US * RR
    V2X = EX * 1.0 / np.sqrt(AA) * DSDG * D2X

    return SX, V1X, V2X
