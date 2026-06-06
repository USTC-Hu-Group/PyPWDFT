# -*- coding: utf-8 -*-
"""
Created on Mon Jul  1 18:06:28 2024

@author: Jun Gao
"""

from src.util.tools import (
    flatten,
    n2c,
    array_reshape,
    timer,
    cupy_free_all_blocks,
)


def isdf(mol, Phi, Psi, options):
    """
    Interpolative Separable Density Fitting, a THC algorithm.
    phi_i(r)*psi_j(r) = sum_{mu} zeta_mu(r)*phi_i(r_mu)*psi_j(r_mu)

    Parameters
    ----------
    mol : Molecule
        a Molecule object.
    Phi : array_like
        A set of wavefunctions
    Psi : array_like
        Another set of wavefunctions.
    options : Setksopt
        a PyPWDFT options class.

    Returns
    -------
    zeta_mu : array_like
        interpolation vectors (basis) for density fitting.
    ind_mu : array_like
        Indices of selected interpolation points.
    options : Setksopt
        a PyPWDFT options class.

    """

    from settings import kss

    if kss.ISCUPY:
        import cupy as np
    else:
        import numpy as np

    m1, n1 = Phi.shape
    m2, n2 = Psi.shape

    if m1 != m2:
        raise Exception(
            "Wrong inputs: row dimensions of Phi and Psi do not match"
        )

    np.random.seed(options.isdf_seed)

    isdf_get_ips = options.isdf_get_ips.upper()

    if options.isdf_ind_mu is None:
        stime_ips = timer(precise_timing_gpu=0)
        if isdf_get_ips == "KMEANS":
            # Compute weight function for grid points
            rk = options.isdf_rank

            isdf_weight = options.isdf_weight.upper()
            power = options.isdf_power

            print(
                f"Sampling IPs for ISDF with K-means(weight: {isdf_weight}; power:{power})"
            )

            if isdf_weight == "SM":
                weight = np.sum((np.abs(Phi)) ** power, axis=1) + np.sum(
                    (np.abs(Psi)) ** power, axis=1
                )
            elif isdf_weight == "PM":
                weight = np.sum((np.abs(Phi)) ** power, axis=1) * np.sum(
                    (np.abs(Psi)) ** power, axis=1
                )
            else:
                raise Exception(
                    f"! Unknown isdf_weight kind: {options.isdf_weight}"
                )

            # kmeans for indices of interpolation points
            ind_mu = kmeans(mol, rk, weight, options)
        elif isdf_get_ips == "QRCP":
            pass
        else:
            raise Exception(f"! Unknown isdf_get_ips: {options.isdf_get_ips}")

        timer(stime_ips, "IPs", precise_timing_gpu=0)
    else:
        ind_mu = options.isdf_ind_mu
        print("Keep the IPs unchanged ...")

    print(f"The number of interpolation points is {ind_mu.size}")

    stime_ivs = timer(precise_timing_gpu=0)
    zeta_mu = isdf_kernel(Phi, Psi, ind_mu, options)
    timer(stime_ivs, "IVs", precise_timing_gpu=0)

    return zeta_mu, ind_mu, options


def kmeans(mol, rk, weight, options):
    """
    The k-means clustering algorithm is used to solve the interpolation points (IPs).

    Parameters
    ----------
    mol : Molecule
        a Molecule object.
    rk : int
        number of categories in K-means.
    weight : array_like
        weight function.
    options : Setksopt
        a PyPWDFT options class.

    Returns
    -------
    ind_mu : array_like
        Indices of selected interpolation points.

    """

    from settings import kss

    if kss.ISCUPY:
        import cupy as np

        supercell = n2c(mol.supercell)
    else:
        import numpy as np

        supercell = mol.supercell

    n1 = mol.n1
    n2 = mol.n2
    n3 = mol.n3

    I, J, K = np.meshgrid(
        np.arange(n1) / n1 - np.where(np.arange(n1) >= n1 / 2, 1, 0),
        np.arange(n2) / n2 - np.where(np.arange(n2) >= n2 / 2, 1, 0),
        np.arange(n3) / n3 - np.where(np.arange(n3) >= n3 / 2, 1, 0),
        indexing="ij",
    )

    points = np.dot(
        np.vstack((flatten(I), flatten(J), flatten(K))).T, supercell
    )
    # |x|^2, |y|^2 从 |x|^2 中提取
    X_square = np.sum(points**2, axis=1).reshape((-1, 1))

    Nr = points.shape[0]

    if rk > Nr:
        raise Exception(f"The number of points Nr: {Nr} is less than rk: {rk}")

    np.random.seed(options.isdf_seed)

    # Step1: initial centroids index
    init = options.isdf_init.upper()
    if init == "RANDOM":
        lastCentroids_ind_mu = np.random.permutation(Nr)[:rk]
    else:
        raise Exception(
            f"! Unknown initialization method: {options.isdf_init}"
        )

    # nblock = int(rk / mol.nbnd)  # nblock = (Naux/Nband == t)
    nblock = 1

    # 对 Nr 依据 nblock 进行划分
    Nr_index_list = [0] * nblock
    Nr_div = Nr // nblock
    for i in range(nblock - 1):
        Nr_index_list[i] = np.arange(i * Nr_div, (i + 1) * Nr_div)
    Nr_index_list[-1] = np.arange((nblock - 1) * Nr_div, Nr)

    # 对 Naux 依据 nblock 进行划分
    Naux_index_list = [0] * nblock
    Naux_div = rk // nblock
    for i in range(nblock - 1):
        Naux_index_list[i] = np.arange(i * Naux_div, (i + 1) * Naux_div)
    Naux_index_list[-1] = np.arange((nblock - 1) * Naux_div, rk)

    index_min = np.zeros(Nr, dtype=np.int32)

    max_iteration = 100
    iteration = 0

    # distance between grids and centroids
    while True:
        # Step2: 通过给定的聚类中心将所有格点进行对应类的划分
        # 每个格点对于所有聚类中心是独立的
        # 将 Nr 拆分成 nblock 组循环求解进一步降低内存占用
        # 拆开 |x - y|^2 = |x|^2 + |y|^2 - 2x·y 降低内存使用
        centroids = points[lastCentroids_ind_mu, :]
        for i in range(nblock):
            points_i = points[Nr_index_list[i], :]
            XC = np.dot(points_i, centroids.T)
            XC *= 2
            dist = X_square[Nr_index_list[i]] - XC
            dist += X_square[lastCentroids_ind_mu].T
            index_min[Nr_index_list[i]] = np.argmin(dist, axis=1)
            del dist
            del XC

        # Step3: 更新聚类中心坐标
        centroids_new = np.zeros((rk, 3))
        for d in range(3):
            centroids_new[:, d] = np.bincount(
                index_min, weights=points[:, d] * weight, minlength=rk
            )
        total_weight_per_cluster = np.bincount(
            index_min, weights=weight, minlength=rk
        )
        centroids_new = (
            centroids_new / total_weight_per_cluster[:, None]
        )  # [rk, D]
        newCentroids_ind_mu = np.zeros(rk, dtype=np.int32)

        # Step4: 通过聚类中心坐标找到对应格点作为新的聚类中心
        # 每个聚类中心对于所有格点是独立的
        # 将 Naux 拆分成 nblock 组循环求解进一步降低内存占用
        # 拆开 |x - y|^2 = |x|^2 + |y|^2 - 2x·y 降低内存使用
        for i in range(nblock):
            centroids_new_i = centroids_new[Naux_index_list[i], :]
            XC = np.dot(points, centroids_new_i.T)
            XC *= 2
            dist = X_square - XC
            dist += np.sum(centroids_new_i**2, axis=1).reshape((1, -1))
            newCentroids_ind_mu[Naux_index_list[i]] = np.argmin(dist, axis=0)
            del dist
            del XC

        # The calculation will be stopped if one of two conditions is satisfied
        # reach the number of scheduled max_iteration or the centroids change within convergence criteria
        iteration += 1
        if iteration == max_iteration:
            print(f"K-Means reach max iterations {max_iteration}!")
            ind_mu = newCentroids_ind_mu
            break
        elif np.linalg.norm(newCentroids_ind_mu - lastCentroids_ind_mu) < 0.1:
            ind_mu = newCentroids_ind_mu
            break

        lastCentroids_ind_mu = newCentroids_ind_mu

    print(f"The number of iterations for K-means = {iteration}")

    if kss.MANUAL_CUPY_FREE:
        kss.max_gpu_usage = max(
            np.get_default_memory_pool().total_bytes(), kss.max_gpu_usage
        )

        if nblock != 1:
            # nblock = 1 -> 会留下两个大小为 Nr * Naux (float64) 的空闲内存块
            cupy_free_all_blocks()

    return ind_mu


def isdf_kernel(Phi, Psi, ind_mu, options):
    """
    The Least-squares fitting method is used to solve the interpolation vector (IVs).

    Parameters
    ----------
    Phi : array_like
        A set of wavefunctions
    Psi : array_like
        Another set of wavefunctions.
    ind_mu : array_like
        Indices of selected interpolation points.
    options : Setksopt
        a PyPWDFT options class.

    Returns
    -------
    zeta_mu : array_like
        interpolation vectors (basis) for density fitting.

    """

    from settings import kss

    if kss.ISCUPY:
        import cupy as np
    else:
        import numpy as np

    # Check the input parameters.
    if Phi.shape[0] != Psi.shape[0]:
        raise Exception(
            f"Wrong inputs: row dimensions of Phi:{Phi.shape[0]} and Psi:{Psi.shape[0]} do not match"
        )
    else:
        Nr = Phi.shape[0]

    Naux = ind_mu.size

    if Naux > Nr:
        raise Exception(f"Wrong inputs: Naux:{Naux} is larger than Nr:{Nr}!")

    if kss.MANUAL_CUPY_FREE:
        # TODO(Jun Gao): 这里是为了确保 C2 不会被分配到大小为 Nr * Naux (complex128) 的空闲内存块上
        Temp = np.zeros((Naux, Naux * 3))
        del Temp

    ind_mu = array_reshape(ind_mu.astype(np.int32), "2dto1d")

    if ind_mu.ndim != 1 or ind_mu.dtype != np.int32:
        raise Exception(
            f"Wrong inputs: ind_mu.ndim:{ind_mu.ndim}, ind_mu.dtype:{ind_mu.dtype}!"
        )

    # Least-squares fitting for interpolation vectors zeta_mu
    phi = Phi[ind_mu, :]
    psi = Psi[ind_mu, :]

    C1 = np.dot(Phi, phi.conj().T).real.copy()
    C1 *= np.dot(Psi, psi.conj().T).real
    C2 = C1[ind_mu, :].copy()

    flag = np.sum(np.abs(C2 - C2.T))
    if flag > 1e-16:
        print("Error introduced in C2")
        C2 = (C2 + C2.T) / 2

    if kss.MANUAL_CUPY_FREE:
        cupy_free_all_blocks()

    # performance: 1 < 2 < 3
    calculate_zeta_mu_method = 1
    # stime = timer(precise_timing_gpu=0)
    if calculate_zeta_mu_method == 1:
        zeta_mu = np.linalg.solve(C2.T, C1.T).T
        # timer(stime, "C1*C2^-1 [solve]", precise_timing_gpu=0)
    elif calculate_zeta_mu_method == 2:
        zeta_mu = np.dot(C1, np.linalg.pinv(C2))
        # timer(stime, "C1*C2^-1 [pinv]", precise_timing_gpu=0)
    elif calculate_zeta_mu_method == 3:
        zeta_mu = np.dot(C1, np.linalg.inv(C2))
        # timer(stime, "C1*C2^-1 [inv]", precise_timing_gpu=0)
    else:
        raise Exception("!!! calculate_zeta_mu_method must be 1, 2, 3")

    return zeta_mu
