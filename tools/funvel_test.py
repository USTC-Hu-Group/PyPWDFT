# -*- coding: utf-8 -*-
"""
Created on Sat May 25 14:00:58 2024

@author: Jun Gao
"""

import numpy as np
import scipy as sp
import time
from logger import kslog
from settings import kss
from src.util.tools import (
    get_nthreads,
    cupy_free_all_blocks,
    cupy_set_limit,
    cupy_set_device_id,
    cupy_stream_synchronize,
)

kss.setup(scipy=1, cupy=1)
kss.setup(fft_ovr=1)
kss.setup(klft=2)

# cupy_set_limit(0, size=32)
# cupy_set_device_id(1)

"""parameter setting"""
info_dict = {}
info_dict["is_log"] = 0
info_dict["fun_type"] = 2
info_dict["is_complex"] = 1

info_dict["block"] = 0
info_dict["layer"] = 0

nn = 50
info_dict["row"] = nn
info_dict["col"] = nn
info_dict["layer"] = nn

info_dict["n_cycle"] = 20

funtype2name = {
    1: "fftn",
    2: "ifftn",
    3: "matmul",
    4: "multiply",
    5: "solve",
    6: "ges",
}

# --------------------------------------------------------------------------------------------------
def parameter_print(info_dict):
    print("")
    print("***** parameter information *****")
    print("NumCompThreads: ", get_nthreads())
    print("scipy         : ", kss.ISSCIPY)
    print("cupy          : ", kss.ISCUPY)
    print("complex       : ", info_dict["is_complex"])
    print("fun_type      : ", info_dict["fun_type"])
    print("fun_name      : ", info_dict["fun_name"])
    print("n_cycle       : ", info_dict["n_cycle"])
    print("row_array     : ", info_dict["row"])
    print("col_array     : ", info_dict["col"])
    print("layer_array   : ", info_dict["layer"])
    print("block_array   : ", info_dict["block"])


def array_bulid(info_dict, i, fun_name):
    row = info_dict["row"] * i
    col = info_dict["col"] * i
    layer = info_dict["layer"] * i
    block = info_dict["block"] * i

    iscomplex = info_dict["is_complex"]

    B = None

    if row > 0 and col > 0:
        if layer == 0 and block == 0:
            ndim = 2
        elif layer > 0 and block == 0:
            ndim = 3
        elif layer > 0 and block > 0:
            ndim = 4
    else:
        raise Exception("! wrong in info_dict")

    if fun_name in ["fftn", "ifftn"]:
        if ndim != 3:
            raise Exception("! Wrong in fftn/ifftn ndim")

        if iscomplex:
            A_real = rand_bulid(row, col, layer)
            A_imag = rand_bulid(row, col, layer)
            A = A_real + 1j * A_imag
            del A_real, A_imag
        else:
            A = rand_bulid(row, col, layer)

    if fun_name in ["matmul", "multiply", "slove", "ges"]:
        if ndim != 2:
            raise Exception("! Wrong in matmul/multiply ndim")

        if iscomplex:
            A_real = rand_bulid(row, col)
            A_imag = rand_bulid(row, col)
            A = A_real + 1j * A_imag
            del A_real, A_imag

            B_real = rand_bulid(row, col)
            B_imag = rand_bulid(row, col)
            B = B_real + 1j * B_imag
            del B_real, B_imag
        else:
            A = rand_bulid(row, col)
            B = rand_bulid(row, col)

        if fun_name == "ges":
            A = (A + A.conj().T) / 2
            B = B @ B.conj().T

    return A, B


def rand_bulid(*dims):
    nseed = 0

    if kss.ISCUPY:
        import cupy as cp

        cp.random.seed(nseed)
        rand_array = cp.random.rand(*dims).astype(cp.float64)
    else:
        np.random.seed(nseed)
        rand_array = np.random.rand(*dims).astype(np.float64)

    return rand_array


def test_vel(A, B, fun_name):
    ovr = kss.FFT_OVERWRITE == 1
    nthreads = get_nthreads()

    if fun_name == "fftn":
        if kss.ISCUPY:
            if kss.ISSCIPY:
                import cupyx as cpx
                import cupy as cp
                
                start_event = cp.cuda.Event()
                end_event = cp.cuda.Event()
                start_event.record()
                
                cpx.scipy.fft.fftn(A, axes=(0, 1, 2), overwrite_x=ovr)
                
                end_event.record()
                end_event.synchronize()
                elapsed_time_s = cp.cuda.get_elapsed_time(start_event, end_event) / 1000
                del start_event, end_event
                stime, etime = 0, elapsed_time_s
                
            else:
                import cupy as cp

                start_event = cp.cuda.Event()
                end_event = cp.cuda.Event()
                start_event.record()
                
                cp.fft.fftn(A, axes=(0, 1, 2))
                
                end_event.record()
                end_event.synchronize()
                elapsed_time_s = cp.cuda.get_elapsed_time(start_event, end_event) / 1000
                del start_event, end_event
                stime, etime = 0, elapsed_time_s

        else:
            if kss.ISSCIPY:
                from scipy.fft import fftn

                stime = time.time()
                fftn(A, axes=(0, 1, 2), workers=nthreads, overwrite_x=ovr)
                etime = time.time()
            else:
                stime = time.time()
                np.fft.fftn(A, axes=(0, 1, 2))
                etime = time.time()

    elif fun_name == "ifftn":
        if kss.ISCUPY:
            if kss.ISSCIPY:
                import cupyx as cpx
                import cupy as cp
                
                start_event = cp.cuda.Event()
                end_event = cp.cuda.Event()
                start_event.record()
                
                cpx.scipy.fft.ifftn(A, axes=(0, 1, 2), overwrite_x=ovr)
                
                end_event.record()
                end_event.synchronize()
                elapsed_time_s = cp.cuda.get_elapsed_time(start_event, end_event) / 1000
                del start_event, end_event
                stime, etime = 0, elapsed_time_s
                
            else:
                import cupy as cp

                start_event = cp.cuda.Event()
                end_event = cp.cuda.Event()
                start_event.record()
                
                cp.fft.ifftn(A, axes=(0, 1, 2))
                
                end_event.record()
                end_event.synchronize()
                elapsed_time_s = cp.cuda.get_elapsed_time(start_event, end_event) / 1000
                del start_event, end_event
                stime, etime = 0, elapsed_time_s

        else:
            if kss.ISSCIPY:
                from scipy.fft import ifftn

                stime = time.time()
                ifftn(A, axes=(0, 1, 2), workers=nthreads, overwrite_x=ovr)
                etime = time.time()
            else:
                stime = time.time()
                np.fft.ifftn(A, axes=(0, 1, 2))
                etime = time.time()

    elif fun_name == "matmul":
        if kss.ISCUPY:
            import cupyx as cpx
            import cupy as cp
            
            start_event = cp.cuda.Event()
            end_event = cp.cuda.Event()
            start_event.record()
            
            cp.dot(A, B)
            
            end_event.record()
            end_event.synchronize()
            elapsed_time_s = cp.cuda.get_elapsed_time(start_event, end_event) / 1000
            del start_event, end_event
            stime, etime = 0, elapsed_time_s
        else:
            stime = time.time()
            np.dot(A, B)
            etime = time.time()

    elif fun_name == "multiply":
        if kss.ISCUPY:
            import cupyx as cpx
            import cupy as cp
            
            start_event = cp.cuda.Event()
            end_event = cp.cuda.Event()
            start_event.record()
            
            A * B
            
            end_event.record()
            end_event.synchronize()
            elapsed_time_s = cp.cuda.get_elapsed_time(start_event, end_event) / 1000
            del start_event, end_event
            stime, etime = 0, elapsed_time_s
        else:
            stime = time.time()
            A * B
            etime = time.time()

    elif fun_name == "ges":
        if kss.ISCUPY:
            import cupyx as cpx
            import cupy as cp
            
            start_event = cp.cuda.Event()
            end_event = cp.cuda.Event()
            start_event.record()
            
            L = cp.linalg.cholesky(B)
            L_T = L.conj().T
            _, S = cp.linalg.eigh(
                cp.dot(cp.linalg.solve(L, A), cp.linalg.inv(L_T))
            )
            cp.linalg.solve(L_T, S)
            
            end_event.record()
            end_event.synchronize()
            elapsed_time_s = cp.cuda.get_elapsed_time(start_event, end_event) / 1000
            del start_event, end_event
            stime, etime = 0, elapsed_time_s
        else:
            from scipy.linalg import eigh

            stime = time.time()
            eigh(A, B, lower=True)
            etime = time.time()

    elif fun_name == "slove":
        if kss.ISCUPY:
            import cupyx as cpx
            import cupy as cp
            
            start_event = cp.cuda.Event()
            end_event = cp.cuda.Event()
            start_event.record()
            
            cp.linalg.solve(A, B)
            
            end_event.record()
            end_event.synchronize()
            elapsed_time_s = cp.cuda.get_elapsed_time(start_event, end_event) / 1000
            del start_event, end_event
            stime, etime = 0, elapsed_time_s
        else:
            stime = time.time()
            np.linalg.solve(A, B)
            etime = time.time()

    del A, B

    return etime - stime


def funvel_test(info_dict, fun_name):
    print("")
    print(f"***** time information for {fun_name} *****")

    row = info_dict["row"]
    col = info_dict["col"]
    layer = info_dict["layer"]
    block = info_dict["block"]

    time_list = [None] * info_dict["n_cycle"]
    for i in range(0, info_dict["n_cycle"]):
        ii = i + 1

        # free_all_blocks()

        A, B = array_bulid(info_dict, ii, fun_name)
        time_list[i] = test_vel(A, B, fun_name)

        print(
            f"dimensions: {row * ii} * {col * ii} * {layer * ii} * {block * ii}"
        )
        print(time_list[i])

    print("")
    print(f"time_list = {time_list}")


# --------------------------------------------------------------------------------------------------


if __name__ == "__main__":
    info_dict["fun_name"] = funtype2name[info_dict["fun_type"]]

    if info_dict["is_log"]:
        kslog.start

    parameter_print(info_dict)

    funvel_test(info_dict, info_dict["fun_name"])

    if info_dict["is_log"]:
        kslog.end
