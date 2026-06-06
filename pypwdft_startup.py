# -*- coding: utf-8 -*-
"""
Created on Sat May 20 20:40:05 2023

@author: Jun Gao
"""

import os
import sys


def program_initialization(thread_count=-1, root=None):
    """
    Program initialization function, including loading environment,
    setting thread count, and saving root path.

    Parameters
    ----------
    thread_count : int, optional
        Thread count. Valid options are -1, 0, positive integer.
        -1: By default, thread Settings are not actively performed.
         0: Set the thread count to the number of physical cores.
         When a positive integer is provided, customize the thread
         count accordingly.

    """

    # 加载环境
    if root is None:
        root_path = os.getcwd()
    else:
        root_path = root

    for dirpath, a, b in os.walk(os.path.join(root_path, "src")):
        if dirpath[-11:] != "__pycache__" and dirpath not in sys.path:
            sys.path.insert(0, dirpath)

    # 保存根目录
    os.environ["PyPWDFT_ROOT_PATH"] = root_path

    sys.__stdout__ = sys.stdout

    # 设置线程数目
    if thread_count == -1:
        print("Thread count: Keep default")
    else:
        if thread_count == 0:
            num_threads = str(int(os.cpu_count() / 2))
        elif isinstance(thread_count, int) and thread_count > 0:
            num_threads = str(thread_count)
        else:
            raise Exception(
                "!!! Parameter setting error : num_threads should be an integer"
            )

        os.environ["OMP_NUM_THREADS"] = num_threads
        os.environ["OPENBLAS_NUM_THREADS"] = num_threads
        os.environ["MKL_NUM_THREADS"] = num_threads
        os.environ["VECLIB_MAXIMUM_THREADS"] = num_threads
        os.environ["NUMEXPR_NUM_THREADS"] = num_threads
        print(f"Thread count: {num_threads}")


if __name__ == "__main__":
    program_initialization(0)

    from src.util.tools import banner

    banner()
