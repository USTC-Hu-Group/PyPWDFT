# -*- coding: utf-8 -*-
"""
Created on Sun Sep 15 14:36:19 2024

@author: Jun Gao
"""


if __name__ == "__main__":
    from src.util.tools import cupy_set_device_id, set_cpu_affinity

    # CPU
    set_cpu_affinity(0)

    # GPU
    cupy_set_device_id(0)
