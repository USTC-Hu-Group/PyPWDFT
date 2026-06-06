# -*- coding: utf-8 -*-
"""
Created on Sun Sep 15 16:06:56 2024

@author: Jun Gao
"""


if __name__ == "__main__":
    from src.util.tools import cupy_get_device_id, get_cpu_affinity
    
    # CPU
    get_cpu_affinity()
    
    # GPU
    cupy_get_device_id()
