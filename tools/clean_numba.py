# -*- coding: utf-8 -*-
"""
Created on Mon May  6 21:49:07 2024

@author: Jun Gao
"""

import os

# 删除所有的由 numba 产生的 .nbc 或 .nbi 文件
def delete_numba_file():
    for root, dirs, files in os.walk(os.getcwd()[:-6]):
        for file in files:
            if file.endswith(('.nbc', '.nbi')):
                file_path = os.path.join(root, file)
                print(f"Removing Numba file: {file_path}")
                
                os.remove(file_path)

if __name__ == "__main__":
    delete_numba_file()
