# -*- coding: utf-8 -*-
"""
Created on Mon May  6 21:27:31 2024

@author: Jun Gao
"""

import os
import shutil

# 删除所有的 pycache 文件夹
def delete_pycache():
    for root, dirs, files in os.walk(os.getcwd()[:-6]):
        for dir_name in dirs:
            if dir_name == "__pycache__":
                pycache_path = os.path.join(root, dir_name)
                print(f"Removing pycache folder: {pycache_path}")

                shutil.rmtree(pycache_path)


if __name__ == "__main__":
    delete_pycache()
