# -*- coding: utf-8 -*-
"""
Created on Tue Sep 19 15:16:34 2023

@author: Jun Gao
"""

#--------------------------------------------------------------------
'''
    请先运行主目录下的 pypwdft_startup.py 文件进行程序初始化
'''
#--------------------------------------------------------------------
import sys
path = r"/your/pypwdft/path"
sys.path.append(path)
from pypwdft_startup import program_initialization
program_initialization(1, path)

from settings import kss
kss.setup(detail=2, scipy=1, fftw=0, cupy=1, numba=0, tqdm=0)
#kss.setup(fft_ovr=1, dcopy=-1)
kss.setup(klft=2)
kss.setup(cpfree=1, fft3=1)

import numpy as np
from src.base.atom import Atom
from src.base.molecule import Molecule
from setksopt import Setksopt
from logger import kslog
from scf import scf

kslog.start

a1 = Atom('si')

atomlist0 = [a1]*32

C = 10.2625 *np.eye(3)

redxyz1 = [
    [0.000000000,         0.000000000,         0.000000000,], 
    [0.000000000,         0.500000000,         0.500000000,],
    [0.500000000,         0.000000000,         0.500000000,],
    [0.500000000,         0.500000000,         0.000000000,],
    [0.750000000,         0.250000000,         0.750000000,],
    [0.250000000,         0.250000000,         0.250000000,],
    [0.250000000,         0.750000000,         0.750000000,],
    [0.750000000,         0.750000000,         0.250000000,],
]
redxyz1 = np.array(redxyz1)
redxyz2 = np.copy(redxyz1)
redxyz2[:,2] += 1
redxyz3 = np.copy(redxyz2)
redxyz3[:,1] += 1
redxyz4 = np.copy(redxyz1)
redxyz4[:,1] += 1
redxyz = np.vstack((redxyz1, redxyz2, redxyz3, redxyz4))
 
xyzlist = np.dot(redxyz,C)

C[:,1] *= 2
C[:,2] *= 2

mol = Molecule(supercell=C, atomlist=atomlist0, xyzlist=xyzlist,
                ecutwfc=30, name='Si32', opt_n123=0)
# mol.ppfinfo=2
# mol.ncbands = 10
# mol.temperature = 15000
mol.funct = "HSE06"

options = Setksopt()
options.setup(maxscfiter=100, maxcgiter=30, maxphiiter=100)
options.setup(scftol=1e-7, cgtol=1e-8, phitol=1e-5)
options.setup(maxkeriter=0)
options.mixtype = 'broyden3'
#options.eigmethod='lobpcg'
options.eigmethod='davidson_qe'
options.david_ndim = 2
#options.force = 1

mol,H,X,info = scf(mol, options)


# import cProfile
# cProfile.run("mol,H,X,info = scf(mol, options)",filename="result.out")

kslog.end
