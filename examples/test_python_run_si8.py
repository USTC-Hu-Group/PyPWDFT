# -*- coding: utf-8 -*-
"""
Created on Tue Sep 19 15:16:34 2023

@author: Jun Gao
"""

#--------------------------------------------------------------------
'''
    直接使用 python 提交作业
'''
#--------------------------------------------------------------------

path = r"/your/pypwdft/path"
import sys
sys.path.append(path)
from pypwdft_startup import program_initialization
program_initialization(0, path)

from settings import kss
kss.setup(detail=2, scipy=1, fftw=0, cupy=0, numba=0, tqdm=0)
kss.setup(fft_ovr=1, dcopy=-1)
kss.setup(klft=2)

import numpy as np
from src.base.atom import Atom
from src.base.molecule import Molecule
from setksopt import Setksopt
from logger import kslog
from scf import scf

# kslog.start

a1 = Atom('si')

atomlist0 = [a1]*8

C = 10.2625 *np.eye(3)

redxyz = [
    [0.000000000,         0.000000000,         0.000000000,], 
    [0.000000000,         0.500000000,         0.500000000,],
    [0.500000000,         0.000000000,         0.500000000,],
    [0.500000000,         0.500000000,         0.000000000,],
    [0.750000000,         0.250000000,         0.750000000,],
    [0.250000000,         0.250000000,         0.250000000,],
    [0.250000000,         0.750000000,         0.750000000,],
    [0.750000000,         0.750000000,         0.250000000,],
]
redxyz = np.array(redxyz) 
xyzlist = np.dot(redxyz,C)


mol = Molecule(supercell=C, atomlist=atomlist0, xyzlist=xyzlist,
                ecutwfc=5, name='Si8')
# mol.ppfinfo=2
# mol.temperature = 15000
# mol.funct = "HSE06"

options = Setksopt()
options.setup(maxscfiter=100, maxcgiter=40, maxphiiter=10)
options.setup(scftol=1e-7, cgtol=1e-6, phitol=1e-8)
# options.mixtype = 'anderson'
# options.what2mix = 'rho'
# options.eigmethod='lobpcg'
# options.eigmethod='davidson_qe'
# options.eigmethod='chebyfilt'
# options.eigmethod='omm'

mol,H,X,info = scf(mol, options)

# import cProfile
# cProfile.run("mol,H,X,info = scf(mol, options)",filename="result.out")

# kslog.end

