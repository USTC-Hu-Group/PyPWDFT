# -*- coding: utf-8 -*-
"""
Created on Sat May 20 20:47:43 2023

@author: Jun Gao
"""

#--------------------------------------------------------------------
'''
    请先运行主目录下的 pypwdft_startup.py 文件进行程序初始化
'''
#--------------------------------------------------------------------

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
from constants import ANG2BOHR

# kslog.start

a1 = Atom('cu')
a2 = Atom('te')

atomlist0 = [a1]*2 + [a2]*2

C = np.array([[3.2388858795 ,  0.         ,  0.          ],
              [ 0.          , 3.9969213009,  0.          ],
              [ 0.          ,  0.         , 7.3130278587 ]])

C *= ANG2BOHR

redxyz = [
[0.000000000,         0.500000000,         0.464585602,],
[0.500000000,         0.000000000,         0.535414398,],
[0.000000000,         0.000000000,         0.238230675,],
[0.500000000,         0.500000000,         0.761769295,],
]
redxyz = np.array(redxyz) 
xyzlist = np.dot(redxyz,C)


mol = Molecule(supercell=C, atomlist=atomlist0, xyzlist=xyzlist,
                ecutwfc=10, name='Cu2Te2', funct="PBE")
# mol.ppfinfo=1
# mol.temperature = 1500
# mol.funct = "HSE06"

options = Setksopt()
options.setup(maxscfiter=100, maxcgiter=40, maxphiiter=10)
options.setup(scftol=1e-7, cgtol=1e-7, phitol=1e-5)
options.setup(maxkeriter=3, maxkertol=1e-4)
# options.mixtype = 'anderson'
# options.mixtype = 'kerker'
# options.mixdim = 7
options.mixtype = 'broyden3'
# options.mixtype = 'broyden1'
# options.brank = 3
options.what2mix = 'rho'
options.eigmethod='davidson_qe'
# options.davsteps = 1
# options.eigmethod='lobpcg+sd'
# options.eigmethod='ppcg'
# options.eigmethod='chebyfilt'
# options.eigmethod='omm'
# options.exxmethod='normal'
# options.exxmethod='ace_isdf'

mol,H,X,info = scf(mol, options)

# import cProfile
# cProfile.run("mol,H,X,info = scf(mol, options)",filename="result.out")

# kslog.end
