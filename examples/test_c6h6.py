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

# kslog.start

a1 = Atom('h')
a2 = Atom('c')

atomlist0 = [a1]*6 + [a2]*6

C = np.array([[22.44874 ,  0.      ,  0.      ],
              [ 0.      , 24.851043,  0.      ],
              [ 0.      ,  0.      , 30.23563 ]])

redxyz = [
  [0.2910908181578456,  0.5000000000000000,  0.5000000000000000,],
  [0.3955881854366911,  0.3366121256616058,  0.5000000000000000,],
  [0.6044118145633091,  0.3366121256616058,  0.5000000000000000,],
  [0.7089091818421543,  0.5000000000000000,  0.5000000000000000,],
  [0.6044118145633091,  0.6633878443383988,  0.5000000000000000,],
  [0.3955881854366911,  0.6633878443383988,  0.5000000000000000,],
  [0.3832040995127438,  0.5000000000000000,  0.5000000000000000,],
  [0.4416213252286966,  0.4087176468556744,  0.5000000000000000,],
  [0.5583786457713046,  0.4087176468556744,  0.5000000000000000,],
  [0.6167959004872562,  0.5000000000000000,  0.5000000000000000,],
  [0.5583786457713046,  0.5912823531443256,  0.5000000000000000,],
  [0.4416213252286966,  0.5912823531443256,  0.5000000000000000,],
]
redxyz = np.array(redxyz) 
xyzlist = np.dot(redxyz,C)


mol = Molecule(supercell=C, atomlist=atomlist0, xyzlist=xyzlist,
                ecutwfc=20, name='C6H6')
# mol.ppfinfo=1
# mol.temperature = 1500
# mol.funct = "HSE06"

options = Setksopt()
options.setup(maxscfiter=100, maxcgiter=40, maxphiiter=100)
options.setup(scftol=1e-7, cgtol=1e-6, phitol=1e-6)
# options.mixtype = 'anderson'
# options.what2mix = 'rho'
# options.eigmethod='lobpcg'
options.eigmethod='davidson_qe'
# options.eigmethod='chebyfilt'
# options.eigmethod='omm'

mol,H,X,info = scf(mol, options)

# import cProfile
# cProfile.run("mol,H,X,info = scf(mol, options)",filename="result.out")

# kslog.end
