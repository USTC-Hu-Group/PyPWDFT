# -*- coding: utf-8 -*-
"""
Created on Mon Nov 13 17:11:18 2023

@author: Jun Gao
"""

#--------------------------------------------------------------------
'''
    请先运行主目录下的 pypwdft_startup.py 文件进行程序初始化
'''
#--------------------------------------------------------------------

from settings import kss
kss.setup(detail=2, scipy=1, fftw=0, cupy=0, numba=1, tqdm=0)
kss.setup(fft_ovr=1, dcopy=-1)
kss.setup(klft=3)
kss.setup(klf="namd_test.txt")


import numpy as np
from src.base.atom import Atom
from src.base.molecule import Molecule
from setksopt import Setksopt
from logger import kslog
from src.base.crystal import Crystal
from namd import NAMDDriver

# kslog.start

a1 = Atom('si')
a2 = Atom('h')

atomlist0 = [a1, a2 ,a2 ,a2 ,a2 ]

C = 10*np.eye(3)

redxyz = [
 [ 0.0,     0.0,      0.0,  ],
 [ 0.171,   0.171,    0.171,],
 [-0.161,  -0.161,    0.161,],
 [ 0.161,  -0.161,   -0.161,],
 [-0.161,   0.161,   -0.161,]
]
redxyz = np.array(redxyz) 
xyzlist = np.dot(redxyz,C)


mol = Molecule(supercell=C, atomlist=atomlist0, xyzlist=xyzlist,
                ecutwfc=5, name='SiH4' )

# mol = Crystal(supercell=C, atomlist=atomlist0, xyzlist=xyzlist,
#                 ecutwfc=5, name='SiH4',funct="PBE",autokpts=[2,2,1,0,0,0])

# mol.ppfinfo=2
# mol.temperature = 15000
# mol.funct = "HSE06"

options = Setksopt()
options.setup(maxscfiter=100, maxcgiter=10, maxphiiter=10)
options.setup(scftol=1e-8, cgtol=1e-9, phitol=1e-8)
# options.mixtype = 'anderson'
# options.what2mix = 'rho'
# options.eigmethod='lobpcg'
# options.eigmethod='davidson_qe'
# options.eigmethod='chebyfilt'
# options.eigmethod='omm'

result = NAMDDriver(mol=mol,opt=options,iftext=1,prec='s',nband_min=1,nband_max=4)

# kslog.end

