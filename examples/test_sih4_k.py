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
kss.setup(detail=2, scipy=1, fftw=0, cupy=0, numba=1, tqdm=0)
kss.setup(fft_ovr=1, dcopy=-1)
kss.setup(klft=2)

import numpy as np
from src.base.atom import Atom
from src.base.crystal import Crystal
from setksopt import Setksopt
from logger import kslog
from scf import scf

# kslog.start

a1 = Atom('si')
a2 = Atom('h')

atomlist0 = [a1] + [a2]*4

C = 10*np.eye(3)

redxyz = [
 [ 0.0,     0.0,      0.0,  ],
 [ 0.161,   0.161,    0.161,],
 [-0.161,  -0.161,    0.161,],
 [ 0.161,  -0.161,   -0.161,],
 [-0.161,   0.161,   -0.161,]
]
redxyz = np.array(redxyz) 
xyzlist = np.dot(redxyz,C)


cry = Crystal(supercell=C, atomlist=atomlist0, xyzlist=xyzlist,
                ecutwfc=5, name='SiH4', funct="PBE", autokpts=[2,1,1,0,0,0])
# cry.ppfinfo=2
# cry.temperature = 15000
# cry.funct = "HSE06"

options = Setksopt()
options.setup(maxscfiter=100, maxcgiter=10, maxphiiter=10)
options.setup(scftol=1e-8, cgtol=1e-9, phitol=1e-8)
# options.mixtype = 'anderson'
# options.what2mix = 'rho'
# options.eigmethod='lobpcg'
# options.eigmethod='davidson_qe'
# options.eigmethod='chebyfilt'
# options.eigmethod='omm'

cry,H,X,info = scf(cry, options)

# import cProfile
# cProfile.run("cry,H,X,info = scf(cry, options)",filename="result.out")

# kslog.end

