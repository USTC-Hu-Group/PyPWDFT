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
kss.setup(fft_ovr=0, dcopy=-1)
kss.setup(klft=2)
kss.setup(cpfree=0, fft3=1)

import numpy as np
from src.base.atom import Atom
from src.base.molecule import Molecule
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


mol = Molecule(supercell=C, atomlist=atomlist0, xyzlist=xyzlist,
                ecutwfc=5, name='SiH4', funct="PBE", opt_n123=1)
# mol.ppfinfo=2
# mol.nbnd = 10
# mol.temperature = 1500
# mol.funct = "HSE06"

options = Setksopt()
options.setup(maxscfiter=100, maxcgiter=30, maxphiiter=20)
options.setup(scftol=1e-10, cgtol=1e-10, phitol=1e-7)
options.setup(maxkeriter=0, maxkertol=1e-4)
options.mixtype = 'broyden3'
# options.what2mix = 'pot'
options.eigmethod='davidson_qe'
options.david_ndim = 2
# options.eigmethod='lobpcg'
options.exxmethod='ace_isdf'
# options.isdf_rank=4*16
# options.isdf_weight='sm'
# options.force = 1
# options.output_den_wfn = 1
# options.restart_den_wfn = 1

mol,H,X,info = scf(mol, options)

# import cProfile
# cProfile.run("mol,H,X,info = scf(mol, options)",filename="result.out")

# kslog.end
