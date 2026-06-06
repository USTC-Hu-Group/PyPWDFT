# -*- coding: utf-8 -*-
"""
Created on Fri Jun 28 14:28:15 2024

@author: Jun Gao
"""

#--------------------------------------------------------------------
'''
    请先运行主目录下的 pypwdft_startup.py 文件进行程序初始化
'''
#--------------------------------------------------------------------

from settings import kss
kss.setup(detail=2, scipy=1, fftw=0, cupy=1, numba=0, tqdm=0)
kss.setup(fft_ovr=1, dcopy=-1)
kss.setup(klft=2)

import numpy as np
from src.base.atom import Atom
from src.base.crystal import Crystal
from setksopt import Setksopt
from logger import kslog
from scf import scf
from constants import ANG2BOHR

# kslog.start

a1 = Atom('au')

atomlist0 = [a1]*4

C = 4.1712884903 * ANG2BOHR * np.eye(3)

redxyz = [
 [ 0.000000000, 0.000000000, 0.000000000 ],
 [ 0.000000000, 0.500000000, 0.500000000 ],
 [ 0.500000000, 0.000000000, 0.500000000 ],
 [ 0.500000000, 0.500000000, 0.000000000 ],
];
redxyz = np.array(redxyz) 
xyzlist = np.dot(redxyz,C)

mol = Crystal(supercell=C, atomlist=atomlist0, xyzlist=xyzlist,
                ecutwfc=9.1875, name='Au4_k', autokpts=[2,1,1,0,0,0])
# mol.ppfinfo=2
# mol.temperature = 15000
# mol.funct = "HSE06"

options = Setksopt()
options.setup(maxscfiter=100, maxcgiter=40, maxphiiter=10)
options.setup(scftol=1e-7, cgtol=1e-6, phitol=1e-5)
options.setup(maxkeriter=3)
options.mixtype = 'broyden3'
# options.what2mix = 'rho'
#options.eigmethod='lobpcg_sd'
options.eigmethod='davidson_qe'
# options.eigmethod='chebyfilt'
# options.eigmethod='omm'

mol,H,X,info = scf(mol, options)

# import cProfile
# cProfile.run("mol,H,X,info = scf(mol, options)",filename="result_au10_cupy.out")

# kslog.end
