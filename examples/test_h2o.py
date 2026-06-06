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
a2 = Atom('o')

atomlist0 = [a1]*2 + [a2]

C = 37.7945226784*np.eye(3)

redxyz = [
 [ 0.5282358057025338 , 0.4801592319760414 , 0.5107846186779458],
 [ 0.4548290315412772 , 0.5028936287096254 , 0.5125053619400113],
 [ 0.4827352107561874 , 0.4631071573143335 , 0.5117400263820392],

]
redxyz = np.array(redxyz) 
xyzlist = np.dot(redxyz,C.T)


mol = Molecule(supercell=C, atomlist=atomlist0, xyzlist=xyzlist,
                ecutwfc=15, name='SiH4', funct="PBE")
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
options.force = 1

mol,H,X,info = scf(mol, options)

# import cProfile
# cProfile.run("mol,H,X,info = scf(mol, options)",filename="result.out")

# kslog.end
