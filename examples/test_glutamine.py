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

a1 = Atom('C')
a2 = Atom('H')
a3 = Atom('N')
a4 = Atom('O')

atomlist0 = [a1]*4+[a2]+[a3]+[a2]*2+[a1]+[a4]*2+[a2]*5+[a3]+[a2]*2+[a4]

C = np.eye(3)
C[0][0] = 20
C[1][1] = 17
C[2][2] = 23

xyzlist = [
 [-1.23973536,     0.28356377,     1.19837231,],
 [-2.02294832,    -0.05092617,    -0.05720877,],
 [-1.16425833,     0.11331783,    -1.30449280,],
 [-0.98613533,     1.59214578,    -1.68594879,],
 [-0.90978634,     2.20609276,    -0.75032580,],
 [-2.17109328,     2.08999376,    -2.42195075,],
 [-2.05935234,     3.06007974,    -2.62592882,],
 [-2.29374737,     1.58214382,    -3.27314382,],
 [ 0.30933064,     1.74807278,    -2.47708875,],
 [ 0.46060067,     1.82271377,    -3.68385774,],
 [ 1.43313271,     1.82435183,    -1.73186779,],
 [ 2.19459659,     1.92147581,    -2.29499584,],
 [-1.62354934,    -0.45353122,    -2.14053374,],
 [-0.17217135,    -0.35508116,    -1.14187479,],
 [-2.92050928,     0.59796779,    -0.12054282,],
 [-2.40883034,    -1.08879312,    -0.00201583,],
 [-0.37904635,    -0.70950719,     1.73604530,],
 [-0.69979234,    -1.64213117,     1.61126131,],
 [-0.04175234,    -0.53298124,     2.65596718,],
 [-1.24084032,     1.38053079,     1.73902721,],

]
xyzlist = np.array(xyzlist) * ANG2BOHR


mol = Molecule(supercell=C, atomlist=atomlist0, xyzlist=xyzlist,
                ecutwfc=5, name='Glutamine')
# mol.ppfinfo=2
# mol.temperature = 15000
# mol.funct = "HSE06"

options = Setksopt()
options.setup(maxscfiter=100, maxcgiter=40, maxphiiter=10)
options.setup(scftol=1e-7, cgtol=1e-6, phitol=1e-8)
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

