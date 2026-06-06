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

# kslog.start

a1 = Atom('au')

atomlist0 = [a1]*10

C = 34.015070243092424 *np.eye(3)

redxyz = [
 [ 0.5000000028011300, 0.5858714706717407, 0.4047247058124341 ],
 [ 0.4255411678170091, 0.4568854690472861, 0.4047774307290410 ],
 [ 0.4220154430727590, 0.4550974867626607, 0.5570765728623357 ],
 [ 0.5000000027976697, 0.5899560580011993, 0.5570218237481370 ],
 [ 0.3153794818726610, 0.3936291462771422, 0.4795233124582410 ],
 [ 0.5000000028735698, 0.7130858753264420, 0.4795046860610057 ],
 [ 0.5779845621227722, 0.4550974864626838, 0.5570765711139103 ],
 [ 0.5744588379731397, 0.4568854699179283, 0.4047774322538586 ],
 [ 0.5000000034183927, 0.4998623910105735, 0.6759940069927737 ],
 [ 0.6846205252508923, 0.3936291455223326, 0.4795233109682400 ],

];
redxyz = np.array(redxyz) 
xyzlist = np.dot(redxyz,C)

mol = Crystal(supercell=C, atomlist=atomlist0, xyzlist=xyzlist,
                ecutwfc=9.1875, name='Au10_k', autokpts=[2,1,1,0,0,0])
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
