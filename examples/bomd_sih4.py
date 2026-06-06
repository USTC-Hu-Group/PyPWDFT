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
kss.setup(cpfree=0, fft3=1)

import numpy as np
from src.base.atom import Atom
from src.base.molecule import Molecule
from setksopt import Setksopt
from logger import kslog
from bomd import BOMD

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
# mol.temperature = 1500
# mol.funct = "HSE06"

options = Setksopt()
options.setup(maxscfiter=100, maxcgiter=30, maxphiiter=10)
options.setup(scftol=1e-6, cgtol=1e-10, phitol=1e-5)
options.setup(maxkeriter=0, maxkertol=1e-4)
options.mixtype = 'broyden3'
options.what2mix = 'rho'
# options.what2mix = 'pot'
options.eigmethod='davidson_qe'
options.david_ndim = 2
# options.eigmethod='lobpcg'
# options.output_den_wfn = 1
# options.restart_den_wfn = 1

options.ion_move = "vv"
options.ion_thermostat = "nh"
options.maxioniter = 50
options.md_extrapolation_obj="rho"
options.md_extrapolation_type="aspc3"
# options.md_extrapolation_type="linear"
# options.restart_md = 1
# options.output_position=1
# options.output_velocity=1
options.md_time_step = 0.5
options.md_relax_time = 15
options.save_formot = "savez"

md = BOMD(mol=mol, opt=options)

# import cProfile
# cProfile.run("mol,H,X,info = scf(mol, options)",filename="result.out")

# kslog.end

if 0:
    import matplotlib.pyplot as plt
    
    x = np.arange(len(md.Edrift_list))
    
    y = np.array(md.Edrift_list)
    
    plt.plot(x, y)

    plt.title('MD_Edrift')
    plt.xlabel('step')
    plt.ylabel('drift')
