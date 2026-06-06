#------------------------------
# POSCAR 2 PyPWDFT
# Header: SiH4
#------------------------------

# path = r"/your/pypwdft/path"
# import sys
# sys.path.append(path)
# from pypwdft_startup import program_initialization
# program_initialization(0, path)

from settings import kss
kss.setup(detail=2, scipy=1, fftw=0, cupy=0, numba=0, tqdm=0)
kss.setup(fft_ovr=1, dcopy=-1)
kss.setup(klft=2)
kss.setup(cpfree=1, fft3=1)

import numpy as np
from atom import Atom
from molecule import Molecule
from setksopt import Setksopt
from logger import kslog
from scf import scf

# kslog.start

a1 = Atom("Si")
a2 = Atom("H")

atomlist0 = [a1]*1 + [a2]*4

C = [
 [ 10.00000000,  0.00000000,  0.00000000 ,],
 [  0.00000000, 10.00000000,  0.00000000 ,],
 [  0.00000000,  0.00000000, 10.00000000 ,],
]; C = np.array(C)

redxyz = [
 [  0.00000000,  0.00000000,  0.00000000 ,],
 [  0.16100000,  0.16100000,  0.16100000 ,],
 [ -0.16100000, -0.16100000,  0.16100000 ,],
 [  0.16100000, -0.16100000, -0.16100000 ,],
 [ -0.16100000,  0.16100000, -0.16100000 ,],
]; redxyz = np.array(redxyz) 

xyzlist = np.dot(redxyz,C)

mol = Molecule(supercell=C, atomlist=atomlist0, xyzlist=xyzlist,
                ecutwfc=10, name='SiH4', funct='PBE')

options = Setksopt()
options.setup(maxscfiter=100, maxcgiter=30, maxphiiter=10)
options.setup(scftol=1e-7, cgtol=1e-7, phitol=1e-5)
options.setup(maxkeriter=3, maxkertol=1e-4)
options.mixtype = 'broyden3'
options.what2mix = 'rho'
options.eigmethod='davidson_qe'

mol,H,X,info = scf(mol, options)

# import cProfile
# cProfile.run('mol,H,X,info = scf(mol, options)', filename='result.out')

# kslog.end
