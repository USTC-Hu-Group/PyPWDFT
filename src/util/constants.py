# -*- coding: utf-8 -*-
"""
Created on Sun May 21 00:00:44 2023

@author: Jun Gao
"""

PYPWDFT_VERSION = "1.0"

# ---------------------------------------------------------------------------------
# Length
BOHR2ANG = 0.529177249
ANG2BOHR = 1 / 0.529177249

# Energy
HARTREE2EV = 27.21138602
EV2HARTREE = 1 / 27.21138602

K2HARTREE = 8.6173324e-5 * EV2HARTREE
HARTREE2K = 1 / K2HARTREE
K2RY = K2HARTREE * 2

# Time
FS2AU = 41.3413745758
AU2FS = 1/FS2AU

# Mass
AMU2AU = 1822.888486209

# ---------------------------------------------------------------------------------
def EPS():
    """
    eps = numpy.spacing(1)
    """

    return 2.220446049250313e-16


def meDef():
    """
    MEDEF  definition of the mass of an electron
    """

    c = 1  # 1 for hartree; 0.5 for Rydberg
    return c


def e2Def():
    """
    E2DEF  definition of the square of electron charge
    """

    c = 1  # 1 for hartree; 2 for Rydberg
    return c

# ---------------------------------------------------------------------------------

"""
A more appropriate FFT shape

-------------------
num     2  3  5  7
-------------------
1      [0, 0, 0, 0]
2      [1, 0, 0, 0]
3      [0, 1, 0, 0]
4      [2, 0, 0, 0]
5      [0, 0, 1, 0]
6      [1, 1, 0, 0]
7      [0, 0, 0, 1]
8      [3, 0, 0, 0]
9      [0, 2, 0, 0]
10     [1, 0, 1, 0]
12     [2, 1, 0, 0]
14     [1, 0, 0, 1]
15     [0, 1, 1, 0]
16     [4, 0, 0, 0]
18     [1, 2, 0, 0]
20     [2, 0, 1, 0]
21     [0, 1, 0, 1]
24     [3, 1, 0, 0]
25     [0, 0, 2, 0]
27     [0, 3, 0, 0]
28     [2, 0, 0, 1]
30     [1, 1, 1, 0]
32     [5, 0, 0, 0]
35     [0, 0, 1, 1]
36     [2, 2, 0, 0]
40     [3, 0, 1, 0]
42     [1, 1, 0, 1]
45     [0, 2, 1, 0]
48     [4, 1, 0, 0]
49     [0, 0, 0, 2]
50     [1, 0, 2, 0]
54     [1, 3, 0, 0]
56     [3, 0, 0, 1]
60     [2, 1, 1, 0]
63     [0, 2, 0, 1]
64     [6, 0, 0, 0]
70     [1, 0, 1, 1]
72     [3, 2, 0, 0]
75     [0, 1, 2, 0]
80     [4, 0, 1, 0]
81     [0, 4, 0, 0]
84     [2, 1, 0, 1]
90     [1, 2, 1, 0]
96     [5, 1, 0, 0]
98     [1, 0, 0, 2]
100    [2, 0, 2, 0]
105    [0, 1, 1, 1]
108    [2, 3, 0, 0]
112    [4, 0, 0, 1]
120    [3, 1, 1, 0]
125    [0, 0, 3, 0]
126    [1, 2, 0, 1]
128    [7, 0, 0, 0]
135    [0, 3, 1, 0]
140    [2, 0, 1, 1]
144    [4, 2, 0, 0]
147    [0, 1, 0, 2]
150    [1, 1, 2, 0]
160    [5, 0, 1, 0]
162    [1, 4, 0, 0]
168    [3, 1, 0, 1]
175    [0, 0, 2, 1]
180    [2, 2, 1, 0]
189    [0, 3, 0, 1]
192    [6, 1, 0, 0]
196    [2, 0, 0, 2]
200    [3, 0, 2, 0]
210    [1, 1, 1, 1]
216    [3, 3, 0, 0]
224    [5, 0, 0, 1]
225    [0, 2, 2, 0]
240    [4, 1, 1, 0]
243    [0, 5, 0, 0]
245    [0, 0, 1, 2]
250    [1, 0, 3, 0]
252    [2, 2, 0, 1]
256    [8, 0, 0, 0]
270    [1, 3, 1, 0]
280    [3, 0, 1, 1]
288    [5, 2, 0, 0]
294    [1, 1, 0, 2]
300    [2, 1, 2, 0]
315    [0, 2, 1, 1]
320    [6, 0, 1, 0]
324    [2, 4, 0, 0]
336    [4, 1, 0, 1]
343    [0, 0, 0, 3]
350    [1, 0, 2, 1]
360    [3, 2, 1, 0]
375    [0, 1, 3, 0]
378    [1, 3, 0, 1]
384    [7, 1, 0, 0]
392    [3, 0, 0, 2]
400    [4, 0, 2, 0]
405    [0, 4, 1, 0]
420    [2, 1, 1, 1]
432    [4, 3, 0, 0]
441    [0, 2, 0, 2]
448    [6, 0, 0, 1]
450    [1, 2, 2, 0]
480    [5, 1, 1, 0]
486    [1, 5, 0, 0]
490    [1, 0, 1, 2]
500    [2, 0, 3, 0]
504    [3, 2, 0, 1]
512    [9, 0, 0, 0]
525    [0, 1, 2, 1]
540    [2, 3, 1, 0]
560    [4, 0, 1, 1]
567    [0, 4, 0, 1]
576    [6, 2, 0, 0]
588    [2, 1, 0, 2]
600    [3, 1, 2, 0]
625    [0, 0, 4, 0]
630    [1, 2, 1, 1]
640    [7, 0, 1, 0]
648    [3, 4, 0, 0]
672    [5, 1, 0, 1]
675    [0, 3, 2, 0]
686    [1, 0, 0, 3]
700    [2, 0, 2, 1]
720    [4, 2, 1, 0]
729    [0, 6, 0, 0]
735    [0, 1, 1, 2]
750    [1, 1, 3, 0]
756    [2, 3, 0, 1]
768    [8, 1, 0, 0]
784    [4, 0, 0, 2]
800    [5, 0, 2, 0]
810    [1, 4, 1, 0]
840    [3, 1, 1, 1]
864    [5, 3, 0, 0]
875    [0, 0, 3, 1]
882    [1, 2, 0, 2]
896    [7, 0, 0, 1]
900    [2, 2, 2, 0]
945    [0, 3, 1, 1]
960    [6, 1, 1, 0]
972    [2, 5, 0, 0]
980    [2, 0, 1, 2]
1000   [3, 0, 3, 0]
"""

# ---------------------------------------------------------------------------------
"""
Periodic table. The table currently is of size 110 by 12. 
Each row is a atom with the corresponding atom number. 
And the columns represent anum, mass, venum, iloc, occs, occp, occd, iso, ic, 
isref, ipref, idref in the corresponding order. 
The explainations of these notations are given in the following tables.
"""
NaN = -1

PERIODIC_TABLE_DICT = {
    "brief": {
        "H"  : 1,
        "He" : 2,
        "Li" : 3,
        "Be" : 4,
        "B"  : 5,
        "C"  : 6,
        "N"  : 7,
        "O"  : 8,
        "F"  : 9,
        "Ne" : 10,
        "Na" : 11,
        "Mg" : 12,
        "Al" : 13,
        "Si" : 14,
        "P"  : 15,
        "S"  : 16,
        "Cl" : 17,
        "Ar" : 18,
        "K"  : 19,
        "Ca" : 20,
        "Sc" : 21,
        "Ti" : 22,
        "V"  : 23,
        "Cr" : 24,
        "Mn" : 25,
        "Fe" : 26,
        "Co" : 27,
        "Ni" : 28,
        "Cu" : 29,
        "Zn" : 30,
        "Ga" : 31,
        "Ge" : 32,
        "As" : 33,
        "Se" : 34,
        "Br" : 35,
        "Kr" : 36,
        "Rb" : 37,
        "Sr" : 38,
        "Y"  : 39,
        "Zr" : 40,
        "Nb" : 41,
        "Mo" : 42,
        "Tc" : 43,
        "Ru" : 44,
        "Rh" : 45,
        "Pd" : 46,
        "Ag" : 47,
        "Cd" : 48,
        "In" : 49,
        "Sn" : 50,
        "Sb" : 51,
        "Te" : 52,
        "I"  : 53,
        "Xe" : 54,
        "Cs" : 55,
        "Ba" : 56,
        "La" : 57,
        "Ce" : 58,
        "Pr" : 59,
        "Nd" : 60,
        "Pm" : 61,
        "Sm" : 62,
        "Eu" : 63,
        "Gd" : 64,
        "Tb" : 65,
        "Dy" : 66,
        "Ho" : 67,
        "Er" : 68,
        "Tm" : 69,
        "Yb" : 70,
        "Lu" : 71,
        "Hf" : 72,
        "Ta" : 73,
        "W"  : 74,
        "Rr" : 75,
        "Os" : 76,
        "Ir" : 77,
        "Pt" : 78,
        "Au" : 79,
        "Hg" : 80,
        "Tl" : 81,
        "Pb" : 82,
        "Bi" : 83,
        "Po" : 84,
        "At" : 85,
        "Rn" : 86,
        "Fr" : 87,
        "Ra" : 88,
        "Ac" : 89,
        "Th" : 90,
        "Pa" : 91,
        "U"  : 92,
        "Np" : 93,
        "Pu" : 94,
        "Am" : 95,
        "Cm" : 96,
        "Bk" : 97,
        "Cf" : 98,
        "Es" : 99,
        "Fm" : 100,
        "Md" : 101,
        "No" : 102,
        "Lr" : 103,
        "Rf" : 104,
        "Db" : 105,
        "Sg" : 106,
        "Bh" : 107,
        "Hs" : 108,
        "Mt" : 109,
        "Ds" : 110,
        "Rg" : 111,
        "Cn" : 112,
        "Uut": 113,
        "Fl" : 114,
        "Uup": 115,
        "Lv" : 116,
        "Uus": 117,
        "Uuo": 118
    },
    
    "details": [
        # venum referred to z_valence in Element_ONCV_PBE-1.3.upf
        #anum     amass   venum  iloc   occs occp occd iso  ic  isref ipref idref
        [1  ,    1.0079 ,   1,    1,    1,   0,   0,   0,   0,   1,   0,   1], 
        [2  ,    4.0026 ,   2,    1,    2,   0,   0,   0,   0,   1,   1,   1],
        [3  ,    6.9390 ,   3,    1,    1,   0,   0,   0,   0,   1,   1,   1],
        [4  ,    9.0122 ,   4,    1,    2,   0,   0,   0,   0,   1,   1,   1],
        [5  ,   10.811  ,   3,    1,    2,   1,   0,   0,   0,   1,   1,   1],
        [6  ,   12.0112 ,   4,    1,    2,   2,   0,   0,   0,   1,   1,   1],
        [7  ,   14.0067 ,   5,    1,    2,   3,   0,   0,   0,   1,   1,   1],
        [8  ,   15.9994 ,   6,    2,    2,   4,   0,   0,   0,   1,   1,   1],
        [9  ,   18.9984 ,   7,    1,    2,   5,   0,   0,   0,   0,   1,   1],
        [10 ,   20.183  ,   8,    1,    2,   6,   0,   0,   0,   1,   1,   1],
        [11 ,   22.9898 ,   9,    2,    1,   0,   0,   0,   0,   1,   1,   1],
        [12 ,   24.312  ,  10,    1,    2,   0,   0,   0,   0,   1,   1,   1],
        [13 ,   26.9815 ,   3,    1,    2,   1,   0,   0,   0,   1,   1,   1],
        [14 ,   28.086  ,   4,    1,    2,   2,   0,   0,   0,   1,   1,   1],
        [15 ,   30.9738 ,   5,    1,    2,   3,   0,   0,   0,   1,   1,   1],
        [16 ,   32.064  ,   6,    1,    2,   4,   0,   0,   0,   1,   1,   1],
        [17 ,   35.453  ,   7,    1,    2,   5,   0,   0,   0,   1,   1,   1],
        [18 ,   39.948  ,   8,    1,    2,   6,   0,   0,   0,   1,   1,   1],
        [19 ,   39.0983 ,   9,    1,    1,   0,   0,   0,   1,   1,   1,   1],
        [20 ,   40.08   ,  10,    1,    2,   0,   0,   0,   0,   1,   1,   1],
        [21 ,   44.956  ,  11,    1,    2,   0,   1,   1,   0,   1,   1,   1],
        [22 ,   47.90   ,  12,    1,    2,   0,   2,   1,   0,   1,   1,   1],
        [23 ,   50.9415 ,  13,    1,    2,   0,   3,   1,   0,   1,   1,   1],
        [24 ,   51.996  ,  14,    1,    1,   0,   5,   1,   0,   1,   1,   1],
        [25 ,   54.938  ,  15,    1,    2,   0,   5,   1,   0,   1,   1,   1],
        [26 ,   55.847  ,  16,    1,    2,   0,   6,   1,   0,   1,   1,   1],
        [27 ,   58.993  ,  17,    1,    2,   0,   7,   1,   0,   1,   1,   1],
        [28 ,   58.71   ,  18,    1,    2,   0,   8,   0,   0,   1,   1,   1],
        [29 ,   63.546  ,  19,    1,    1,   0,  10,   1,   0,   1,   1,   1],
        [30 ,   65.38   ,  20,    1,    2,   0,  10,   1,   0,   0,   1,   1],
        [31 ,   69.723  ,  13,    1,    2,   1,   0,   1,   1,   1,   1,   1],
        [32 ,   72.64   ,  14,    2,    2,   2,   0,   1,   1,   1,   1,   1],
        [33 ,   74.921  ,   5,    3,    2,   3,   0,   1,   1,   1,   1,   1],
        [34 ,   78.96   ,  16,    3,    2,   4,   0,   1,   0,   1,   1,   1],
        [35 ,   79.904  ,   7,    3,    2,   5,   0,   1,   0,   1,   1,   1],
        [36 ,   83.798  ,   8,    3,    2,   6,   0,   1,   0,   1,   1,   1],
        [37 ,   85.467  ,   9,  NaN,  NaN, NaN, NaN, NaN, NaN, NaN, NaN, NaN],
        [38 ,   87.62   ,  10,  NaN,  NaN, NaN, NaN, NaN, NaN, NaN, NaN, NaN],
        [39 ,   88.905  ,  11,  NaN,  NaN, NaN, NaN, NaN, NaN, NaN, NaN, NaN],
        [40 ,   91.224  ,  12,  NaN,  NaN, NaN, NaN, NaN, NaN, NaN, NaN, NaN],
        [41 ,   92.906  ,  13,  NaN,  NaN, NaN, NaN, NaN, NaN, NaN, NaN, NaN],
        [42 ,   95.96   ,  14,  NaN,  NaN, NaN, NaN, NaN, NaN, NaN, NaN, NaN],
        [43 ,   97.907  ,  15,  NaN,  NaN, NaN, NaN, NaN, NaN, NaN, NaN, NaN],
        [44 ,  101.07   ,  16,  NaN,  NaN, NaN, NaN, NaN, NaN, NaN, NaN, NaN],
        [45 ,  102.9    ,  17,  NaN,  NaN, NaN, NaN, NaN, NaN, NaN, NaN, NaN],
        [46 ,  106.42   ,  18,  NaN,  NaN, NaN, NaN, NaN, NaN, NaN, NaN, NaN],
        [47 ,  107.86   ,  19,  NaN,  NaN, NaN, NaN, NaN, NaN, NaN, NaN, NaN],
        [48 ,  112.41   ,  20,    1,    2,   0,  10,   1,   1,   1,   1,   1],
        [49 ,  114.81   ,  13,    1,    2,   1,   0,   1,   1,   1,   1,   1],
        [50 ,  118.71   ,  14,  NaN,  NaN, NaN, NaN, NaN, NaN, NaN, NaN, NaN],
        [51 ,  121.76   ,  15,  NaN,  NaN, NaN, NaN, NaN, NaN, NaN, NaN, NaN],
        [52 ,  127.6    ,  16,    1,    2,   4,   0,   1,   1,   1,   1,   1],
        [53 ,  126.9    ,   7,  NaN,  NaN, NaN, NaN, NaN, NaN, NaN, NaN, NaN],
        [54 ,  131.29   ,   8,  NaN,  NaN, NaN, NaN, NaN, NaN, NaN, NaN, NaN],
        [55 ,  132.90   ,   9,  NaN,  NaN, NaN, NaN, NaN, NaN, NaN, NaN, NaN],
        [56 ,  137.32   ,  10,  NaN,  NaN, NaN, NaN, NaN, NaN, NaN, NaN, NaN],
        [57 ,  138.905  ,  11,  NaN,  NaN, NaN, NaN, NaN, NaN, NaN, NaN, NaN],
        [58 ,  140.116  ,  10,    1,    2,   0,   1,   1,   1,   1,   1,   1],
        [59 ,   NaN     , NaN,  NaN,  NaN, NaN, NaN, NaN, NaN, NaN, NaN, NaN],
        [60 ,   NaN     , NaN,  NaN,  NaN, NaN, NaN, NaN, NaN, NaN, NaN, NaN],
        [61 ,   NaN     , NaN,  NaN,  NaN, NaN, NaN, NaN, NaN, NaN, NaN, NaN],
        [62 ,   NaN     , NaN,  NaN,  NaN, NaN, NaN, NaN, NaN, NaN, NaN, NaN],
        [63 ,   NaN     , NaN,  NaN,  NaN, NaN, NaN, NaN, NaN, NaN, NaN, NaN],
        [64 ,   NaN     , NaN,  NaN,  NaN, NaN, NaN, NaN, NaN, NaN, NaN, NaN],
        [65 ,   NaN     , NaN,  NaN,  NaN, NaN, NaN, NaN, NaN, NaN, NaN, NaN],
        [66 ,   NaN     , NaN,  NaN,  NaN, NaN, NaN, NaN, NaN, NaN, NaN, NaN],
        [67 ,   NaN     , NaN,  NaN,  NaN, NaN, NaN, NaN, NaN, NaN, NaN, NaN],
        [68 ,   NaN     , NaN,  NaN,  NaN, NaN, NaN, NaN, NaN, NaN, NaN, NaN],
        [69 ,   NaN     , NaN,  NaN,  NaN, NaN, NaN, NaN, NaN, NaN, NaN, NaN],
        [70 ,   NaN     , NaN,  NaN,  NaN, NaN, NaN, NaN, NaN, NaN, NaN, NaN],
        [71 ,  174.967  ,  25,  NaN,  NaN, NaN, NaN, NaN, NaN, NaN, NaN, NaN],
        [72 ,  178.49   ,  12,  NaN,  NaN, NaN, NaN, NaN, NaN, NaN, NaN, NaN],
        [73 ,  180.94   ,  13,  NaN,  NaN, NaN, NaN, NaN, NaN, NaN, NaN, NaN],
        [74 ,  183.84   ,  14,  NaN,  NaN, NaN, NaN, NaN, NaN, NaN, NaN, NaN],
        [75 ,  186.20   ,  15,  NaN,  NaN, NaN, NaN, NaN, NaN, NaN, NaN, NaN],
        [76 ,  190.23   ,  16,  NaN,  NaN, NaN, NaN, NaN, NaN, NaN, NaN, NaN],
        [77 ,  192.21   ,  17,  NaN,  NaN, NaN, NaN, NaN, NaN, NaN, NaN, NaN],
        [78 ,  195.078  ,  18,    1,    1,   0,   9,   1,   0,   1,   1,   1],
        [79 ,  196.96   ,  19,  NaN,  NaN, NaN, NaN, NaN, NaN, NaN, NaN, NaN],
        [80 ,  200.59   ,  20,  NaN,  NaN, NaN, NaN, NaN, NaN, NaN, NaN, NaN],
        [81 ,  204.38   ,  13,  NaN,  NaN, NaN, NaN, NaN, NaN, NaN, NaN, NaN],
        [82 ,  207.2    ,  14,  NaN,  NaN, NaN, NaN, NaN, NaN, NaN, NaN, NaN],
        [83 ,  208.98   ,  15,    2,    2,   3,   0,   1,   1,   1,   1,   1],
        [84 ,  208.98   ,  16,  NaN,  NaN, NaN, NaN, NaN, NaN, NaN, NaN, NaN],
        [85 ,  208.98   , NaN,  NaN,  NaN, NaN, NaN, NaN, NaN, NaN, NaN, NaN],
        [86 ,  222.01   ,  18,  NaN,  NaN, NaN, NaN, NaN, NaN, NaN, NaN, NaN],
        [87 ,   NaN     , NaN,  NaN,  NaN, NaN, NaN, NaN, NaN, NaN, NaN, NaN],
        [88 ,   NaN     , NaN,  NaN,  NaN, NaN, NaN, NaN, NaN, NaN, NaN, NaN],
        [89 ,   NaN     , NaN,  NaN,  NaN, NaN, NaN, NaN, NaN, NaN, NaN, NaN],
        [90 ,   NaN     , NaN,  NaN,  NaN, NaN, NaN, NaN, NaN, NaN, NaN, NaN],
        [91 ,   NaN     , NaN,  NaN,  NaN, NaN, NaN, NaN, NaN, NaN, NaN, NaN],
        [92 ,   NaN     , NaN,  NaN,  NaN, NaN, NaN, NaN, NaN, NaN, NaN, NaN],
        [93 ,   NaN     , NaN,  NaN,  NaN, NaN, NaN, NaN, NaN, NaN, NaN, NaN],
        [94 ,   NaN     , NaN,  NaN,  NaN, NaN, NaN, NaN, NaN, NaN, NaN, NaN],
        [95 ,   NaN     , NaN,  NaN,  NaN, NaN, NaN, NaN, NaN, NaN, NaN, NaN],
        [96 ,   NaN     , NaN,  NaN,  NaN, NaN, NaN, NaN, NaN, NaN, NaN, NaN],
        [97 ,   NaN     , NaN,  NaN,  NaN, NaN, NaN, NaN, NaN, NaN, NaN, NaN],
        [98 ,   NaN     , NaN,  NaN,  NaN, NaN, NaN, NaN, NaN, NaN, NaN, NaN],
        [99 ,   NaN     , NaN,  NaN,  NaN, NaN, NaN, NaN, NaN, NaN, NaN, NaN],
        [100,   NaN     , NaN,  NaN,  NaN, NaN, NaN, NaN, NaN, NaN, NaN, NaN],
        [101,   NaN     , NaN,  NaN,  NaN, NaN, NaN, NaN, NaN, NaN, NaN, NaN],
        [102,   NaN     , NaN,  NaN,  NaN, NaN, NaN, NaN, NaN, NaN, NaN, NaN],
        [103,   NaN     , NaN,  NaN,  NaN, NaN, NaN, NaN, NaN, NaN, NaN, NaN],
        [104,   NaN     , NaN,  NaN,  NaN, NaN, NaN, NaN, NaN, NaN, NaN, NaN],
        [105,   NaN     , NaN,  NaN,  NaN, NaN, NaN, NaN, NaN, NaN, NaN, NaN],
        [106,   NaN     , NaN,  NaN,  NaN, NaN, NaN, NaN, NaN, NaN, NaN, NaN],
        [107,   NaN     , NaN,  NaN,  NaN, NaN, NaN, NaN, NaN, NaN, NaN, NaN],
        [108,   NaN     , NaN,  NaN,  NaN, NaN, NaN, NaN, NaN, NaN, NaN, NaN],
        [109,   NaN     , NaN,  NaN,  NaN, NaN, NaN, NaN, NaN, NaN, NaN, NaN],
        [110,   NaN     , NaN,  NaN,  NaN, NaN, NaN, NaN, NaN, NaN, NaN, NaN],
        [111,   NaN     , NaN,  NaN,  NaN, NaN, NaN, NaN, NaN, NaN, NaN, NaN],
        [112,   NaN     , NaN,  NaN,  NaN, NaN, NaN, NaN, NaN, NaN, NaN, NaN],
        [113,   NaN     , NaN,  NaN,  NaN, NaN, NaN, NaN, NaN, NaN, NaN, NaN],
        [114,   NaN     , NaN,  NaN,  NaN, NaN, NaN, NaN, NaN, NaN, NaN, NaN],
        [115,   NaN     , NaN,  NaN,  NaN, NaN, NaN, NaN, NaN, NaN, NaN, NaN],
        [116,   NaN     , NaN,  NaN,  NaN, NaN, NaN, NaN, NaN, NaN, NaN, NaN],
        [117,   NaN     , NaN,  NaN,  NaN, NaN, NaN, NaN, NaN, NaN, NaN, NaN],
        [118,   NaN     , NaN,  NaN,  NaN, NaN, NaN, NaN, NaN, NaN, NaN, NaN],
    ],
}

# ---------------------------------------------------------------------------------