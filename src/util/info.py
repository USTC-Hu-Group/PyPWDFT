# -*- coding: utf-8 -*-
"""
Created on Sun Jun 25 22:29:58 2023

@author: Jun Gao
"""


class Info:
    """
    Info is a class that stores some information about
    the results of each iteration of SCF
    """

    def __init__(self):
        self.label = "Info"
        self.scf_inner_converge = False
        self.scf_outer_converge = False
        self.Force = None
        self.Eigvals = None
        self.Etotvec = None
        self.SCFerrvec = None
        self.Etot = None
        self.Entropy = None
        self.Efree = None
        self.Eoneelectron = None
        self.Ehart = None
        self.Exc = None
        self.Eewald = None
        self.Efermi = None
        self.Efock = None
        self.Pos = None
        self.Vel = None
        self.Wfn = None
        self.Rho = None
