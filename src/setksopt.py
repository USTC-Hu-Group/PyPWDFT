# -*- coding: utf-8 -*-
"""
Created on Sun May 21 17:47:37 2023

@author: Jun Gao
"""

from src.util.tools import keys_check, value_check, property_print, Hprint


"""
补充说明：
    kss 和 Setksopt 都是 PyPWDFT 中进行参数设置管理的类或单例实例化对象
    
    kss 中的参数主要服务于版本选择、输出信息的详细程度等参数，几乎不影响最后的计算结果。
    Setksopt 中的参数主要服务于计算过程中具体的计算相关参数如各种最大的迭代次数、最低的收敛
             精度等，参数的设置与最后的计算结果息息相关
    
    kss 和 Setksopt 具体的调用方法都在 PyPWDFT 手册中有详细介绍
    简单概括，他们都能通过 object.setup(**kwargs) 形式赋值 或者 直接对具体变量进行赋值 
    ！！！推荐使用 setup 函数赋值，因为它能自动化的检查用户参数的赋值、参数名[别名] 是否存在问题
    
    后续在 kss 和 Setksopt 中添加新的参数，如果该参数是全局的且与具体计算结果弱相关
    建议放在 kss 中；如果该参数是局部的且与计算过程和结果强相关建议放在 Setksopt 中。
    并按相关规则补充 kss_dict / opt_dict 
    
"""

opt_dict = {
    "eigmethod": {
        "optional_parameters": [
            "lobpcg",
            "lobpcg1",
            "lobpcg2",
            "davidson_qe",
            "davidson",
            "davidson2",
            "davidson3",
            "omm",
            "chebyfilt",
        ],
    },
    "maxscfiter": {
        "optional_parameters": ["posint"],
    },
    "maxcgiter": {
        "optional_parameters": ["posint"],
    },
    "maxphiiter": {
        "optional_parameters": ["posint"],
    },
    "scftol": {
        "optional_parameters": ["posfloat"],
    },
    "cgtol": {
        "optional_parameters": ["posfloat"],
    },
    "cgtol_dynamic": {
        "optional_parameters": [0, 1],
    },
    "phitol": {
        "optional_parameters": ["posfloat"],
    },
    "what2mix": {
        "optional_parameters": ["pot", "rho"],
    },
    "mixtype": {
        "optional_parameters": [
            "anderson",
            "pulay",
            "broyden1",
            "broyden2",
            "broyden3",
            "johnson",
            "kerker",
            "pulay+kerker",
            "simple",
            "off",
        ],
    },
    "mixdim": {
        "optional_parameters": ["posint"],
    },
    "betamix": {
        "optional_parameters": ["posfloat"],
    },
    "brank": {
        "optional_parameters": ["posint"],
    },
    "degree": {
        "optional_parameters": ["posint"],
    },
    "force": {
        "optional_parameters": [0, 1],
    },
    "laninter": {
        "optional_parameters": ["posint"],
    },
    "davsteps": {
        "optional_parameters": ["posint"],
    },
    "david_ndim": {
        "optional_parameters": ["posint"],
    },
    "ppcg_block_size": {
        "optional_parameters": ["posint"],
    },
    "ppcg_init_steps": {
        "optional_parameters": ["non-nega-int"],
    },
    "maxkeriter": {
        "optional_parameters": ["non-nega-int"],
    },
    "maxkertol": {
        "optional_parameters": ["posfloat"],
    },
    "exxmethod": {
        "optional_parameters": [
            "normal",
            "ace",
            "ace_isdf",
        ],
    },
    "x_gamma_extrapolation": {
        "optional_parameters": [0, 1],
    },
    "isdf_get_ips": {
        "optional_parameters": ["kmeans", "qrcp"],
    },
    "isdf_rank": {
        "optional_parameters": ["posint"],
    },
    "isdf_weight": {
        "optional_parameters": ["sm", "pm"],
    },
    "isdf_power": {
        "optional_parameters": ["posint"],
    },
    "isdf_seed": {
        "optional_parameters": ["non-nega-int"],
    },
    "isdf_fix_ips": {
        "optional_parameters": [0, 1],
    },
    "output_den_wfn": {
        "optional_parameters": [0, 1],
    },
    "restart_den_wfn": {
        "optional_parameters": [0, 1],
    },
    "save_formot": {
        "optional_parameters": ["save", "savez", "savez_c"],
    },
    # BOMD
    "maxioniter": {
        "optional_parameters": ["non-nega-int"],
    },
    "ion_temperature": {
        "optional_parameters": ["non-nega-float"],
    },
    "restart_md": {
        "optional_parameters": [0, 1],
    },
    "output_velocity": {
        "optional_parameters": [0, 1],
    },
    "output_position": {
        "optional_parameters": [0, 1],
    },
    "ion_move": {
        "optional_parameters": ["vv"],
    },
    "ion_thermostat": {
        "optional_parameters": ["none", "nh", "nhc", "lan"],
    },
    "nhc_nchain": {
        "optional_parameters": ["posint"],
    },
    "md_time_step": {
        "optional_parameters": ["posfloat"],
    },
    "md_relax_time": {
        "optional_parameters": ["posfloat"],
    },
    "md_extrapolation_obj": {
        "optional_parameters": ["rho", "wfn"],
    },
    "md_extrapolation_type": {
        "optional_parameters": ["linear", "aspc2", "aspc3"],
    },
}


class Setksopt:
    """
      Setksopt creates a PyPWDFT option class options in which the named
      parameters have the specified values.
      Any unspecified parameters are set to defaults values.

      Usage:
          from setksopt import Setksopt
          options = Setksopt()
          options.setup(**kwargs)

          eg:
             options.setup(eigmethod="davidson", force=1)

      The list of options and allowed values are:
                option name     allowed values         purpose
                -----------     --------------         -------

                 eigmethod      'lobpcg'(default)    Method for computing the
                                'lobpcg2'            the invariant subspace associated
                                'davidson'           with the lowest (occupied) states
                                'davidson2'          of a fixed KS Hamiltonian
                                'ppcg'
                                'sd'
                                'lobpcg_sd'
                                'omm'
                                'chebyfilt'

               maxscfiter       positive integer     maximum inner SCF iterations allowed

                maxcgiter       positive integer     maximum eigmethod iterations allowed

               maxphiiter       positive integer     maximum outer SCF iterations allowed

                   scftol       positive float       convergence tolerance for inner SCF

                    cgtol       positive float       convergence tolerance for eigmethod

                   phitol       positive float       convergence tolerance for outer SCF

                 what2mix       'rho' (default)      The object to be mixed during
                                'pot'                the SCF iteration

                  mixtype       'anderson'(default)  charge or potential mixing types
                                'broyden1'
                                'broyden2'
                                'broyden3'
                                'johnson'
                                'pulay'
                                'kerker'
                                'simple'
                                'off'

                   mixdim       positive integer     maximum number of previous potentials
                                                     to be mixed

                  betamix       positive float       The damping parameter used in
                                                     Anderson and Broyden mixing

                    brank       positive integer     The rank of the Broyden update

                   degree       positive integer     The degree of the Chebyshev polynomial
                                                     used in chebyscf

                    force       bool                 Whether calculate force

                 davsteps       positive integer     number of Davidson steps before restart.

               david_ndim       positive integer     dimension of workspace for Davidson, at least 2 needed

               maxkeriter       non-negative integer maximum steps for Kerker mixing for pretreatment

                maxkertol       positive float       maximum precision for Kerker mixing for pretreatment

                exxmethod       'ace'(default)       Method to calculate hybrid functional
                                'normal'
                                'ace_isdf'

                isdf_rank       positive integer     number of categories in K-means

             isdf_get_ips       'kmeans'             Different methods for determining IPs for ISDF
                                'qrcp'

                                                     weight type used in kmeans
              isdf_weight       'sm'(default)        sum of the modulus     isdf_power = 1,2,3,4,... -> SM, SSM, SCM, SQM, ...
                                'pm'                 product of the modulus isdf_power = 1,2,3,4,... -> PM, PSM, PCM, PQM, ...
                                                     SSM/PM are recommended.

               isdf_power       positive integer     The power of the modulus of the wave functions

                isdf_init       'random'             initialization method in kmeans

                isdf_seed       non-negative integer random seed controls random number generator (will be deprecated)

             isdf_fix_ips       bool                 Whether to fix IPs after a certain node

              isdf_ind_mu       array_like           Indices of selected interpolation points in previous ISDF process

           output_den_wfn       bool                 Output physical quantities such as rho and wavefunctions to binary files.

          restart_den_wfn       bool                 Read the binary file as the initial condition.

                                'save'(default)      np/cp.save()
              save_formot       'savez'              np/cp.savez()
                                'savez_c'            np/cp.savez_compressed()

               maxioniter       non-negative integer maximum BOMD iterations allowed

               restart_md       bool                 Read the position or velocity file to restart BOMD

          output_velocity       bool                 Output the velocity of each ion step

          output_position       bool                 Output the position of each ion step

                 ion_move       'vv'                 velocity-verlet integrator

           ion_thermostat       'none'               No temperature control
                                'nh'                 Nose-hoover
                                'nhc'                Nose-hoover chain
                                'lan'                Langevin

             md_time_step        positive float      time step

            md_relax_time        positive float      relaxation time for Langevin

                                                     For Nosehoover, it is the timescale of the dominant modes
                                                     Q = g * (kb * T) * t^2 / 2 * pi^2
                                                     usually 1-10 fs for lighter atoms, 10-100 fs for larger atoms

     md_extrapolation_obj        'rho'               MD extrapolation object
                                 'wfn'

    md_extrapolation_type        'linear'            MD extrapolation type
                                 'aspc2'
                                 'aspc3'

          ion_temperature        300                 Starting temperature (K) in BOMD
                                                     or target temperature for most thermostats

    """

    def __init__(self):
        self.label = "Setksopt"
        """
        Custom Parameters
        """
        # --------------------------------------------------------------------
        # SCF
        self.eigmethod = "davidson"
        self.__maxscfiter = 30
        self.maxcgiter = 30
        self.maxphiiter = 30
        self.scftol = 1e-8
        self.cgtol = 1e-9
        self.phitol = 1e-8
        self.cgtol_dynamic = 1
        self.what2mix = "rho"
        self.mixtype = "broyden3"
        self.__mixdim = self.__maxscfiter - 1
        self.betamix = 0.7
        self.brank = 8
        self.davsteps = 5
        self.david_ndim = 2
        self.degree = 10
        self.force = False
        self.laninter = 1
        self.ppcg_block_size = 2
        self.ppcg_init_steps = 3
        self.maxkeriter = 3
        self.maxkertol = 1e-4
        self.isdf_get_ips = "kmeans"
        self.isdf_rank = None
        self.isdf_weight = "sm"
        self.isdf_power = 2
        self.isdf_init = "random"
        self.isdf_seed = 0
        self.isdf_fix_ips = True
        self.exxmethod = "ace"
        self.x_gamma_extrapolation = False
        self.output_den_wfn = False
        self.restart_den_wfn = False
        self.save_formot = "save"
        # --------------------------------------------------------------------
        # BOMD
        self.maxioniter = 0
        self.ion_temperature = 300
        self.restart_md = False
        self.output_velocity = False
        self.output_position = False
        self.ion_move = "vv"
        self.ion_thermostat = "none"
        self.nhc_nchain = 4
        self.md_time_step = 1  # fs
        self.md_relax_time = 50  # fs
        self.md_extrapolation_obj = "rho"
        self.md_extrapolation_type = "aspc3"
        # --------------------------------------------------------------------

        """
        Non-custom Parameter
        """
        # --------------------------------------------------------------------
        self.X0 = None
        self.rho0 = None
        self.Vexx = None
        self.ishybrid = False
        self.exxgkk = None
        self.isdf_ind_mu = None
        self.banner = 1
        self.hybrid_pbe_first = 1
        # --------------------------------------------------------------------

    # ------------------------------------------------------------------------
    @property
    def mixdim(self):
        return self.__mixdim

    @mixdim.setter
    def mixdim(self, num):
        self.__mixdim = num

    # ------------------------------------------------------------------------
    @property
    def maxscfiter(self):
        return self.__maxscfiter

    @maxscfiter.setter
    def maxscfiter(self, num):
        self.__maxscfiter = num
        self.__mixdim = num - 1
        if self.__mixdim == 0:
            self.__mixdim = 1

    # ------------------------------------------------------------------------

    @property
    def info_print(self):
        Hprint("print the Setksopt information ...")
        property_print(self, list(opt_dict.keys()))

    def setup(self, **kwargs):
        keys = kwargs.keys()

        keys_index_list, target_keys_offcial, _ = keys_check(keys, opt_dict)

        for i, key in enumerate(keys):
            offcail = target_keys_offcial[keys_index_list[i]]
            value_check(
                key, kwargs[key], opt_dict[offcail]["optional_parameters"]
            )
            setattr(self, offcail, kwargs[key])
