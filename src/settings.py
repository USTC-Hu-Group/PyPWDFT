# -*- coding: utf-8 -*-
"""
Created on Sat May 20 20:17:29 2023

@author: Jun Gao
"""

from src.util.tools import (
    Hprint,
    Singleton,
    keys_check,
    value_check,
    property_print,
)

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


kss_dict = {
    "DETAIL_LEVEL": {
        "alias": "detail",
        "optional_parameters": [1, 2, 3, 4],
    },
    "ISSCIPY": {
        "alias": "scipy",
        "optional_parameters": [0, 1],
    },
    "ISPYFFTW": {
        "alias": "fftw",
        "optional_parameters": [0, 1],
    },
    "ISCUPY": {
        "alias": "cupy",
        "optional_parameters": [0, 1],
    },
    "ISNUMBA": {
        "alias": "numba",
        "optional_parameters": [0, 1],
    },
    "NUMBA_SET": {
        "alias": "numba_set",
        "optional_parameters": "dict",
    },
    "FFT_OVERWRITE": {
        "alias": "fft_ovr",
        "optional_parameters": [0, 1],
    },
    "ISDEEPCOPY": {
        "alias": "dcopy",
        "optional_parameters": [-1, 0, 1, 2],
    },
    "KSLOG_FILENAME": {
        "alias": "klf",
        "optional_parameters": ["str"],
    },
    "KSLOG_FILENAME_TYPE": {
        "alias": "klft",
        "optional_parameters": [1, 2, 3],
    },
    "KSLOG_WRITE_TYPE": {
        "alias": "klwt",
        "optional_parameters": ["w", "a"],
    },
    "KSLOG_PATH": {
        "alias": "klp",
        "optional_parameters": [1, 2, "str"],
    },
    "ISTQDM": {
        "alias": "tqdm",
        "optional_parameters": [0, 1],
    },
    "KSROOTPATH": {
        "alias": "krp",
        "optional_parameters": ["str"],
    },
    "MANUAL_CUPY_FREE": {
        "alias": "cpfree",
        "optional_parameters": [0, 1],
    },
    "UNIFY_FFT_3D": {
        "alias": "fft3",
        "optional_parameters": [0, 1],
    },
}


@Singleton
class Settings:
    """
    kss creates a PyPWDFT Singleton pattern option class options in which
    the named parameters have the specified values.
    Any unspecified parameters are set to defaults values.

    Usage:
        from settings import kss
        kss.setup(**kwargs)

        eg:
            kss.setup(DETAIL_LEVEL=1,KSLOG_FILENAME_TYPE=2);

            kss.setup(detail=1,klft=2)

        kss.resprint --> Prints the values for each property

    The list of options and allowed values are:
      option name             allowed values     default          purpose
    ---------------           --------------     -------          -------

    DETAIL_LEVEL[detail]      1,2,3,4               2             Control the detail level of information output

    ISSCIPY[scipy]            1,0;                  1             1-> scipy ; 0-> numpy;

    ISPYFFTW[fftw]            1,0;                  0             1-> pyfftw ; 0-> numpy or scipy;

    ISCUPY[cupy]              1,0;                  0             1-> cupy ; 0-> numpy or scipy or pyfftw;

    ISNUMBA[numba]            1,0;                  0             1-> numba ; 0-> not numba;

                                                {
                                                "parallel": 1,    1-> enables automatic parallelization
    NUMBA_SET[numba_set]      dict              "cache": 0,       1-> write the result of compilation into a file-based cache
                                                "nogil": 1        1-> release the GIL
                                                }

    FFT_OVERWRITE[fft_ovr]    1,0;                  0             1-> memory overwrite for scipy/pyfftw/cupy
                                                                  It may cause memory fragmentation when using the GPU.

    ISDEEPCOPY[dcopy]       -1,0,1,2               -1             2-> deepcopy; 1-> array.copy for psi/idxnz; 0-> array.copy for idxnz

    KSLOG_FILENAME[klf]       str                 None            User-defined log name

    KSLOG_FILENAME_TYPE[klft] 1,2,3                 1             1 -> PyPWDFT.txt; 2 -> timestamp
                                                                  3 -> KSLOG_FILENAME(User-defined log name)

    KSLOG_WRITE_TYPE[klwt]    "w","a"              "w"            "w" -> cover; "a" -> continue
                                                                  Whether the log file is saved from scratch or appended

                                                                  1 -> Save log file in the directory called
    KSLOG_PATH[klp]           1,2,str               1             2 -> Save log file in the examples directory
                                                                  str -> If User-defined requires an absolute path

    ISTQDM[tqdm]              1,0;                  0             1-> Display dynamically updated progress bars using the tqdm


    MANUAL_CUPY_FREE[cpfree]  0,1                   1             1-> Maximize GPU usage reduction

    UNIFY_FFT_3D[fft3]        1,0;                  1             1-> Force FFT to process 3D matrices
    """

    def __init__(self):
        self.label = "Settings"
        """
        Custom Parameters
        """
        # --------------------------------------------------------------------
        self.ISSCIPY = 1
        self.ISPYFFTW = 0
        self.ISCUPY = 0
        self.ISNUMBA = 0
        self.NUMBA_SET = {"parallel": 1, "cache": 0, "nogil": 1}
        self.FFT_OVERWRITE = 0
        self.ISDEEPCOPY = -1
        self.DETAIL_LEVEL = 2
        self.KSLOG_FILENAME_TYPE = 1
        self.KSLOG_WRITE_TYPE = "w"
        self.KSLOG_PATH = 1
        self.KSLOG_FILENAME = None
        self.ISTQDM = 0
        self.KSROOTPATH = None  # It may be deleted in subsequent updates
        self.MANUAL_CUPY_FREE = 1
        self.UNIFY_FFT_3D = 1
        # --------------------------------------------------------------------

        """
        Non-custom Parameter
        """
        # --------------------------------------------------------------------
        # 用户不需要设置的参数
        self.KSEIGS_VEC_HISTORY = 0
        self.kseigs_name = None
        self.isopensource = 0
        self.scf_inner_iter = 0
        self.scf_outer_iter = 0
        self.max_gpu_usage = 0
        # --------------------------------------------------------------------

    @property
    def info_print(self):
        Hprint("print the kss information ...")
        property_print(self, list(kss_dict.keys()))

    def setup(self, **kwargs):
        keys = kwargs.keys()

        keys_index_list, target_keys_offcial, _ = keys_check(keys, kss_dict)

        for i, key in enumerate(keys):
            offcail = target_keys_offcial[keys_index_list[i]]
            value_check(
                key, kwargs[key], kss_dict[offcail]["optional_parameters"]
            )
            setattr(self, offcail, kwargs[key])

        if not self.ISCUPY:
            self.MANUAL_CUPY_FREE = 0

    @property
    def initialize(self):
        self.pyfftw_cache = {}
        self.lanczos = None
        self.keruesditer = 0
        self.fft_time = [0]
        self.dot_time = [0]
        self.kseigs_time = [0]
        self.getvxc = [0]
        self.vexx_time = [0]

    @property
    def list_append(self):
        self.dot_time.append(0)
        self.fft_time.append(0)
        self.kseigs_time.append(0)
        self.getvxc.append(0)
        self.vexx_time.append(0)


kss = Settings()
