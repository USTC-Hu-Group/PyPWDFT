# -*- coding: utf-8 -*-
"""
Created on Sat May 20 17:33:06 2023

@author: Jun Gao
"""

import numpy as np
import warnings


"""
------------------------------------------------------------------------------
"""


def sym2num(asym):
    """
    Get the element's atomic number by element symbol.

    Parameters
    ----------
    asym : str
        element symbol.

    Returns
    -------
    anum : int
        atomic number.

    """

    from src.util.constants import PERIODIC_TABLE_DICT

    anum = None
    # ppdata 抓取的数据需要将符号 str 变量的前后空格去掉
    asym = asym.strip()

    if isinstance(asym, str):
        if len(asym) == 1:
            asy = asym.upper()
        elif len(asym) == 2:
            asy = asym[0].upper() + asym[1].lower()
        elif len(asym) == 3:
            asy = asym[0].upper() + asym[1].lower() + asym[2].lower()
        else:
            raise Exception("The input is not a supported symbol")

        for key, value in PERIODIC_TABLE_DICT["brief"].items():
            if asy == key:
                anum = value
                break

    if anum is None:
        raise Exception("The input is not a supported symbol")

    return anum


def num2sym(num):
    """
    Get the element symbol by element's atomic number.

    Parameters
    ----------
    num : int
        atomic number.

    Returns
    -------
    symbol : str
        element symbol.

    """

    from src.util.constants import PERIODIC_TABLE_DICT

    symbol = None

    for key, value in PERIODIC_TABLE_DICT["brief"].items():
        if value == num:
            symbol = key
            break

    if symbol is None:
        raise Exception("The input is not a supported atom number")

    return symbol


def atominfo(self, num):
    """
    Get a variety of additional element information through element's atomic number.

    Parameters
    ----------
    num : int
        atomic number.

    Returns
    -------
    None.

    """

    from src.util.constants import PERIODIC_TABLE_DICT

    anum = num - 1
    self.amass = PERIODIC_TABLE_DICT["details"][anum][1]
    self.venum = PERIODIC_TABLE_DICT["details"][anum][2]
    self.iloc = PERIODIC_TABLE_DICT["details"][anum][3]
    self.occs = PERIODIC_TABLE_DICT["details"][anum][4]
    self.occp = PERIODIC_TABLE_DICT["details"][anum][5]
    self.occd = PERIODIC_TABLE_DICT["details"][anum][6]
    self.iso = PERIODIC_TABLE_DICT["details"][anum][7]
    self.ic = PERIODIC_TABLE_DICT["details"][anum][8]
    self.isref = PERIODIC_TABLE_DICT["details"][anum][9]
    self.ipref = PERIODIC_TABLE_DICT["details"][anum][10]
    self.idref = PERIODIC_TABLE_DICT["details"][anum][11]


"""
------------------------------------------------------------------------------
"""


def meshgrid(n1, n2, n3, indexing="ij", isflatten=True, flatten_order="f"):
    """
    Return a list of coordinate matrices from coordinate vectors.

    Parameters
    ----------
    n1 : int
        Number of discretization points in each dimension.
    n2 : int
        Number of discretization points in each dimension.
    n3 : int
        Number of discretization points in each dimension.
    indexing : str, optional
        Cartesian (‘xy’) or matrix (‘ij’) indexing of output. The default is "ij".
    isflatten : bool, optional
        Whether to return an expanded array. The default is True.
    flatten_order : str, optional
        'C' means to flatten in row-major (C-style) order;
        'F' means to flatten in column-major (Fortran- style) order;
        'A' means to flatten in column-major order if self is Fortran contiguous in memory, row-major order otherwise;
        'K' means to flatten self in the order the elements occur in memory;
        The default is "f" / "F".

    Returns
    -------
    (I, J, K): tuple
        a tuple of coordinate matrices.

    """

    # np.arange(n1) - (np.where(np.arange(n1) >= n1 / 2, 1, 0)) * n1 等价于 np.fft.fftfreq(n1) * n1
    # TODO(Jun Gao): 对于 Ggrid/getEewald/getFewald/kmeans 定义的网格均不一致 需要检查 如果能统一更好
    I, J, K = np.meshgrid(
        np.arange(n1) - (np.where(np.arange(n1) >= n1 / 2, 1, 0)) * n1,
        np.arange(n2) - (np.where(np.arange(n2) >= n2 / 2, 1, 0)) * n2,
        np.arange(n3) - (np.where(np.arange(n3) >= n3 / 2, 1, 0)) * n3,
        indexing=indexing,
    )

    if isflatten:
        I = I.flatten(order=flatten_order)
        J = J.flatten(order=flatten_order)
        K = K.flatten(order=flatten_order)

    return I, J, K


def flatten(a, flatten_order="f"):
    """
    Return a copy of the array collapsed into one dimension.
    To ensure compatibility with older versions of CuPy, such as 9.6.0,
    which do not have the flatten function.

    Parameters
    ----------
    flatten_order : str, optional
        'C' means to flatten in row-major (C-style) order;
        'F' means to flatten in column-major (Fortran- style) order;
        'A' means to flatten in column-major order if self is Fortran contiguous in memory, row-major order otherwise;
        'K' means to flatten self in the order the elements occur in memory;
        The default is "f" / "F".

    Returns
    -------
    a_flatten : 1D-array
        a copy of the array collapsed into one dimension.

    """

    from settings import kss

    if kss.ISCUPY:
        try:
            a_flatten = a.flatten(order=flatten_order)
        except:
            a_flatten = a.reshape((a.size,), order=flatten_order)
    else:
        a_flatten = a.flatten(order=flatten_order)

    return a_flatten


def triu_indices(n, k=0, m=None):
    """
    Returns the indices of the upper triangular matrix.
    Here, the first group of elements contains row coordinates of all indices
    and the second group of elements contains column coordinates.

    To ensure compatibility with older versions of CuPy, such as 9.6.0,
    which do not have the triu_indices function.

    Parameters
    ----------
    n (int) – The size of the arrays for which the returned indices will be valid.

    k (int, optional) – Refers to the diagonal offset. By default, k = 0 i.e. the main dialogal.
    The positive value of k denotes the diagonals above the main diagonal, while the negative
    value includes the diagonals below the main diagonal.

    m (int, optional) – The column dimension of the arrays for which the returned arrays will be valid. By default, m = n.


    Returns
    -------
    indices : tuple of ndarrays
    The indices for the triangle. The returned tuple contains two arrays, each with the indices along one dimension of the array.
    """

    from settings import kss

    if kss.ISCUPY:
        import cupy as cp

        try:
            indices = cp.triu_indices(n, k=k, m=m)
        except:
            indices = triu_indices_compat_cupy(n, k=k, m=m)
    else:
        import numpy as np

        indices = np.triu_indices(n, k=k, m=m)

    return indices


def triu_indices_compat_cupy(n, k=0, m=None):
    """
    Custom implementation of triu_indices for compatibility with older versions of CuPy
    """

    import cupy as cp

    if m is None:
        m = n

    rows = cp.arange(n).reshape(-1, 1)
    cols = cp.arange(m).reshape(1, -1)
    mask = rows <= (cols - k)

    return cp.where(mask)


"""
------------------------------------------------------------------------------
"""


def Hprint(a, style=2):
    """
    print headline

    eg: Hprint("EXAMPLE",style)

        style == 0:

            #######################################################
            #####                   EXAMPLE                   #####
            #######################################################

        style == 1:

            EXAMPLE

        style == 2:

            -------------------------------------------------------
            EXAMPLE

        style == 3:

            ***********************************
            EXAMPLE

        style == 4:

            ===================================
            EXAMPLE
    """

    if style == 0:
        nums0 = 55
        if len(a) > nums0 - 12:
            nums0 = len(a) + 12

        num1 = round((nums0 - 12 - len(a)) / 2)
        num2 = nums0 - 12 - num1 - len(a)

        print("")
        print("#" * nums0)
        print("##### " + " " * num1 + a + " " * num2 + " #####")
        print("#" * nums0)
    else:
        if style == 1:
            print("")
        elif style == 2:
            print("")
            print("-" * 55)
        elif style == 3:
            print("")
            print("*" * 35)
        elif style == 4:
            print("")
            print("=" * 35)

        if isinstance(a, str):
            print(a)
        else:
            warnings.warn("! Wrong input for Hprint fuction")


def array_reshape(array, mode):
    """
    For better conversion between (n, ) and (n, 1)/(1, n)

    Parameters
    ----------
    array : array_like
        (n, ) or (n, 1)/(1, n) array.
    mode : str
        "1dto2d" for (n, ) --> (n, 1);
        "2dto1d" for (n, 1) --> (n,) or (1, n) --> (n,)

    Returns
    -------
    array : array_like
        (n, ) or (n, 1)/(1, n) array.

    """

    shape = array.shape

    if mode == "1dto2d":
        """
        (n, ) --> (n, 1)
        """

        if len(shape) == 1:
            array = array.reshape((shape[0], -1), order="f")
        elif len(shape) == 2:
            pass
        else:
            raise Exception("array_reshape(array,1) : len(shape) != 1 or 2")
    elif mode == "2dto1d":
        """
        (n, 1) --> (n,)
        or
        (1, n) --> (n,)
        """

        if len(shape) == 1:
            pass
        elif len(shape) == 2:
            if shape[0] == 1:
                array = array[0, :]
            elif shape[1] == 1:
                array = array[:, 0]
        else:
            raise Exception("array_reshape(array,1) : len(shape) != 1 or 2")

    return array


def auto_expand_hstack(expand_array, new_array, index):
    """
    Smarter expansion of arrays.
    Assignment is performed when the ordinal does not exceed the array dimension.
    Horizontal concatenation when ordinals exceed array dimensions.

    """

    from settings import kss

    if kss.ISCUPY:
        import cupy as np
    else:
        import numpy as np

    if expand_array is None:
        expand_array = new_array
    else:
        max_index = expand_array.shape[1]
        if index < max_index:
            expand_array[:, index : index + 1] = new_array
        elif index == max_index:
            expand_array = np.hstack((expand_array, new_array))
        else:
            raise Exception(
                f"! index is too big; max_index:{max_index}; index:{index}"
            )

    return expand_array


def islabel(X):
    """
    如果是带有 label 变量的实例化对象，返回对应的 label 字段
    否则返回 "NCT" 字段
    """

    if hasattr(X, "label"):
        label = X.label
    else:
        label = "NCT"

    return label


def n2c(X):
    """
    将 CPU 端的数组传到 GPU 端
    """

    from settings import kss

    if kss.ISCUPY:
        import cupy as cp

        if isinstance(X, np.ndarray):
            return cp.array(X)
        else:
            return X
    else:
        raise Exception("!!! This function cannot be used in the CPU version")


def c2n(X):
    """
    将 GPU 端的数组传到 CPU 端
    """

    from settings import kss

    if kss.ISCUPY:
        import cupy as cp

        cp_type = type(cp.arange(1))
        if isinstance(X, cp_type):
            return X.get()
        else:
            return X
    else:
        raise Exception("!!! This function cannot be used in the CPU version")


def Singleton(cls):
    """
    Singleton pattern decorator
    """

    from threading import RLock

    single_lock = RLock()

    instance = {}

    def _singleton_wrapper(*args, **kargs):
        with single_lock:
            if cls not in instance:
                instance[cls] = cls(*args, **kargs)
        return instance[cls]

    return _singleton_wrapper


def numba_decorator(func):
    """
    Call the decorator of the numba library
    """

    from settings import kss

    if kss.ISNUMBA:
        from numba import njit

        return njit(
            parallel=kss.NUMBA_SET["parallel"] == 1,
            cache=kss.NUMBA_SET["cache"] == 1,
            nogil=kss.NUMBA_SET["nogil"] == 1,
        )(func)
    else:
        return func


def getpath():
    """
    get path for ppdata, kslog, WAVECAR ect
    """

    import os

    cwd = os.getcwd()

    try:
        root_path = os.environ["PyPWDFT_ROOT_PATH"]
    except KeyError:
        from settings import kss

        if kss.KSROOTPATH is not None:
            root_path = kss.KSROOTPATH
        elif cwd[-8:] == "examples":
            root_path = cwd[:-9]
        else:
            root_path = cwd

    listdir = os.listdir(root_path)
    if "src" not in listdir and "ppdata" not in listdir:
        raise Exception(
            f"!!! The obtained root path is incorrect: {root_path}"
        )

    pp_path = os.path.join(root_path, "ppdata")
    pp_default_path = os.path.join(pp_path, "default")

    path_dict = {
        "cwd": cwd,
        "root_path": root_path,
        "pp_path": pp_path,
        "ppdefault_path": pp_default_path,
    }

    return path_dict


def tobytes(data, tobytes_order="f"):
    """
    Convert into binary data.
    """

    if np.isscalar(data):
        data = np.float64(data)

    binary_data = data.tobytes(order=tobytes_order)

    return binary_data


def keys_check(keys, target_dict):
    """
    检查输入的参数名称是否在允许的范围内
    """

    target_keys_offcial = []
    target_keys_alias = []
    keys_index_list = []
    if_have_alias = False

    target_keys_offcial = list(target_dict.keys())

    if "alias" in list(target_dict.values())[0].keys():
        if_have_alias = True
        for key, value in target_dict.items():
            target_keys_alias.append(value["alias"])

    for key in keys:
        if key in target_keys_offcial:
            index = target_keys_offcial.index(key)
            keys_index_list.append(index)
            if if_have_alias:
                alias = target_keys_alias[index]
                if alias in keys:
                    raise Exception(
                        f"!!! Repeated parameter input for kss: {key} and {alias}"
                    )
        elif key in target_keys_alias:
            index = target_keys_alias.index(key)
            keys_index_list.append(index)
            offcial = target_keys_offcial[index]
            if offcial in keys:
                raise Exception(
                    f"!!! Repeated parameter input for kss: {key} and {offcial}"
                )
        else:
            raise Exception(f"!!! Without this parameter for kss: {key}")

    return keys_index_list, target_keys_offcial, target_keys_alias


def value_check(key, value, optional_value):
    """
    检查输入的参数值是否在允许的范围内
    """

    if "str" in optional_value:
        if isinstance(value, str):
            value = "str"

    if "dict" in optional_value:
        if isinstance(value, dict):
            value = "dict"

    if "posint" in optional_value:
        if isinstance(value, int) and value > 0:
            value = "posint"
        else:
            raise Exception(
                f"!!! You need to assign a positive integer for {key}"
            )

    if "posfloat" in optional_value:
        if isinstance(value, float) and value > 0:
            value = "posfloat"
        else:
            raise Exception(
                f"!!! You need to assign a positive float for {key}"
            )

    if "non-nega-int" in optional_value:
        if isinstance(value, int) and value >= 0:
            value = "non-nega-int"
        else:
            raise Exception(
                f"!!! You need to assign a non-negative integer for {key}"
            )

    if "non-nega-float" in optional_value:
        if isinstance(value, float) and value >= 0:
            value = "non-nega-float"
        else:
            raise Exception(
                f"!!! You need to assign a non-negative float for {key}"
            )

    if value not in optional_value:
        raise Exception(
            f"!!! Parameter setting error {key}: {value}; Allowable value: {optional_value}"
        )


def property_print(obj, property_list, order=None):
    """
    输出基本的参数信息
    """

    import math

    max_len = max(
        math.ceil(max([len(i) for i in property_list]) / 10) * 10, 20
    )

    for property_name in property_list:
        obj_property = getattr(obj, property_name)

        if order is None:
            if isinstance(obj_property, (list, tuple, np.ndarray)):
                print(f"{property_name: <{max_len}} =")
                print(obj_property)
            else:
                print(f"{property_name: <{max_len}} = {obj_property}")
        elif order == "shape":
            property_shape = property_name + ".shape"
            property_dtype = property_name + ".dtype"
            print(
                f"{property_shape: <{max_len}} = {obj_property.shape}; "
                f"{property_dtype: <{max_len}} = {obj_property.dtype}"
            )


def get_nthreads():
    """
    获取设置的线程数目
    """

    import os

    try:
        nthreads = int(os.environ["MKL_NUM_THREADS"])
    except KeyError:
        nthreads = int(os.cpu_count() / 1)

    return nthreads


def format_bytes(size):
    """
    返回相应规格的内存数目及单位
    """

    unit = 1024
    n = 0
    unit_list = ("B", "KB", "MB", "GB", "TB")
    while size >= unit and n < len(unit_list) - 1:
        size /= unit
        n += 1
    return size, unit_list[n]


def get_array_memory(array, array_name=""):
    """
    获取数组占用的内存或显存大小
    """
    from settings import kss

    if kss.ISCUPY:
        import cupy as np
    else:
        import numpy as np

    if isinstance(array, np.ndarray):
        nbytes = array.nbytes
        print("")
        size, unit_name = format_bytes(nbytes)
        print(
            f"Memory occupied by {array_name} is {size :> 8.2f} {unit_name} {array.dtype} {array.shape}"
        )
    else:
        raise Exception(f"{array_name} is not a NumPy/CuPy array ")


def cupy_free_all_blocks():
    """
    Release free all blocks.
    """

    from settings import kss

    if kss.ISCUPY:
        import cupy as cp

        mempool = cp.get_default_memory_pool()
        pinned_mempool = cp.get_default_pinned_memory_pool()
        mempool.free_all_blocks()
        pinned_mempool.free_all_blocks()


def cupy_set_limit(device_id, size=None, fraction=None):
    """
    Sets the upper limit of memory allocation of the current device.

    Parameters
    ----------
    device_id : int or cupy.cuda.Device
        Index of the device to manipulate.
        Be careful that the device ID (a.k.a. GPU ID) is zero origin.
        If it is a Device object, then its ID is used.
        The current device is selected by default.
    size : int, optional
        Limit size in bytes. The default is None.
    fraction : float, optional
        Fraction in the range of [0, 1]. The default is None.

    """

    from settings import kss

    if kss.ISCUPY:
        import cupy as cp

        mempool = cp.get_default_memory_pool()

        with cp.cuda.Device(device_id):
            if size is not None and fraction is None:
                mempool.set_limit(size=size * 1024**3)
            elif fraction is not None and size is None:
                mempool.set_limit(fraction=fraction)
            else:
                raise Exception("! Wrong input for size or fraction")
    else:
        print("cupy_set_limit::kss.ISCUPY != 1")


def cupy_set_device_id(device_id):
    """
    Makes this device current.

    Parameters
    ----------
    device_id : int or cupy.cuda.Device
        Index of the device to manipulate.
        Be careful that the device ID (a.k.a. GPU ID) is zero origin.
        If it is a Device object, then its ID is used.
        The current device is selected by default.

    """

    from settings import kss

    if kss.ISCUPY:
        import cupy as cp

        device = cp.cuda.Device(device_id)
        device.use()
        print(f"CuPy is running on GPU: {device_id}")
    else:
        print("cupy_set_device_id::kss.ISCUPY != 1")


def cupy_get_device_id():
    from settings import kss

    if kss.ISCUPY:
        import cupy as cp

        # 查看系统中的 GPU 数量
        gpu_count = cp.cuda.runtime.getDeviceCount()
        print(f"Number of available GPUs: {gpu_count}")

        # 获取当前活跃的 GPU 设备 ID
        current_device = cp.cuda.get_device_id()
        print(f"CuPy is running on GPU: {current_device}")
    else:
        print("cupy_get_device_id::kss.ISCUPY != 1")

    return current_device, gpu_count


def cupy_stream_synchronize(mode="default", stream=None):
    """
    Synchronizes the current thread to the device

    Parameters
    ----------
    mode : str, optional
        "default", "global", "specific". The default is "default".
        "default" : CUDA default stream;
        "global"  : entire device, synchronized globally;
        "specific": specific stream;
    stream : CUDA stream, optional
        The default is None.

    """

    from settings import kss

    if kss.ISCUPY:
        import cupy as cp

        if mode == "default":
            cp.cuda.Stream.null.synchronize()
        elif mode == "global":
            cp.cuda.Device().synchronize()
        elif mode == "specific" and stream is not None:
            stream.synchronize()
        else:
            raise Exception("! Wrong input for mode or stream")
    else:
        print("cupy_stream_synchronize::kss.ISCUPY != 1")


def timer(
    time_nodes=None,
    info=None,
    *,
    precise_timing_gpu=0,
    mode="default",
    stream=None,
):
    """
    Timer for CPU/GPU

    precise_timing_gpu=1 -> Call function 'cupy_stream_synchronize'
    precisely for GPU timing but it will affect performance

    eg1:
        t1 = timer()

        xxxx
        xxxx

        t2 = timer()

        >>>
    eg2:
        t1 = timer()

        xxxx
        xxxx

        timer(t1)

        >>> !!! Time for this section is xx.xxxx s

    eg3:
        t1 = timer()

        xxxx
        xxxx

        timer(t1, "step 1")

        >>> !!! Time for step 1 is xx.xxxx s

    eg4:
        t1 = timer(precise_timing_gpu=1)

        xxxx
        xxxx

        timer(t1, "step 1", precise_timing_gpu=1)

        >>> !!! Time for step 1 is xx.xxxx s
    eg5:
        t1 = timer(precise_timing_gpu=1, mode="specific", stream=stream_A)

        xxxx
        xxxx

        timer(t1, "step 1", precise_timing_gpu=1, mode="specific", stream=stream_A)

        >>> !!! Time for step 1 is xx.xxxx s
    """

    import time

    if precise_timing_gpu:
        cupy_stream_synchronize(mode, stream)

    t = time.time()

    if time_nodes is not None:
        if info is None:
            info = "this section"
        print(f"!!! Time for {info} is {(t - time_nodes): .4f} s")

    return t


def set_cpu_affinity(device_id):
    import psutil

    if isinstance(device_id, int) and device_id >= 0:
        id_list = list(range(device_id, device_id + get_nthreads()))
    elif isinstance(device_id, list):
        id_list = device_id
    elif isinstance(device_id, tuple) and len(device_id) == 2:
        id_list = list(range(device_id[0], device_id[0] + device_id[1]))
    else:
        raise Exception("! Wrong input for device_id")

    p = psutil.Process()
    p.cpu_affinity(id_list)

    print(f"Current CPUs affinity: {p.cpu_affinity()}")


def get_cpu_affinity():
    import psutil

    # 获取系统中的 CPU 核数量
    cpu_count = psutil.cpu_count()
    print(f"Total number of CPUs: {cpu_count}")

    # 获取当前进程的 CPU 亲和性
    # TODO(Jun Gao): psutil.Process(os.getpid())
    p = psutil.Process()
    current_affinity = p.cpu_affinity()
    print(f"Current CPUs affinity: {current_affinity}")


def get_cpu_memory_usage():
    import psutil

    p = psutil.Process()
    memory_usage_bytes = p.memory_info().rss

    size, unit_name = format_bytes(memory_usage_bytes)
    print(f"Current CPU used : {size :> 8.2f} {unit_name}")


def get_gpu_memory_usage():
    from settings import kss

    if kss.ISCUPY:
        import cupy as cp

        pool = cp.get_default_memory_pool()
        used_bytes = pool.used_bytes()
        total_bytes = pool.total_bytes()

        used_size, used_unit_name = format_bytes(used_bytes)
        total_size, total_unit_name = format_bytes(total_bytes)
        print(f"Current GPU used : {used_size :> 8.2f} {used_unit_name}")
        print(f"Total GPU used   : {total_size :> 8.2f} {total_unit_name}")


def get_memory_usage(info=None, always_outputs=0):
    from settings import kss

    if kss.DETAIL_LEVEL >= 3 or always_outputs:
        print("")
        if info is not None and isinstance(info, str):
            print(info)

        get_cpu_memory_usage()
        get_gpu_memory_usage()
        print("")


def find_gc_arrays(min_size=1, unit="MB"):
    # TODO(Jun Gao): 对于 NumPy 数组监测不完全
    import gc
    from settings import kss

    if kss.ISCUPY:
        import cupy as cp

    unit_list = ("B", "KB", "MB", "GB", "TB")
    if unit in unit_list:
        min_size_b = min_size * 1024 ** (unit_list.index(unit))
    else:
        print("! Invalid unit; The default is set to MB.")
        min_size_b = min_size * 1024**2

    gc_np_arrays = []
    gc_cp_arrays = []

    # gc.get_objects() 返回一个解释器跟踪的所有对象的列表
    for obj in gc.get_objects():

        obj_flags = None
        if isinstance(obj, np.ndarray):
            obj_flags = "np"
        elif kss.ISCUPY:
            if isinstance(obj, cp.ndarray):
                obj_flags = "cp"

        if obj_flags is not None and min_size_b <= obj.nbytes:
            gc_arrays = gc_np_arrays if obj_flags == "np" else gc_cp_arrays
            obj_size, obj_size_unit = format_bytes(obj.nbytes)
            gc_arrays.append(
                {
                    "id": id(obj),
                    "shape": obj.shape,
                    "dtype": obj.dtype,
                    "nbytes": obj.nbytes,
                    "size": obj_size,
                    "unit": obj_size_unit,
                }
            )

    if not gc_np_arrays and not gc_cp_arrays:
        print("未找到满足条件的 NumPy/CuPy 数组")
        return

    gc_np_arrays.sort(key=lambda x: x["nbytes"], reverse=True)
    gc_cp_arrays.sort(key=lambda x: x["nbytes"], reverse=True)

    np_arrays_nbytes = 0
    cp_arrays_nbytes = 0

    print(f"--- 发现 {len(gc_np_arrays)} 个大型 NumPy 数组 (>{min_size} {unit}) ---")
    for arr_info in gc_np_arrays:
        print(
            f"ID: {arr_info['id']}, "
            f"Shape: {arr_info['shape']}, "
            f"Dtype: {arr_info['dtype']}, "
            f"Memory: {arr_info['size'] :> 8.2f} {arr_info['unit']}"
        )
        np_arrays_nbytes += arr_info["nbytes"]
    if np_arrays_nbytes != 0:
        size_total, unit_total = format_bytes(np_arrays_nbytes)
        print(
            f"Total memory usage of NumPy arrays: {size_total:> 8.2f} {unit_total}"
        )

    print(f"--- 发现 {len(gc_cp_arrays)} 个大型 CuPy 数组 (>{min_size} {unit}) ---")
    for arr_info in gc_cp_arrays:
        print(
            f"ID: {arr_info['id']}, "
            f"Shape: {arr_info['shape']}, "
            f"Dtype: {arr_info['dtype']}, "
            f"Memory: {arr_info['size'] :> 8.2f} {arr_info['unit']}"
        )
        cp_arrays_nbytes += arr_info["nbytes"]
    if cp_arrays_nbytes != 0:
        size_total, unit_total = format_bytes(cp_arrays_nbytes)
        print(
            f"Total memory usage of CuPy arrays: {size_total:> 8.2f} {unit_total}"
        )
    print("------------------------------------------")


def find_nearest_2357_smooth(num_grid, zoom_factor=(0.95, 1.15)):
    """
    找到与目标数字最接近的且能被 2、3、5、7 整除的组合
    """

    def combination_2357(x):

        combination = [0] * 4

        for index, p in enumerate([2, 3, 5, 7]):
            while x % p == 0 and x > 1:
                x //= p
                combination[index] += 1

        if x == 1:
            score = (
                combination[0] * 1000
                + combination[1] * 100
                + combination[2] * 10
                + combination[3]
            )
            return combination, score
        else:
            return None, None

    n_min = int(zoom_factor[0] * num_grid)
    n_max = int(zoom_factor[1] * num_grid)
    nn = np.arange(n_min, n_max)

    num_list = []
    com_list = []
    score_list = []
    for n in nn:
        combination, score = combination_2357(n)
        if combination is not None:
            num_list.append(n)
            com_list.append(combination)
            score_list.append(score)

    if len(score_list) == 0:
        return None, None
    else:
        max_index = score_list.index(max(score_list))

        return num_list[max_index], com_list[max_index]


"""
------------------------------------------------------------------------------
"""


def banner():
    """
    打印 PyPWDFT 的横幅
    """

    from src.util.constants import PYPWDFT_VERSION as v

    """print banner for PyPWDFT"""

    print(
        f"""
                   [-*-   V {v}    -*-]
[Python-based Plane-Wave Density Functional Theory Solver]
 ____         ____         ____         ____         ____
(    \       /    \       /    \       /    \       /    )     
|  ####################################################  |
(__#_/       \____/       \____/       \____/       \_#__)        
   #  ____         ______        ______  _____ _____  #
   # |  _ \ _   _ |  _ \ \      / /  _ \|  ___|_   _| #
   # | |_) | | | || |_) \ \ /\ / /| | | | |__   | |   #
   G |  __/| |_| ||  __/ \ V  V / | |_| |  __|  | |   J
   # | |    \__, || |     \_/\_/  |____/| |     | |   #
   # |_|    |___/ |./                   |./     |./   #   
 __#_         ____         ____         ____         _#__
(  # \       /    \       /    \       /    \       / #  )  
|  ####################################################  |
(____/       \____/       \____/       \____/       \____)

    """
    )
