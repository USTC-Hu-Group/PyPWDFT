# -*- coding: utf-8 -*-
"""
Created on Sun May 28 10:20:14 2023

@author: Jun Gao
"""

import os
import time
import sys
from src.util.tools import Singleton, getpath
from settings import kss
import warnings


@Singleton
class KS_Logger(object):
    """
    A function used to save data output to a log
    Singleton mode is used to ensure that there is only one instance

    Usage:
        from logger import kslog

        kslog.start
        ...
        computational process
        ...
        kslog.end

    """

    def __init__(self):
        self.terminal = sys.__stdout__

    @property
    def start(self):

        if kss.KSLOG_FILENAME is not None:
            if kss.KSLOG_FILENAME_TYPE == 3:
                filename = kss.KSLOG_FILENAME
            else:
                warnings.warn("!!! Wrong setting for KSLOG_FILENAME_TYPE")
        elif kss.KSLOG_FILENAME_TYPE == 1:
            filename = "PyPWDFT.txt"
        elif kss.KSLOG_FILENAME_TYPE == 2:
            t = time.strftime("-%Y%m%d-%H%M%S", time.localtime())  # 时间戳
            filename = "log" + t + ".txt"
        else:
            raise Exception(
                "!!! Wrong parameter::KSLOG_FILENAME_TYPE or KSLOG_FILENAME"
            )

        self.filename = filename

        path_dict = getpath()

        if kss.KSLOG_PATH == 1:
            path_kslog = os.path.join(path_dict["cwd"], self.filename)
        elif kss.KSLOG_PATH == 2:
            path_kslog = os.path.join(path_dict["exam_path"], self.filename)
        else:
            path_kslog = os.path.join(kss.KSLOG_PATH, self.filename)
        self.path_kslog = path_kslog

        if kss.KSLOG_WRITE_TYPE.upper() == "W":
            self.log = open(self.path_kslog, "w", encoding="utf-8")
        elif kss.KSLOG_WRITE_TYPE.upper() == "A":
            self.log = open(self.path_kslog, "a", encoding="utf-8")
        sys.stdout = self.log

    @property
    def end(self):
        sys.stdout = self.terminal
        self.log.close()

    @property
    def flush(self):
        sys.stdout.flush()


kslog = KS_Logger()
