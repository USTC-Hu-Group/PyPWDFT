# -*- coding: utf-8 -*-
"""
Created on Sun May 21 19:49:33 2023

@author: Jun Gao, Yanren Chen
"""

import os
import re
import numpy as np
import numpy.matlib
from src.util.tools import sym2num, num2sym, getpath
from src.util.constants import e2Def


class Ppdata:
    """
    PPDATA  Class for storing pseudopotential data.

    Note: Currently only UPF files are supported.

    Usage:

        pp = Ppdata(atom) reads the pseudopotential provided by users,
        which should be in the path 'RootToPyPWDFT/ppdata', if user
        do not provide the file, it will load the default pseudopotential
        file provided by PyPWDFT corresponding to the ATOM, which can also
        be found in the path 'RootToPyPWDFT/ppdata/default'.

        pp = Ppdata(asym) reads the pseudopotential corresponding to the
        atom symbol asym.

        pp = Ppdata(num) reads the pseudopotential corresponding to the
        atom number num.

    """

    def __init__(self, **kwargs):
        """
        1--kwargs：asym; ppfinfo
        2--kwargs：num; ppfinfo
        3--kwargs：atom; ppfinfo
        """

        self.label = "Ppdata"
        self.anum = None
        self.info = None
        self.venum = None
        self.r = None
        self.rab = None
        self.vloc = None
        self.rho_atc = None
        self.semilocal = None
        self.nonloc = None
        self.rhoatom = None
        self.drhoc = None
        # needed for FR calculation, jjj is the quantum number of orbital-spin angle function
        self.spinorb = None
        self.setup(**kwargs)

    def setup(self, **kwargs):
        keys = kwargs.keys()

        if len(keys) != 2:
            raise Exception(
                "! Wrong input for Ppdata.setup :: The number of input parameters is not equal to 2"
            )
        else:
            if "asym" in keys:
                asym = kwargs["asym"]
            elif "num" in keys:
                num = kwargs["num"]
                asym = num2sym(num)
            elif "atom" in keys:
                atom = kwargs["atom"]
                num = atom.anum
                asym = num2sym(num)

            ppfinfo = kwargs["ppfinfo"]

            self.get_pp_path()

            pptype, ppext = self.pypwdftpptype(ppfinfo[0], ppfinfo[1])

            ppregexp = asym + "[._-]" + pptype + "[\w.-]*" + ppext
            pppath = self.pp_path
            ppfile = self.dirregexp(pppath, ppregexp)
            if ppfile is None or pptype == "default":
                pppath = self.ppdefault_path
                ppregexp = asym + "[_,.,-][\w,.,-]*" + ppext
                ppfile = self.dirregexp(pppath, ppregexp)
            if ppfile is None:
                raise Exception("! The pseudopotential file does not exist")
            if ppext.upper() == "UPF":
                self.upfread(ppfile)
            elif ppext.upper() == "PSP8":
                self.psp8read(ppfile)
            else:
                raise Exception(
                    "! The pseudopotential file type is not supported"
                )

            self.ppfile = ppfile
            print(f"The pseudopotential for {asym} is loaded from {ppfile}")

    def pypwdftpptype(self, s=None, ext=None):

        if s is not None and ext is None:
            pypwdftpptype = s
            pypwdftpptypeext = "upf"
        elif s is not None and ext is not None:
            pypwdftpptype = s
            pypwdftpptypeext = ext
        else:
            pypwdftpptype = None
            pypwdftpptypeext = None

        if pypwdftpptype is None:
            pypwdftpptype = "default"

        if pypwdftpptypeext is None:
            pypwdftpptypeext = "upf"

        return pypwdftpptype, pypwdftpptypeext

    def get_pp_path(self):
        path_dict = getpath()
        self.pp_path = path_dict["pp_path"]
        self.ppdefault_path = path_dict["ppdefault_path"]

    def dirregexp(self, path, exp):
        dirlist = os.listdir(path)
        pathfile = None
        for i in range(len(dirlist)):
            matchStr = re.match(exp, dirlist[i])
            if matchStr is not None:
                file = matchStr.group()
                # pathfile = path + file
                pathfile = os.path.join(path, file)
                return pathfile

    def upfread(self, ppfile):
        e2 = e2Def()
        # Read the file into a long string
        file = open(ppfile, "r")
        str = file.read()
        file.close()
        # Remove all comments in the upf file;
        str = re.sub(r"<\-.*?\->", "", str)

        # -------------------------------------------------------------------------
        #  Read the version of upf file.
        # In the case the version is not specified, empty string is assigned.
        UPFstr, UPFattr = self.upfreadfield(str, "UPF")
        self.info = {}
        self.info["pptype"] = "upf"
        self.info["version"] = UPFattr[0][1][0]
        if self.info["version"] != "2.0.1":
            print("upf version is not 2.0.1.")
            # pp=upfreadold(pp,filename)
            pass
        UPFstr = UPFstr[0]
        # -------------------------------------------------------------------------

        #  Read the PP_INFO of upf file.
        #  If there are multiple PP_INFO fields exist, they will be merged into a
        #  single string and stored in upf.info.
        infostr = self.upfreadfield(UPFstr, "PP_INFO")[0]
        self.info["message"] = ""
        for infos in infostr:
            self.info["message"] += infos
        self.info["message"] = self.info["message"].strip()
        # -------------------------------------------------------------------------

        #  Read the PP_HEADER of upf file.
        #  If there are multiple PP_HEADER fields exist, it is invalid.
        headerkey = [
            "generated",
            "author",
            "date",
            "comment",
            "element",
            "pseudo_type",
            "relativistic",
            "functional",
            "is_ultrasoft",
            "is_paw",
            "is_coulomb",
            "has_so",
            "has_wfc",
            "has_gipaw",
            "paw_as_gipaw",
            "core_correction",
            "z_valence",
            "total_psenergy",
            "wfc_cutoff",
            "rho_cutoff",
            "l_max",
            "l_max_rho",
            "l_local",
            "mesh_size",
            "number_of_wfc",
            "number_of_proj",
        ]
        headerinit = [
            "",
            "",
            "",
            "",
            "",
            "",
            "",
            "",
            False,
            False,
            False,
            False,
            False,
            False,
            False,
            False,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
        ]
        attr = self.upfreadfield(UPFstr, "PP_HEADER")[1]
        self.info = self.upfassignattr(
            self.info, attr[0], headerkey, headerinit
        )
        upf_mesh_size = int(self.info["mesh_size"])
        upf_nbeta = int(self.info["number_of_proj"])
        self.anum = sym2num(self.info["element"])
        self.venum = self.info["z_valence"]
        # -------------------------------------------------------------------------

        #  Read the PP_MESH of upf file.
        #  If there are multiple PP_MESH fields exist, it is invalid.
        meshkey = ["dx", "mesh", "xmin", "rmax", "zmesh"]
        meshinit = [None, None, None, None, None]
        meshstr, attr = self.upfreadfield(UPFstr, "PP_MESH")
        self.info = self.upfassignattr(self.info, attr[0], meshkey, meshinit)
        # Read PP_R from PP_MESH
        meshstr = meshstr[0]
        Rstr = self.upfreadfield(meshstr, "PP_R")[0]
        self.r = self.upfreadtable(str=Rstr[0])
        # Read PP_RAB from PP_MESH
        RABstr = self.upfreadfield(meshstr, "PP_RAB")[0]
        self.rab = self.upfreadtable(str=RABstr[0])
        # -------------------------------------------------------------------------

        #  Read the PP_NLCC of upf file.
        # If there are multiple PP_NLCC fields exist, it is invalid. However, the
        #  field itself is optional.
        nlccstr = self.upfreadfield(UPFstr, "PP_NLCC")[0]
        if nlccstr != []:
            self.rho_atc = self.upfreadtable(nlccstr[0])
        # -------------------------------------------------------------------------

        # Read the PP_SEMILOCAL of upf file.
        # If there are multiple PP_SEMILOCAL fields exist, it is invalid. However,
        # the field itself is optional. The original input is in the unit of
        # Ry^{1/2}.
        semilocalkey = ["L", "J"]
        semilocalinit = [None, None]
        semilocalstr = self.upfreadfield(UPFstr, "PP_SEMILOCAL")[0]
        if semilocalstr != []:
            semilocalstr = semilocalstr[0]
            self.semilocal = {}
            self.semilocal = self.upfinitattrtable(
                self.semilocal, semilocalkey, semilocalinit, upf_nbeta
            )
            self.semilocal["VNL"] = np.zeros([upf_mesh_size, upf_nbeta])
            for ibeta in range(upf_nbeta):
                ibeta += 1
                vnlstr, attr = self.upfreadfield(
                    semilocalstr, "PP_VNL" + "{}".format(ibeta)
                )
                self.semilocal = self.upfassignattr(
                    self.semilocal,
                    attr[0],
                    semilocalkey,
                    semilocalinit,
                    ibeta - 1,
                )
                self.nonloc["VNL"][:, [ibeta - 1]] = self.upfreadtable(
                    str=vnlstr[0]
                )
                # convert to current unit
                self.semilocal["VNL"] = self.semilocal["VNL"] * np.sqrt(e2 / 2)
        # -------------------------------------------------------------------------

        #  Read the PP_LOCAL of upf file.
        #  If there are multiple PP_LOCAL fields exist, it is invalid. The original
        #  input is in the unit of Ry.
        localstr = self.upfreadfield(UPFstr, "PP_LOCAL")[0]
        if localstr != []:
            self.vloc = self.upfreadtable(str=localstr[0])
            # convert to current unit
            self.vloc = self.vloc / 2 * e2
        # -------------------------------------------------------------------------

        #  Read the PP_NONLOCAL of upf file.
        #  If there are multiple PP_NONLOCAL fields exist, it is invalid. The
        #  original input, D is in the unit of Ry; and beta is in the unit of
        #  Bohr^{1/2}.
        nonlocbetakey = [
            "label",
            "angular_momentum",
            "cutoff_radius_index",
            "cutoff_radius",
            "ultrasoft_cutoff_radius",
            "norm_conserving_radius",
        ]
        sobetainit = ["", None, None, None, None, None]
        nonlocstr = self.upfreadfield(UPFstr, "PP_NONLOCAL")[0]
        if nonlocstr != []:
            nonlocstr = nonlocstr[0]
            self.nonloc = {}
            self.nonloc = self.upfinitattrtable(
                self.nonloc, nonlocbetakey, sobetainit, upf_nbeta
            )
            self.nonloc["nbeta"] = upf_nbeta
            self.nonloc["beta"] = np.zeros([upf_mesh_size, upf_nbeta])
            self.nonloc["lll"] = np.zeros([1, upf_nbeta])
            for ibeta in range(upf_nbeta):
                ibeta += 1
                betastr, attr = self.upfreadfield(
                    nonlocstr, "PP_BETA." + "{}".format(ibeta)
                )
                self.nonloc = self.upfassignattr(
                    self.nonloc, attr[0], nonlocbetakey, sobetainit, ibeta - 1
                )
                self.nonloc["beta"][:, [ibeta - 1]] = self.upfreadtable(
                    str=betastr[0]
                )
            self.nonloc["lll"] = self.nonloc["angular_momentum"]
            dijstr = self.upfreadfield(nonlocstr, "PP_DIJ")[0]
            self.nonloc["dij"] = self.upfreadtable(
                str=dijstr[0], n=upf_nbeta, m=upf_nbeta
            )
            # convert to current unit
            self.nonloc["dij"] = self.nonloc["dij"] / 2 * e2

            if self.info["is_ultrasoft"] == "T" or self.info["is_paw"] == "T":
                # TODO(Yanren Chen): 这一段代码尚未完成
                pass
        # -------------------------------------------------------------------------

        # Read the PP_RHOATOM of upf file.
        # If there are multiple PP_RHOATOM fields exist, it is invalid.
        rhoatomstr = self.upfreadfield(UPFstr, "PP_RHOATOM")[0]
        self.rhoatom = self.upfreadtable(rhoatomstr[0])
        # -------------------------------------------------------------------------

        #  Read the PP_SPIN_ORB of upf file.
        #  If there are multiple PP_SPIN_ORB fields exist, it is invalid.
        #  Only for the full relativistic pseudopotential.
        sobetakey = ["index", "lll", "jjj"]
        sobetainit = [None, None, None]
        spinorbstr = self.upfreadfield(UPFstr, "PP_SPIN_ORB")[0]
        if spinorbstr != []:
            spinorbstr = spinorbstr[0]
            self.spinorb = {}
            self.spinorb = self.upfinitattrtable(
                self.spinorb, sobetakey, sobetainit, upf_nbeta
            )
            for ibeta in range(upf_nbeta):
                ibeta += 1
                attr = self.upfreadfield(
                    semilocalstr, "PP_RELBETA." + "{}".format(ibeta)
                )[1]
                self.spinorb = self.upfassignattr(
                    self.spinorb, attr[0], sobetakey, sobetainit, ibeta - 1
                )

    def upfreadfield(self, str, fieldname):
        attrregexp = (
            "([\s]+[\w]+=([\"][^><\"]*[\"]|[' '''' '][^><]*[' '''' ']))*[\s]*"
        )

        startstr = "<" + fieldname + attrregexp + ">"
        sIdxhead = []
        eIdxhead = []
        matchStr = re.finditer(startstr, str)
        if matchStr is not None:
            for it in matchStr:
                sIdxhead.append(it.span(0)[0])
                eIdxhead.append((it.span(0)[1]) - 1)

        endstr = "<\/" + fieldname + attrregexp + ">"
        sIdxtail = []
        eIdxtail = []
        matchStr = re.finditer(endstr, str)
        if matchStr is not None:
            for it in matchStr:
                sIdxtail.append(it.span(0)[0])
                eIdxtail.append((it.span(0)[1]) - 1)

        linestr = "<" + fieldname + attrregexp + "\/>"
        sIdxline = []
        eIdxline = []
        matchStr = re.finditer(linestr, str)
        if matchStr is not None:
            for it in matchStr:
                sIdxline.append(it.span(0)[0])
                eIdxline.append((it.span(0)[1]) - 1)

        if (not eIdxhead) and (not sIdxtail) and (not sIdxline):
            return [], []

        sIdx = [sIdxhead, sIdxline, sIdxline, sIdxtail]
        eIdx = [eIdxhead, eIdxline, eIdxline, eIdxtail]
        vIdx = [
            np.ones(len(sIdxhead)),
            np.ones(len(sIdxline)),
            -np.ones(len(sIdxline)),
            -np.ones(len(sIdxtail)),
        ]

        # 除去空列表
        sIdx = [x for x in sIdx if x != []]
        eIdx = [x for x in eIdx if x != []]
        vIdx = [x for x in vIdx if x.size != 0]

        # 转化为numpy中的array类型
        sIdx = np.array(sIdx)
        sIdx = sIdx.ravel()
        eIdx = np.array(eIdx)
        eIdx = eIdx.ravel()

        # 排序
        sort_Index = np.argsort(sIdx)
        eIdx = np.array([(eIdx[i]) for i in sort_Index])
        vIdx = [(vIdx[i]) for i in sort_Index]
        vIdx = np.cumsum(vIdx)
        vIdx = np.round(vIdx).astype(int)

        if vIdx[-1] != 0 or len([x for x in vIdx if x < 0]) > 0:
            print("Field " + fieldname + " does not paired.")

        vIdx = np.where(vIdx == 0)
        it = len(vIdx)
        fieldstr = []
        attr = []
        for i in range(it):
            if it == 1:
                ithead = 0
            else:
                ithead = vIdx[it - 1] + 1
            ittail = vIdx[0][it - 1]

            if sIdx[ithead] == sIdx[ittail]:
                fieldstr.append("")
                attr.append(
                    self.upfreadattr(
                        str[
                            sIdx[ithead]
                            + len(fieldname)
                            + 1 : eIdx[ithead]
                            - 1
                        ]
                    )
                )
            else:
                fieldstr.append(str[eIdx[ithead] + 1 : sIdx[ittail]])
                attr.append(
                    self.upfreadattr(
                        str[sIdx[ithead] + len(fieldname) + 1 : eIdx[ithead]]
                    )
                )

        return fieldstr, attr

    def upfreadattr(self, str):
        if str == "":
            attr = []
            return attr
        attrregexp = '[\w]+="[^><"]*"'
        Cstr = []
        matchobj = re.finditer(attrregexp, str)
        if matchobj is not None:
            for it in matchobj:
                Cstr.append(str[it.span(0)[0] : it.span(0)[1]])
        keyset = []
        valueset = []
        it = 1
        for s in Cstr:
            tmpstr = s.split('"')
            if len(tmpstr) != 3:
                raise Exception("The attribution list is not valid.")
            matchobj = re.search("[\w]+", tmpstr[0])
            keyset.append(tmpstr[0][matchobj.span(0)[0] : matchobj.span(0)[1]])
            valueset.append(tmpstr[1])
        attr = [keyset, valueset]

        return attr

    def upfassignattr(self, obj, attr, keys, inits, idx=None):
        if idx == None:
            for i in range(len(keys)):
                obj[keys[i]] = self.mapvalue(attr, keys[i], inits[i])
        else:
            for i in range(len(keys)):
                if isinstance(inits[i], str):
                    obj[keys[i]].append(self.mapvalue(attr, keys[i], inits[i]))
                else:
                    obj[keys[i]][0][idx] = self.mapvalue(
                        attr, keys[i], inits[i]
                    )

        return obj

    def upfreadtable(self, str, n=None, m=None):
        table = []
        if str != "":
            if n == None and m == None:
                table = np.matrix(str).transpose()
            elif n != None and m != None:
                table = np.matrix(str).transpose()
                table = table.reshape((n, m), order="F")

        return table

    def upfinitattrtable(self, obj, keys, inits, nsize):
        if isinstance(nsize, int):
            nsize = np.matlib.repmat(nsize, 1, len(inits))
        for i in range(len(keys)):
            if isinstance(inits[i], str):
                obj[keys[i]] = []
            else:
                nsize = nsize.astype(int)
                obj[keys[i]] = np.zeros([1, nsize[0][i]])

        return obj

    def mapvalue(self, m, k, dv):
        val = dv
        if m != []:
            for it in range(len(m[0])):
                if m[0][it] == k:
                    val = self.str2type(m[1][it], dv)

        return val

    def str2type(self, s, t):
        if isinstance(t, bool):
            if s == "T" or s == "t" or s == "True" or s == "true":
                val = 1
            elif s == "F" or s == "f" or s == "False" or s == "false":
                val = 0
        elif isinstance(t, float) or t == None:
            val = float(s)
            if val.is_integer():
                val = int(val)
        elif isinstance(t, str):
            val = s
        else:
            raise Exception("Invalid input type for str2type")

        return val

    def psp8read(self, ppfile):
        pass
