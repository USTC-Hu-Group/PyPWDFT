# -*- coding: utf-8 -*-
"""
Created on Sat Nov 11 15:49:13 2023

@author: Jun Gao
"""

import socket
import numpy as np
import time
from setksopt import Setksopt
from settings import kss
from src.util.tools import Hprint, n2c, c2n
from src.scf.scf import scf


class IPIDriver:
    """
    We provide an IPIDriver class that interfaces PyPWDFT and i-PI.
    
    The PyPWDFT performs electronic structure calculations
    and provides energy and atomic force.

    i-PI uses different path integral methods for atomic nucleus evolution,
    returning atomic coordinates and box size information.
    The underlying interaction uses socket communication based on TCP communication.

    Usage:
        IPIDriver(mol=mol, opt=options, ip='127.0.0.1', port=31415)

    When calling the IPIDriver class, the mol argument is required,
    and other arguments such as opt;ip;port;ifdetail;timeout are optional.

    The IPIDriver class contains the following fields.
        Field        Explaination
    ----------------------------------------------------------
        mol          Molecule class
        opt          Setksopt class
        ip           IPv4
        port         Port number
        ifdetail     The level of detail of the output information
        timeout      timeout parameter in socket communication

    """

    def __init__(self, **kwargs):
        """
        kwargs：

        Required:
            mol;

        optional:
            opt; ip; port; ifdetail; timeout
        """

        self.label = "IPIDriver"
        self.mol = None
        self.options = None
        self.ip = None
        self.port = None
        self.ifdetail = None
        self.timeout = None
        self.socket = None
        self.s_exit_break = True
        self.f_data = False
        self.f_init = False
        self.f_interaction = True

        # initializes structure arrays
        self.cell = np.zeros((3, 3), float)
        self.icell = np.zeros((3, 3), float)
        self.pos = np.zeros(0, float)

        # initializes return arrays
        self.pot = None
        self.force = np.zeros(0, float)
        self.vir = np.zeros((3, 3), float)
        self.extras = None

        self.setup(**kwargs)
        self.interaction()

    def setup(self, **kwargs):
        keys = kwargs.keys()

        if "mol" in keys:
            self.mol = kwargs["mol"]
            if self.mol.label not in ["Molecule", "Crystal"]:
                raise Exception(
                    "! Wrong input for IPIDriver.setup :: mol.label"
                )
        else:
            raise Exception("! Wrong input for IPIDriver.setup :: mol")

        if "opt" in keys:
            self.options = kwargs["opt"]
            if self.options.label != "Setksopt":
                raise Exception(
                    "! Wrong input for IPIDriver.setup :: opt.label"
                )
            self.options.force = 1
        else:
            self.options = Setksopt()
            self.options.force = 1

        if "ip" in keys:
            self.ip = kwargs["ip"]
        else:
            self.ip = "127.0.0.1"

        if "port" in keys:
            self.port = kwargs["port"]
        else:
            self.port = 31415

        if "ifdetail" in keys:
            self.ifdetail = kwargs["ifdetail"]
        else:
            if kss.DETAIL_LEVEL >= 2:
                self.ifdetail = 1
            else:
                self.ifdetail = 0

        if "timeout" in keys:
            self.timeout = kwargs["timeout"]
        else:
            self.timeout = 10

        """
            File descriptor creation for socket communication
        """
        # ipv4, which uses the streaming transmission protocol.
        # The streaming transmission uses tcp by default
        try:
            self.socket = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
            self.socket.settimeout(self.timeout)
        except:
            raise Exception("******  Socket Fail  ******")

        """
            Perform the connect step
        """
        # It is not necessary for the client to bind its own port
        # it is automatically bound when sending data
        try:
            self.socket.connect((self.ip, self.port))
            self.socket.settimeout(self.timeout)
        except socket.timeout:
            raise Exception("!!! Connection Timeout: Server not responding")
        except Exception as e:
            print("error message:", e)
            raise Exception("******  Connection Fail  ******")

    def recv_data(self, sock, data):
        """
        Fetches binary data from i-PI socket.
        """

        blen = data.itemsize * data.size
        buf = np.zeros(blen, np.byte)

        bpos = 0
        while bpos < blen:
            timeout = False
            try:
                bpart = 1
                bpart = sock.recv_into(buf[bpos:], blen - bpos)
            except socket.timeout:
                print(" @SOCKET:   Timeout in status recvall, trying again!")
                timeout = True
                pass
            if not timeout and bpart == 0:
                raise RuntimeError("Socket disconnected!")
            bpos += bpart
        if np.isscalar(data):
            return np.frombuffer(buf[0:blen], data.dtype)[0]
        else:
            return np.frombuffer(buf[0:blen], data.dtype).reshape(data.shape)

    def send_data(self, sock, data):
        """
        Sends binary data to i-PI socket.
        """

        if np.isscalar(data):
            data = np.array([data], data.dtype)
        buf = data.tobytes()
        sock.send(buf)

    def Message(self, mystr):
        """
        Returns a header of standard length 12
        """

        # convert to bytestream since we'll be sending this over a socket
        return str.ljust(str.upper(mystr), 12).encode()

    def interaction(self):
        """
        Main function
        """

        number = 0
        s_time = time.time()
        while self.s_exit_break:
            # Hprint(f"****** Start the {number}th interaction ******",1)
            # Hprint(f"i-PI Ion move step # {number}",1)
            if self.f_interaction:
                print("")
                print("")
                print("")
                print(f"_| i-PI Ion move step # {number} |_")
                if self.ifdetail:
                    Hprint("Interaction Information", 0)
                self.f_interaction = False
                number += 1
            self.parse()
            # Hprint(f"****** The {number}th interaction with the i-PI server is complete ******",1)
            # number += 1

        e_time = time.time()
        Hprint(
            f"!!! Time for interation between PyPWDFT and i-PI is {e_time-s_time} s",
            1,
        )

    def parse(self):
        """
        Reply the request from server.
        """

        # Receives header characters from the server
        try:
            self.socket.settimeout(self.timeout)
            header = self.socket.recv(12)
            header0 = header.decode().strip()
        except socket.timeout:
            raise Exception("!!! Connection Timeout: Server not responding")
        except Exception as e:
            print("error message:", e)
            raise Exception("******  Parse::recv Fail  ******")
        self.socket.settimeout(None)

        if len(header0) > 0:
            # if self.ifdetail:
            # print("***************")
            if self.ifdetail:
                Hprint(f"! i-PI : {header}", 1)
            # print("***************")

            if header == self.Message("STATUS"):
                self.status()
            elif header == self.Message("INIT"):
                self.init()
            elif header == self.Message("POSDATA"):
                self.posdata()
            elif header == self.Message("GETFORCE"):
                self.getforce()
            elif header == self.Message("EXIT"):
                self.s_exit()
        else:
            self.s_exit_break = False

    def status(self):
        """
        Responds to a status request
        """

        if not self.f_init:
            self.socket.sendall(self.Message("NEEDINIT"))
            if self.ifdetail:
                print("! PyPWDFT : Sent NeedInit")
        elif self.f_data:
            self.socket.sendall(self.Message("HAVEDATA"))
            if self.ifdetail:
                print("! PyPWDFT : Send HaveData")
        else:
            self.socket.sendall(self.Message("READY"))
            if self.ifdetail:
                print("! PyPWDFT : Sent Ready")

    def init(self):
        """
        Deal with message from INIT motion
        """

        bead_index = self.recv_data(self.socket, np.int32())
        initlen = self.recv_data(self.socket, np.int32())
        initstr = self.recv_data(self.socket, np.chararray(initlen))

        if self.ifdetail:
            # print("")
            print(f"! PyPWDFT : bead index = {bead_index}")
            print(f"! PyPWDFT : initstr = {initstr}")

        self.f_init = True

    def posdata(self):
        """
        Receives structural information
        """

        # receives supercell [bohr]
        self.cell = self.recv_data(self.socket, self.cell)

        # receives inverse matrix of supercell
        self.icell = self.recv_data(self.socket, self.icell)

        # receives natom
        self.natom = self.recv_data(self.socket, np.int32())

        # receives pos [bohr]
        if len(self.pos) == 0:
            # shapes up the position array
            # self.pos.resize((self.natom, 3))
            # self.force.resize((self.natom, 3))
            self.pos = np.resize(self.pos, (self.natom, 3))
            self.force = np.resize(self.force, (self.natom, 3))
        else:
            if len(self.pos) != self.natom:
                raise RuntimeError(
                    f"Atom number changed during i-PI run :: \
                                   len(pos) = {len(self.pos)}; natom = {self.natom}"
                )
        self.pos = self.recv_data(self.socket, self.pos)

        # information output
        if self.ifdetail:
            Hprint("! PyPWDFT : Print cell array [bohr] form i-PI ...", 1)
            print(self.cell)

            Hprint("! PyPWDFT : Print icell array form i-PI ...", 1)
            print(self.icell)

            Hprint("! PyPWDFT : Print natom form i-PI ...", 1)
            print("natom =", self.natom)

            Hprint("! PyPWDFT : Print atomic absolute coordinate [bohr] form i-PI ...", 1)
            print(self.pos)

        self.pypwdft_calc()

        self.f_data = True

    def getforce(self):
        """
        Reply calculation result
        """

        self.socket.sendall(self.Message("FORCEREADY"))

        if self.ifdetail:
            print("! PyPWDFT : Send ForceReady")

        # sanity check in the returned values
        # (catches bugs and inconsistencies in the implementation)
        if (
            not isinstance(self.force, np.ndarray)
            and self.force.dtype == np.float64
        ):
            raise ValueError(
                "driver returned forces with the wrong type: we need a "
                "numpy.ndarray containing 64-bit floating points values"
            )

        if (
            not isinstance(self.vir, np.ndarray)
            and self.vir.dtype == np.float64
        ):
            raise ValueError(
                "driver returned virial with the wrong type: we need a "
                "numpy.ndarray containing 64-bit floating points values"
            )

        if (
            self.force.shape[0] * self.force.shape[1]
            != self.pos.shape[0] * self.pos.shape[1]
        ):
            raise ValueError(
                "driver returned forces with the wrong size: number of "
                "atoms and dimensions must match positions"
            )

        if self.vir.shape[0] * self.vir.shape[0] != 9:
            raise ValueError(
                "driver returned a virial tensor which does not have 9 components"
            )

        # send energy
        self.send_data(self.socket, np.float64(self.pot))

        # send natom
        self.send_data(self.socket, np.int32(self.natom))

        # send force
        self.send_data(self.socket, self.force)

        # send vir
        self.send_data(self.socket, self.vir)

        # send extras
        # print(self.extras)
        self.send_data(self.socket, np.int32(len(self.extras)))
        self.socket.sendall(self.extras.encode("utf-8"))

        self.f_data = False
        self.f_interaction = True

    def s_exit(self):
        """
        Exit socket
        """

        print("! PyPWDFT : Received exit message from i-PI. Bye bye!")
        self.socket.close()
        self.s_exit_break = False

    def pypwdft_calc(self):
        """
        Caculate energy,force,vir
        """

        # check supercell
        C = np.diag(self.cell)
        for i in range(3):
            if self.mol.supercell[i][i] != C[i]:
                raise Exception(
                    f"!!! the cell is wrong between PyPWDFT and i-PI :: \
                                PyPWDFT.cell[{i}]={self.mol.supercell[i][i]}; i-PI.cell[{i}]={C[i]}"
                )

        # Update atomic coordinates
        if kss.ISCUPY:
            self.mol.xyzlist = n2c(self.pos)
        else:
            self.mol.xyzlist = self.pos

        # Wait for PyPWDFT to complete the calculation...
        mol, H, X, info = scf(self.mol, self.options)
        self.options.rho0 = H.rho
        self.options.X0 = X

        if kss.ISCUPY:
            self.pot = c2n(info.Etot)
            self.force = c2n(info.Force)
        else:
            self.pot = info.Etot
            self.force = info.Force

        self.vir = self.vir
        self.conofextra(info)

    def conofextra(self, info):
        """
        The computed additional information by PyPWDFT is passed to the i-PI
        """

        if self.extras is None:
            self.extras = "No additional information"
