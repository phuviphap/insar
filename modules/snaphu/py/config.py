"""
SNAPHU Configuration Module

This module contains all the configuration parameters, constants, and data structures
that were defined in the original C header file snaphu.h
"""

import os
from dataclasses import dataclass
from typing import List, Optional, Tuple

import numpy as np

# Constants from original snaphu.h
PROGRAMNAME = "snaphu"
VERSION = "2.0.7"
BUGREPORTEMAIL = "snaphu@gmail.com"

# Mathematical constants
PI = 3.14159265358979323846
TWOPI = 6.28318530717958647692
SQRTHALF = 0.70710678118654752440

# String length limits
MAXSTRLEN = 512
MAXTMPSTRLEN = 1024
MAXLINELEN = 2048

# Boolean constants
TRUE = 1
FALSE = 0

# Numerical limits
LARGESHORT = 32000
LARGEINT = 2000000000
LARGEFLOAT = 1.0e35
VERYFAR = LARGEINT

# Special values
GROUNDROW = -2
GROUNDCOL = -2
BOUNDARYROW = -4
BOUNDARYCOL = -4
MAXGROUPBASE = LARGEINT
ONTREE = -1
INBUCKET = -2
NOTINBUCKET = -3
PRUNED = -4
MASKED = -5
BOUNDARYPTR = -6
BOUNDARYCANDIDATE = -7
BOUNDARYLEVEL = LARGEINT
INTERIORLEVEL = BOUNDARYLEVEL - 1

# Algorithm parameters
MINBOUNDARYSIZE = 100
POSINCR = 0
NEGINCR = 1
NOCOSTSHELF = -LARGESHORT
MINSCALARCOST = 1
INITARRSIZE = 500
NEWNODEBAGSTEP = 500
CANDIDATEBAGSTEP = 500
NEGBUCKETFRACTION = 1.0
POSBUCKETFRACTION = 1.0
CLIPFACTOR = 0.6666666667

# Cost modes
TOPO = 1
DEFO = 2
SMOOTH = 3

# Initialization methods
MSTINIT = 1
MCFINIT = 2
IRLSINIT = 3

# File formats
COMPLEX_DATA = 1
FLOAT_DATA = 2
ALT_LINE_DATA = 3
ALT_SAMPLE_DATA = 4

# Default file names
DEF_OUTFILE = "snaphu.out"
DEF_SYSCONFFILE = ""
DEF_WEIGHTFILE = ""
DEF_AMPFILE = ""
DEF_AMPFILE2 = ""
DEF_MAGFILE = ""
DEF_CORRFILE = ""
DEF_ESTFILE = ""
DEF_COSTINFILE = ""
DEF_BYTEMASKFILE = ""
DEF_DOTILEMASKFILE = ""
DEF_INITFILE = ""
DEF_FLOWFILE = ""
DEF_EIFILE = ""
DEF_ROWCOSTFILE = ""
DEF_COLCOSTFILE = ""
DEF_MSTROWCOSTFILE = ""
DEF_MSTCOLCOSTFILE = ""
DEF_MSTCOSTSFILE = ""
DEF_CORRDUMPFILE = ""
DEF_RAWCORRDUMPFILE = ""
DEF_CONNCOMPFILE = ""
DEF_COSTOUTFILE = ""
DEF_LOGFILE = ""

# Dump file names
DUMP_INITFILE = "snaphu.init"
DUMP_FLOWFILE = "snaphu.flow"
DUMP_EIFILE = "snaphu.ei"
DUMP_ROWCOSTFILE = "snaphu.rowcost"
DUMP_COLCOSTFILE = "snaphu.colcost"
DUMP_MSTROWCOSTFILE = "snaphu.mstrowcost"
DUMP_MSTCOLCOSTFILE = "snaphu.mstcolcost"
DUMP_MSTCOSTSFILE = "snaphu.mstcosts"
DUMP_CORRDUMPFILE = "snaphu.corr"
DUMP_RAWCORRDUMPFILE = "snaphu.rawcorr"
INCRCOSTFILEPOS = "snaphu.incrcostpos"
INCRCOSTFILENEG = "snaphu.incrcostneg"

# Algorithm parameters
MAXITERATION = 5000
PROBCOSTP = -99.999
MAXRES = 127
MINRES = -128

# Additional constants from original header
# C standard library equivalents
SHRT_MIN = -32768
SHRT_MAX = 32767
SCHAR_MIN = -128
SCHAR_MAX = 127
NEGSHORTRANGE = SHRT_MIN
POSSHORTRANGE = SHRT_MAX
NULLFILE = "/dev/null"
DEF_ERRORSTREAM = "stderr"
DEF_OUTPUTSTREAM = "stdout"
DEF_VERBOSESTREAM = None
DEF_COUNTERSTREAM = None
DEF_INITONLY = FALSE
DEF_INITMETHOD = MSTINIT
DEF_UNWRAPPED = FALSE
DEF_REGROWCONNCOMPS = FALSE
DEF_EVAL = FALSE
DEF_WEIGHT = 1
DEF_COSTMODE = TOPO
DEF_VERBOSE = FALSE
DEF_AMPLITUDE = TRUE
AUTOCALCSTATMAX = 0
MAXNSHORTCYCLE = 8192
USEMAXCYCLEFRACTION = -123
TILEINITFILEFORMAT = ALT_LINE_DATA
TILEINITFILEROOT = "snaphu_tileinit_"
ABNORMAL_EXIT = 1
NORMAL_EXIT = 0
DUMP_PATH = "/tmp/"
NARMS = 8
ARMLEN = 5
KEDGE = 5
ARCUBOUND = 200
BIGGESTDZRHOMAX = 10000.0
SECONDSPERPIXEL = 0.000001
MAXTHREADS = 64
TMPTILEDIRROOT = "snaphu_tiles_"
TILEDIRMODE = 511
TMPTILEROOT = "tmptile_"
TMPTILECOSTSUFFIX = "cost_"
TMPTILEOUTFORMAT = ALT_LINE_DATA
REGIONSUFFIX = "_regions"
LOGFILEROOT = "tmptilelog_"
RIGHT = 1
DOWN = 2
LEFT = 3
UP = 4
TILEDPSICOLFACTOR = 0.8
TILEOVRLPWARNTHRESH = 400
ZEROCOSTARC = -LARGEINT
PINGPONG = 2
SINGLEANTTRANSMIT = 1
NOSTATCOSTS = 0
CONNCOMPMEMINCR = 1024
NSOURCELISTMEMINCR = 1024
NLISTMEMINCR = 1024

# SAR and geometry parameter defaults
DEF_ORBITRADIUS = 7153000.0
DEF_ALTITUDE = 0.0
DEF_EARTHRADIUS = 6378000.0
DEF_BASELINE = 150.0
DEF_BASELINEANGLE = 1.25 * PI
DEF_BPERP = 0
DEF_TRANSMITMODE = 2  # PINGPONG
DEF_NLOOKSRANGE = 1
DEF_NLOOKSAZ = 5
DEF_NLOOKSOTHER = 1
DEF_NCORRLOOKS = 23.8
DEF_NCORRLOOKSRANGE = 3
DEF_NCORRLOOKSAZ = 15
DEF_NEARRANGE = 831000.0
DEF_DR = 8.0
DEF_DA = 20.0
DEF_RANGERES = 10.0
DEF_AZRES = 6.0
DEF_LAMBDA = 0.0565647

# Scattering model defaults
DEF_KDS = 0.02
DEF_SPECULAREXP = 8.0
DEF_DZRCRITFACTOR = 2.0
DEF_SHADOW = FALSE
DEF_DZEIMIN = -4.0
DEF_LAYWIDTH = 16
DEF_LAYMINEI = 1.25
DEF_SLOPERATIOFACTOR = 1.18
DEF_SIGSQEI = 100.0

# Decorrelation model parameters
DEF_DRHO = 0.005
DEF_RHOSCONST1 = 1.3
DEF_RHOSCONST2 = 0.14
DEF_CSTD1 = 0.4
DEF_CSTD2 = 0.35
DEF_CSTD3 = 0.06
DEF_DEFAULTCORR = 0.01
DEF_RHOMINFACTOR = 1.3

# PDF model parameters
DEF_DZLAYPEAK = -2.0
DEF_AZDZFACTOR = 0.99
DEF_DZEIFACTOR = 4.0
DEF_DZEIWEIGHT = 0.5
DEF_DZLAYFACTOR = 1.0
DEF_LAYCONST = 0.9
DEF_LAYFALLOFFCONST = 2.0
DEF_SIGSQSHORTMIN = 1
DEF_SIGSQLAYFACTOR = 0.1

# Deformation mode parameters
DEF_DEFOAZDZFACTOR = 1.0
DEF_DEFOTHRESHFACTOR = 1.2
DEF_DEFOMAX = 1.2
DEF_SIGSQCORR = 0.05
DEF_DEFOLAYCONST = 0.9

# Algorithm parameters
DEF_FLIPPHASESIGN = FALSE
DEF_ONETILEREOPT = FALSE
DEF_RMTILEINIT = TRUE
DEF_MAXFLOW = 4
DEF_KROWEI = 65
DEF_KCOLEI = 257
DEF_KPARDPSI = 7
DEF_KPERPDPSI = 7
DEF_THRESHOLD = 0.001
DEF_INITDZR = 2048.0
DEF_INITDZSTEP = 100.0
DEF_MAXCOST = 1000.0
DEF_COSTSCALE = 100.0
DEF_COSTSCALEAMBIGHT = 80.0
DEF_DNOMINCANGLE = 0.01
DEF_SRCROW = -1
DEF_SRCCOL = -1
DEF_P = PROBCOSTP
DEF_BIDIRLPN = TRUE
DEF_NSHORTCYCLE = 200
DEF_MAXNEWNODECONST = 0.0008
DEF_MAXCYCLEFRACTION = 0.00001
DEF_NCONNNODEMIN = 0
DEF_MAXNFLOWCYCLES = -123  # USEMAXCYCLEFRACTION
DEF_INITMAXFLOW = 9999
INITMAXCOSTINCR = 200
NOSTATINITMAXFLOW = 15
DEF_ARCMAXFLOWCONST = 3
DEF_DUMPALL = FALSE
DEF_CS2SCALEFACTOR = 8
DEF_NMAJORPRUNE = LARGEINT
DEF_PRUNECOSTTHRESH = LARGEINT
DEF_EDGEMASKTOP = 0
DEF_EDGEMASKBOT = 0
DEF_EDGEMASKLEFT = 0
DEF_EDGEMASKRIGHT = 0

# Default tile parameters
DEF_NTILEROW = 1
DEF_NTILECOL = 1
DEF_ROWOVRLP = 0
DEF_COLOVRLP = 0
DEF_PIECEFIRSTROW = 1
DEF_PIECEFIRSTCOL = 1
DEF_PIECENROW = 0
DEF_PIECENCOL = 0
DEF_TILECOSTTHRESH = 500
DEF_MINREGIONSIZE = 100
DEF_NTHREADS = 1
DEF_SCNDRYARCFLOWMAX = 8
DEF_TILEEDGEWEIGHT = 2.5
DEF_TILEDIR = ""
DEF_ASSEMBLEONLY = FALSE
DEF_RMTMPTILE = TRUE

# Connected component parameters
DEF_MINCONNCOMPFRAC = 0.01
DEF_CONNCOMPTHRESH = 300
DEF_MAXNCOMPS = 32
CONNCOMPOUTTYPEUCHAR = 1
CONNCOMPOUTTYPEUINT = 4
DEF_CONNCOMPOUTTYPE = CONNCOMPOUTTYPEUCHAR

# Default file formats
DEF_INFILEFORMAT = COMPLEX_DATA
DEF_UNWRAPPEDINFILEFORMAT = ALT_LINE_DATA
DEF_MAGFILEFORMAT = FLOAT_DATA
DEF_OUTFILEFORMAT = ALT_LINE_DATA
DEF_CORRFILEFORMAT = ALT_LINE_DATA
DEF_ESTFILEFORMAT = ALT_LINE_DATA
DEF_AMPFILEFORMAT = ALT_SAMPLE_DATA

# Total cost initialization
INITTOTALCOST = LARGEFLOAT


@dataclass
class SNAPHUConfig:
    """Configuration class for SNAPHU parameters"""
    
    # SAR and geometry parameters
    orbitradius: float = DEF_ORBITRADIUS
    altitude: float = DEF_ALTITUDE
    earthradius: float = DEF_EARTHRADIUS
    bperp: float = DEF_BPERP
    transmitmode: int = DEF_TRANSMITMODE
    baseline: float = DEF_BASELINE
    baselineangle: float = DEF_BASELINEANGLE
    nlooksrange: int = DEF_NLOOKSRANGE
    nlooksaz: int = DEF_NLOOKSAZ
    nlooksother: int = DEF_NLOOKSOTHER
    ncorrlooks: float = DEF_NCORRLOOKS
    ncorrlooksrange: int = DEF_NCORRLOOKSRANGE
    ncorrlooksaz: int = DEF_NCORRLOOKSAZ
    nearrange: float = DEF_NEARRANGE
    dr: float = DEF_DR
    da: float = DEF_DA
    rangeres: float = DEF_RANGERES
    azres: float = DEF_AZRES
    lambda_: float = DEF_LAMBDA
    
    # Scattering model parameters
    kds: float = DEF_KDS
    specularexp: float = DEF_SPECULAREXP
    dzrcritfactor: float = DEF_DZRCRITFACTOR
    shadow: bool = DEF_SHADOW
    dzeimin: float = DEF_DZEIMIN
    laywidth: int = DEF_LAYWIDTH
    layminei: float = DEF_LAYMINEI
    sloperatiofactor: float = DEF_SLOPERATIOFACTOR
    sigsqei: float = DEF_SIGSQEI
    
    # Decorrelation model parameters
    drho: float = DEF_DRHO
    rhosconst1: float = DEF_RHOSCONST1
    rhosconst2: float = DEF_RHOSCONST2
    cstd1: float = DEF_CSTD1
    cstd2: float = DEF_CSTD2
    cstd3: float = DEF_CSTD3
    defaultcorr: float = DEF_DEFAULTCORR
    rhominfactor: float = DEF_RHOMINFACTOR
    
    # PDF model parameters
    dzlaypeak: float = DEF_DZLAYPEAK
    azdzfactor: float = DEF_AZDZFACTOR
    dzeifactor: float = DEF_DZEIFACTOR
    dzeiweight: float = DEF_DZEIWEIGHT
    dzlayfactor: float = DEF_DZLAYFACTOR
    layconst: float = DEF_LAYCONST
    layfalloffconst: float = DEF_LAYFALLOFFCONST
    sigsqshortmin: int = DEF_SIGSQSHORTMIN
    sigsqlayfactor: float = DEF_SIGSQLAYFACTOR
    
    # Deformation mode parameters
    defoazdzfactor: float = DEF_DEFOAZDZFACTOR
    defothreshfactor: float = DEF_DEFOTHRESHFACTOR
    defomax: float = DEF_DEFOMAX
    sigsqcorr: float = DEF_SIGSQCORR
    defolayconst: float = DEF_DEFOLAYCONST
    
    # Algorithm parameters
    eval: bool = DEF_EVAL
    unwrapped: bool = DEF_UNWRAPPED
    regrowconncomps: bool = DEF_REGROWCONNCOMPS
    initonly: bool = DEF_INITONLY
    initmethod: int = MSTINIT
    costmode: int = TOPO
    dumpall: bool = DEF_DUMPALL
    verbose: bool = DEF_VERBOSE
    amplitude: bool = DEF_AMPLITUDE
    havemagnitude: bool = False
    weight: int = DEF_WEIGHT
    flipphasesign: bool = DEF_FLIPPHASESIGN
    onetilereopt: bool = DEF_ONETILEREOPT
    rmtileinit: bool = DEF_RMTILEINIT
    initmaxflow: int = DEF_INITMAXFLOW
    arcmaxflowconst: int = DEF_ARCMAXFLOWCONST
    maxflow: int = DEF_MAXFLOW
    krowei: int = DEF_KROWEI
    kcolei: int = DEF_KCOLEI
    kpardpsi: int = DEF_KPARDPSI
    kperpdpsi: int = DEF_KPERPDPSI
    threshold: float = DEF_THRESHOLD
    initdzr: float = DEF_INITDZR
    initdzstep: float = DEF_INITDZSTEP
    maxcost: float = DEF_MAXCOST
    costscale: float = DEF_COSTSCALE
    costscaleambight: float = DEF_COSTSCALEAMBIGHT
    dnomincangle: float = DEF_DNOMINCANGLE
    srcrow: int = DEF_SRCROW
    srccol: int = DEF_SRCCOL
    p: float = DEF_P
    bidirlpn: bool = DEF_BIDIRLPN
    nshortcycle: int = DEF_NSHORTCYCLE
    maxnewnodeconst: float = DEF_MAXNEWNODECONST
    maxnflowcycles: int = DEF_MAXNFLOWCYCLES
    maxcyclefraction: float = DEF_MAXCYCLEFRACTION
    nconnnodemin: int = DEF_NCONNNODEMIN
    cs2scalefactor: int = DEF_CS2SCALEFACTOR
    nmajorprune: int = DEF_NMAJORPRUNE
    prunecostthresh: int = DEF_PRUNECOSTTHRESH
    edgemasktop: int = DEF_EDGEMASKTOP
    edgemaskbot: int = DEF_EDGEMASKBOT
    edgemaskleft: int = DEF_EDGEMASKLEFT
    edgemaskright: int = DEF_EDGEMASKRIGHT
    parentpid: int = 0
    
    # Tiling parameters
    ntilerow: int = DEF_NTILEROW
    ntilecol: int = DEF_NTILECOL
    rowovrlp: int = DEF_ROWOVRLP
    colovrlp: int = DEF_COLOVRLP
    piecefirstrow: int = DEF_PIECEFIRSTROW
    piecefirstcol: int = DEF_PIECEFIRSTCOL
    piecenrow: int = DEF_PIECENROW
    piecencol: int = DEF_PIECENCOL
    tilecostthresh: int = DEF_TILECOSTTHRESH
    minregionsize: int = DEF_MINREGIONSIZE
    nthreads: int = DEF_NTHREADS
    scndryarcflowmax: int = DEF_SCNDRYARCFLOWMAX
    tileedgeweight: float = DEF_TILEEDGEWEIGHT
    assembleonly: bool = DEF_ASSEMBLEONLY
    rmtmptile: bool = DEF_RMTMPTILE
    tiledir: str = DEF_TILEDIR
    
    # Connected component parameters
    minconncompfrac: float = DEF_MINCONNCOMPFRAC
    conncompthresh: int = DEF_CONNCOMPTHRESH
    maxncomps: int = DEF_MAXNCOMPS
    conncompouttype: int = DEF_CONNCOMPOUTTYPE
    
    # File parameters
    infile: str = ""
    outfile: str = DEF_OUTFILE
    magfile: str = DEF_MAGFILE
    ampfile: str = DEF_AMPFILE
    ampfile2: str = DEF_AMPFILE2
    weightfile: str = DEF_WEIGHTFILE
    corrfile: str = DEF_CORRFILE
    estfile: str = DEF_ESTFILE
    costinfile: str = DEF_COSTINFILE
    bytemaskfile: str = DEF_BYTEMASKFILE
    dotilemaskfile: str = DEF_DOTILEMASKFILE
    initfile: str = DEF_INITFILE
    flowfile: str = DEF_FLOWFILE
    eifile: str = DEF_EIFILE
    rowcostfile: str = DEF_ROWCOSTFILE
    colcostfile: str = DEF_COLCOSTFILE
    mstrowcostfile: str = DEF_MSTROWCOSTFILE
    mstcolcostfile: str = DEF_MSTCOLCOSTFILE
    mstcostsfile: str = DEF_MSTCOSTSFILE
    corrdumpfile: str = DEF_CORRDUMPFILE
    rawcorrdumpfile: str = DEF_RAWCORRDUMPFILE
    conncompfile: str = DEF_CONNCOMPFILE
    costoutfile: str = DEF_COSTOUTFILE
    logfile: str = DEF_LOGFILE
    
    # File formats
    infileformat: int = DEF_INFILEFORMAT
    unwrappedinfileformat: int = DEF_UNWRAPPEDINFILEFORMAT
    magfileformat: int = DEF_MAGFILEFORMAT
    outfileformat: int = DEF_OUTFILEFORMAT
    corrfileformat: int = DEF_CORRFILEFORMAT
    weightfileformat: int = FLOAT_DATA
    ampfileformat: int = DEF_AMPFILEFORMAT
    estfileformat: int = DEF_ESTFILEFORMAT
    
    def __post_init__(self):
        """Validate configuration after initialization"""
        if self.costmode not in [TOPO, DEFO, SMOOTH]:
            raise ValueError(f"Invalid cost mode: {self.costmode}")
        
        if self.initmethod not in [MSTINIT, MCFINIT]:
            raise ValueError(f"Invalid init method: {self.initmethod}")
    
    @classmethod
    def from_file(cls, config_file: str) -> 'SNAPHUConfig':
        """Load configuration from file"""
        # TODO: Implement config file parsing
        return cls()
    
    def save_to_file(self, config_file: str):
        """Save configuration to file"""
        # TODO: Implement config file writing
        pass
