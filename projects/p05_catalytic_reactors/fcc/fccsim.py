"""Project 9, phase 1: reactor-regenerator section of the open FCC model, in Python.

Port of FCC.m, PFR.m, zposition.m and zcyc.m of Santander, Kuppuraj, Harrison and Baldea,
Comput. Chem. Eng. 164 (2022) 107900 (https://github.com/Baldea-Group/FCC-Fractionator), which follows
McFarlane et al. (Model IV). Variable names follow the Matlab source. Units are those of the source
(lb, s, degF, psia). The fractionator is not ported (see PROGRAM.md, phase 1).
"""
import numpy as np
from numba import njit
from scipy.integrate import solve_ivp

VERSION = "2026-11-18a"

X0 = np.array([1564.06758445685, 616, 24.0440758965397, 24.9000000145994, 40.0420669348231, 28.0000000041903, 3.16075658859897,
               35.0875282505755, 0.0101439627122109, 0.00250580481493606, 1249.99997383664, 9350.79072581430, 271210.435908199,
               246.810877809621, 98098.9991960623, 968.999859177516, 2.68045714195376, 30.4463683645626, 14.6380093682365,
               -24.2765676899209, -0.612986761842691, 0.611929610398922, -5641.47052429781, -30153150.1669079, -1879.52204006479,
               0.00468987379029097, 0.0481251434795964, 0.527273962836787, 0.357213788281919, 2.47339657486076, 1.41455228053760,
               2.70179775410060, 2.44381704476869, 0.631637205219422, 0.627951527686494, 457.718461235902, 6.31203102548586])
U0 = np.array([165, 0, 1, 0, 0, 0, 0.43126, 0, 0, 616, 24.9, 28, 1250, 98100, 969.0])
DIST0 = np.array([75.0, 25.0, 460.9, 0.9])
FLPG0, TCOND0 = 457.718467816417, 310.707095521277

MW = np.array([446.094358949534, 378.894679684485, 292.185529267655, 206.951432493898, 120.941794467086, 85.1347950005991,
               58.12, 44.1, 30.07, 16.04, 400.0])                    # p5, p4, p3, p2, p1, C5+, C4, C3, C2, C1, coke
A_PRE = np.array([685381.702376125, 16071.7417336359, 55910.6460564503, 5340.56954492411, 4261075.43228439, 3702886.86760602,
                  4314348.37218425, 4221817.31608134, 2594270.14855151, 3439792.76335786, 4298171.84154773, 4309482.15658185,
                  4188204.43659805, 4171507.14955002, 4268930.21102278, 4235978.25533608, 4035248.96093414, 4159694.61983738,
                  4016315.59411039, 4317309.36319068, 3998905.55010847, 3977645.15248325, 3946590.54946382, 4093321.37808001,
                  3768025.72738946, 3473846.21400886, 3710947.31883704, 4249525.78762700, 4168288.98051169, 4201041.80321129,
                  4198160.18799487, 4004640.42044027, 3732579.74974075, 3597877.86970591, 15009.5521341976, 6922.30720980437,
                  19041.3126135312, 488155.088910786, 2083212.12299930, 61865.7674159749, 4295780.23091937, 4264499.48678023,
                  4117346.09044240, 3854696.38239672, 4254615.63253292, 4099182.31561032, 4074269.75010443, 4034030.70015591,
                  4125807.31083366, 4151745.82149610])
E_ACT = np.array([82.8791270746213, 45.6320226868409, 61.1861084125379, 36.6372841257022, 88.1355579147187, 83.4702620995338,
                  93.4587040123872, 110.518807939558, 114.747751498962, 93.1736077915559, 100.154816005713, 99.4119449292334,
                  100.092458367997, 99.4111112794267, 99.6338215122641, 100.140463287950, 102.298311600346, 101.750324286216,
                  110.028728198801, 98.3105495562886, 99.6339220645355, 97.3374067932750, 110.484273942267, 101.009077284125,
                  108.879891812183, 131.360134407370, 121.413630063829, 100.849697879039, 100.675404066808, 101.928965649227,
                  101.270128345124, 106.053632596030, 108.460949734182, 118.240920291922, 68.1750414644057, 80.6231361510246,
                  69.3215293814854, 109.546981921518, 132.564043129576, 105.830211294964, 102.742794601642, 101.318881654179,
                  107.392472585985, 110.240875298551, 95.7276754466431, 108.735606818799, 111.689214350240, 106.288490074524,
                  120.231269015535, 97.8072408305545])


def _network():
    """(reactant, product) of each of the 50 reactions, in the order of the Matlab loops (0-based lumps)."""
    pairs = []
    for i in range(9):
        last = 11 if i < 5 else 10
        pairs += [(i, j) for j in range(i + 1, last)]
    return pairs


PAIRS = _network()
assert len(PAIRS) == 50


def k_matrix(k):
    """11 x 11 matrix of the lumped network: d a / d(...) = K a, with mass-conserving stoichiometry MW_i / MW_j."""
    K = np.zeros((11, 11))
    for (i, j), kk in zip(PAIRS, k):
        K[i, i] -= kk
        K[j, i] += MW[i] / MW[j] * kk
    return K


class Catalyst:
    """What a catalyst and a feed change in the riser. Defaults are the published model."""

    def __init__(self, activity=1.0, coke=1.0, gas=1.0, decay_beta=470.259556216469, decay_gamma=0.652185139926354, k_scale=None,
                 e_shift=None):
        self.activity, self.coke, self.gas = activity, coke, gas
        self.decay_beta, self.decay_gamma = decay_beta, decay_gamma
        self.k_scale = np.ones(50) if k_scale is None else np.asarray(k_scale, float)
        self.e_shift = np.zeros(50) if e_shift is None else np.asarray(e_shift, float)     # kJ/mol, no effect at 969 degF


DEFAULT = Catalyst()
T_REF = (969.0 - 32) * 5 / 9 + 273.15


def rate_constants(Tr, API, cat=DEFAULT):
    """The 50 rate constants at riser temperature Tr (degF) for a feed of gravity API and a catalyst."""
    T = (Tr - 32) * 5 / 9 + 273.15
    k = A_PRE * np.exp(-(E_ACT + cat.e_shift) / (8.314e-3 * T) + cat.e_shift / (8.314e-3 * T_REF)) * cat.k_scale * cat.activity
    k[4:9] = k[4:9] * (API / 25.0) ** 0.15 * cat.gas                 # reactions 5-9 of the source: heaviest lump to light gas
    k[9] = k[9] * (API / 25.0) ** (-0.15) * cat.coke                 # reaction 10: heaviest lump to coke
    return k


@njit(cache=True)
def _riser(K, a0, F3, F4, vris, Tr, Wris, Frgc, P4, decay_beta, decay_gamma):
    T = (Tr - 32) * 5 / 9 + 273.15
    tc = (Wris / Frgc) / 3600.0
    phi = 1.0 / (1.0 + decay_beta * tc ** decay_gamma)
    rsarea, Rgas = 9.6, 8.314e-5
    P = P4 / 14.5038
    epsilon = min(1.0, 0.332 + 0.06 * (vris / rsarea))
    densityc = 45 * (3.28084 ** 3 / 2.20462)
    c1 = ((vris - Frgc / 68) * (3600 / 3.28084 ** 3)) / (rsarea / 3.28084 ** 2)
    a, h = a0.copy(), 0.1
    for _ in range(10):
        ks = np.zeros((4, 11))
        for st in range(4):
            if st == 0: b = a
            elif st == 1: b = a + ks[0] / 2
            elif st == 2: b = a + ks[1] / 2
            else: b = a + ks[2]
            sm = b.sum()
            densityg = P / (Rgas * T * sm)
            Swh = (c1 * densityg * epsilon) / ((60 / 3.28084) * densityc)
            ks[st] = phi * (P / (Swh * Rgas * T)) * (1 / sm) * (K @ b) * h
        a = a + ks[0] / 6 + ks[1] / 3 + ks[2] / 3 + ks[3] / 6
    Ftotal = (F3 + F4) / 2.20462
    Vstripper = 60 * 15 * (1 / 3.28084) ** 3
    Mwave = 1 / a[:10].sum()
    beta = (Rgas * T * Ftotal) / (P * Vstripper * Mwave)
    return a, beta


def riser(a0, F3, F4, vris, API, Tr, Wris, Frgc, P4, cat=DEFAULT):
    """Riser as in PFR.m: ten fourth-order steps; returns the outlet (mol per kg gas, 11 lumps) and the
    time constant of the stripper (1/s)."""
    K = k_matrix(rate_constants(Tr, API, cat))
    return _riser(K, np.asarray(a0, float), F3, F4, vris, Tr, Wris, Frgc, P4, cat.decay_beta, cat.decay_gamma)


@njit(cache=True)
def _zcyc(zz, xp, Fair, FH, vs, rhocdl, Crgc, zbed, P6, epse, r1, r2, r3):
    Areg, dh1, dh2 = 590.0, 46368.0, 169080.0
    cpco2, cpc, cpco, cph2o, cpn2, cpo2 = 11.0, 0.31, 7.28, 8.62, 7.22, 7.62
    zc = 45.0
    Me = Areg * vs * rhocdl
    delz = 1.0 if zz < zc else 0.0
    cpz = 0.79 * cpn2 + xp[2] * cpco + xp[3] * cpco2 + xp[1] * cpo2 + (0.5 * cph2o * FH + delz * cpc * Me) / Fair
    k1 = r1 * 6.95470 * np.exp(19.88 - 34000.0 / (xp[0] + 459.6))
    k2 = r2 * 0.69148 * np.exp(15.06 - 25000.0 / (xp[0] + 459.6))
    k3 = r3 * 0.6412 * P6 * np.exp(25.55 - 45000.0 / (xp[0] + 459.6))
    rhob = 1.0 - epse
    if zz > zbed:
        rhob = (1.0 - epse) * np.exp(-1000.0 * Fair / Areg / vs / rhocdl * (zz - zbed))
    if zz > zc:
        rhob = 0.0
    d2 = (100.0 * (-0.5 * k1 - k2) * rhob * Crgc - k3 * xp[2]) * xp[1] / vs
    d3 = (100.0 * k1 * rhob * Crgc - 2 * k3 * xp[2]) * xp[1] / vs
    d4 = -(d2 + 0.5 * d3)
    d1 = 0.0 if zz <= zbed else (dh1 * d3 + dh2 * d4) / cpz
    return np.array([d1, d2, d3, d4])


@njit(cache=True)
def regenerator_profile(Treg, Fair, FH, vs, rhocdl, Crgc, zbed, P6, epse, r1=1.0, r2=1.0, r3=1.0):
    """zposition.m with zcyc.m: gas composition and temperature up the regenerator (Heun, step 0.5 ft)."""
    xz = np.array([Treg, (0.21 * Fair - 0.25 * FH) / Fair, 0.0, 0.0])
    cyc = xz.copy()
    tz, step = 0.0, 0.5
    while abs(tz - 49.5) > 1e-4:
        old = xz.copy()
        d1 = _zcyc(tz, xz, Fair, FH, vs, rhocdl, Crgc, zbed, P6, epse, r1, r2, r3)
        xz = old + step * d1
        d2 = _zcyc(tz + step, xz, Fair, FH, vs, rhocdl, Crgc, zbed, P6, epse, r1, r2, r3)
        xz = old + step * (d1 + d2) / 2.0
        if abs(tz - 45.0) > 1e-4:
            cyc = xz.copy()
        tz += step
    return cyc, xz                                                   # (Tcyc, o2cyc, cocyc, co2cyc), (.., xo2, xco, xco2)


def wet_gas(yfinal):
    """Molar flow of C4 and lighter leaving the reactor (mol/s), from the lump mass flows (lb/s)."""
    return float(np.sum(yfinal[6:10] / MW[6:10]) * 453.59)


def fcc(x, dist, u, Flpg=None, Tcondenser=TCOND0, cat=DEFAULT, lpg_factor=None, dPfrac=9.5, UAf=25.0, kca=40.0, regen=(1.0, 1.0, 1.0)):
    """Derivatives of the 37 states and the 52 outputs of FCC.m (cont >= 1, controllers active)."""
    Tatm, API, T1 = dist[0], dist[1], dist[2]
    APIn = 25.0
    taufb, DHfu, a1, a2, taufo, F5nom = 200.0, 1000.0 * (API / APIn) ** 0.5, 0.15, 200.0, 60.0, 34
    k13, k11, Pvru = 0.01, 1200.0212842935, 75.0
    vslip, taufil, hlift, sb, samin, kavg, etapla, Tdla, k9, Vdla, klift, k8 = 2.2, 40.0, 34.0, 5950.0, 5000.0, 1.39, 1.0, 225.0, 10.0, 200.0, 5.0, 5.0
    Tdca, k6, k7, Vcms, Vdca = 190.0, 250.0, 15.0, 200.0, 1000.0
    rgarea, sparea, cpCO2, cpair, cpc, cpCO, cpH2O, cpN2, cpO2 = 590.0, 7.0, 11.0, 7.08, 0.31, 7.28, 8.62, 7.22, 7.62
    k14, MI, Qe, zcyc, zsp, R, zlp, rhoprt, rhoc, Patm = 1.3464, 200000.0, 556.0, 45.0, 13.0, 10.73, 11.0, 68.0, 45.0, 14.7
    delH1, fof, hsp, Tair, delH2, delhH, Tf = 46368.0, 424, 20.0, 270.0, 169080.0, 60960.0, 459.6
    areaur, areaus, Astrp, Alp, Lur, Lus, Etap, Eloi, Estrp, Elift, furgc, fusc = 3.7, 5.2, 60.0, 8.73, 56.0, 56.0, 155.0, 124.5, 130.0, 134.0, 17.0, 47.0
    Mcpeff, Tbase, Tref, Tbasef, dTstrp, Hcoke, cpsv = 10000.0, 1100.0, 999.0, 700.0, 35.0, 0.075, 0.80
    cpfv, cpfl, Qfr, Qsr = 0.81 * (API / APIn) ** (-0.1), 0.82 * (API / APIn) ** (-0.1), 309.0 * (API / APIn) ** (-0.15), 412.0
    rsarea, hris, rhov, k12 = 9.6, 60.0, 0.57, 0.5

    (T3, T2, P7, P5, P3, P6, rho, P2, Csc, Crgc, Treg, Wsp, Wreg, Rn, Wr, Tr, Fair, Pblp, P1,
     PreHeatE, MainFracE, RegenE, RegenTE, CatIE, ReacTE) = x[:25]
    GTotal, Fwg, Fcoke = x[25:35], x[35], x[36]
    P4 = P5 + dPfrac
    deltP = P6 - P4
    F3, F4, V12, V13, V14, V15, Vlift, V5, V16, SPPH, SPMF, SPRG, SPRGT, SPCI, SPRT = u
    V13, V14, Vlift = max(0.0, min(1.0, V13)), max(0.0, min(1.0, V14)), max(0.0, min(1.2, Vlift))
    V12 = 0.3 * V12 if V12 <= 0.5 else np.exp(-3.79424 * (1.0 - V12))
    V13 = 0.3 * V13 if V13 <= 0.5 else np.exp(-3.79424 * (1.0 - V13))
    sq = lambda v: np.sqrt(max(0.0, v))

    Tsc = Tr - dTstrp
    Prgb = P6 + Wreg / (144.0 * rgarea)
    # PC2, fractionator pressure
    ePC2 = -(SPMF - P5)
    V4 = min(95, max(5, 50 + 1500 * (ePC2 + MainFracE / 200)))
    FV11 = (k11 / 2) * (V4 / 50) ** 2 * sq(P5 - P7)
    FV12 = k12 * V5 * sq(P5 - Patm)
    FV13 = k13 * V16 * Pvru
    # TC3, regenerator temperature
    eTC3 = SPRGT - Treg
    p6 = min(152, max(8, 50 + 1.5 * (eTC3 + RegenTE / 800)))
    F7 = kca * (p6 / 50) * sq(P2 - Prgb)
    V6 = p6 * (100 / 160)
    FV7 = k7 * V13 * sq(P2 - Patm)
    F10 = k9 * V15 * sq(P3 - Prgb)
    # PC1, regenerator pressure
    ePC1 = -(SPRG - P6)
    V7 = min(95, max(10, 50 + 1500 * (ePC1 + RegenE / 200)))
    Fsg = 0.5 * (V7 / 50) * k14 * sq(P6 - Patm)
    rhog = 0.0933 * P6 / (Treg + Tf)
    F9 = klift * sq(P3 - Pblp)
    vs = ((Fsg + Fair) / 2.0) / (rhog * rgarea)
    epsf = 0.332 + 0.06 * vs
    rhocdn = rhoprt * (1.0 - epsf)
    rhocdl = -0.878 + 0.582 * vs
    zbed = min(zcyc, (2.85 + 0.8 * vs + (Wreg - rhocdl * rgarea * zcyc) / (rgarea * rhocdn)) / (1.0 - rhocdl / rhocdn))
    epse = min(1.0, max(epsf, epsf + (1.904 + 0.363 * vs - 0.048 * vs * vs) / zbed))
    # spent catalyst U-bend and LC1, catalyst inventory
    dPsc = 144.0 * (P4 - Pblp) + (Wr / Astrp + (Estrp - Elift) * rhoc)
    eLC1 = -(SPCI - Wr)
    V3 = min(95, max(5, 50 + 0.0001 * (eLC1 + CatIE / 1000)))
    vsc = (dPsc * areaus) / (Lus * fusc)
    Fsc = (V3 / 50) ** 2 * vsc * areaus * rhoc
    FH = Fsc * (Csc - Crgc) * Hcoke
    # preheat and TC1
    DTin, DTout = T3 - T1, T3 - T2
    Tlm = (DTin - DTout) / np.log(DTin / DTout)
    eTC1 = SPPH - T2
    p1 = min(80, max(20, 50 + 5 * (eTC1 + PreHeatE / 100)))
    F5 = (p1 / 50) * F5nom
    V1 = p1 * 1.1875
    Qloss = a1 * F5 * T3 - a2
    T2ss = T1 + UAf * Tlm / F3
    # wet gas compressor
    Crw = Pvru / P7
    Hwg = 6884936.03341729 * (Crw ** 2 - 1.0)
    Fsucwg = 106859.958742798 + sq(592504703729978 - 0.15 * Hwg ** 2)
    F11 = 2.636e-6 * Fsucwg * P7
    # lift air blower
    M = (kavg - 1.0) / kavg / etapla
    sa = samin + 1100.0 * Vlift
    Pbdla = ((max(0.0, P3) ** M - Patm ** M) * (sb / sa) ** 2 + Patm ** M) ** (1.0 / M)
    Fbsla = 8600.0 + sq(2.582e8 - 1.068e5 * Pbdla ** 2)
    F8 = 0.0451 * Patm * (Fbsla * sa / sb) / (Tatm + Tf)
    FV8 = k8 * V14 * sq(P3 - Patm)
    rhoag = 29.0 * P6 / R / (Tsc + Tf)
    vairl = F9 / Alp / rhoag
    vcatl = max(vairl - vslip, Fsc / Alp / rhoprt)
    # combustion air blower
    Pbca = 14.7 * P2 / P1
    Fsucca = 45000.0 + sq(1.5813e9 - 1.2491e6 * Pbca ** 2)
    F6 = 0.045 * Fsucca * P1 / (Tatm + Tf)
    Fv6 = k6 * V12 * sq(Patm - P1)
    # regenerated catalyst U-bend and TC2, riser temperature
    eTC2 = SPRT - Tr
    V2 = min(95, max(5, 50 + 0.5 * (eTC2 + ReacTE / 200)))
    eta1 = Wsp / sparea + (Etap - Eloi) * rhoc
    eta2 = areaur / (Lur * furgc)
    eta3 = 144.0 * eta2 * (P6 - P4) + eta2 * eta1
    rho1 = rhov * rhoprt
    alpha1, alpha2 = areaur * rhoc * eta3, areaur * rhoc * eta2 * hris
    beta1 = rhoprt * (F3 + F4) + alpha2 * rho1 - alpha1 * rhov
    beta2 = (F3 + F4) * (alpha2 * rho1 - alpha1 * rhoprt)
    Frgc = (V2 / 50) ** 2 * (-beta1 + (beta1 ** 2 - 4 * rhov * beta2) ** 0.5) / 2.0 / rhov
    vris = (F3 + F4) / rhov + Frgc / rhoprt
    Wris = Frgc * rsarea * hris / vris
    a0p = np.r_[2.24167820089635, np.zeros(10)]
    ypfr, taoF = riser(a0p, F3, F4, vris, API, Tr, Wris, Frgc, P4, cat)
    dG = taoF * (ypfr[:10] - GTotal)
    yfinal = np.r_[GTotal, ypfr[10]] * MW * (F3 + F4) / 2.20462 / 453.592          # lb/s of each lump
    Fcokei = yfinal[10]
    Fwgi = Flpg if Flpg is not None else lpg_factor * wet_gas(yfinal)
    # regenerator
    cyc, top = regenerator_profile(Treg, Fair, FH, vs, rhocdl, Crgc, zbed, P6, epse, regen[0], regen[1], regen[2])
    Tcyc, o2cyc, cocyc, co2cyc = cyc
    xo2, xco, xco2 = top[1], top[2], top[3]
    Qair = Fair * cpair * (Tair - Tbase)
    Qh = FH * delhH
    Qc = Fair * (cocyc * delH1 + co2cyc * delH2)
    Qsc = Fsc * cpc * (Tsc - Tbase)
    Qfg = (Fair * (o2cyc * cpO2 + cocyc * cpCO + co2cyc * cpCO2 + 0.79 * cpN2) + 0.5 * FH * cpH2O) * (Tcyc - Tbase)
    Qrgc = Frgc * cpc * (Treg - Tbase)
    Qin, Qout = Qair + Qh + Qc + Qsc, Qfg + Qrgc + Qe
    hspp = hsp - Wsp / rhoc / sparea
    Fsp = fof * sparea ** 0.5 * (zbed - zsp) - 4925.0 - 20.0 * (3.0 - min(3.0, hspp))
    splev = Wsp / (rhoc * sparea)
    Vregg = rgarea * zcyc - rgarea * zbed * (1.0 - epse)
    dn = Fair - Fsg
    dWc = (Fsc * Csc - FH) - (Fsp * Crgc + 12.0 * Fair * (cocyc + co2cyc))
    dTreg = (Qin - Qout) / ((Wreg + Wsp) * cpc + MI)
    # riser energy
    dHcrak = 172.7 + 3.0 * (Tr - Tref)
    Qrout = Frgc * cpc * (Tr - Tbase) + F4 * (cpsv * (Tr - Tref) + Qsr) + (F3 + F4) * dHcrak + F3 * (cpfv * (Tr - Tref) + Qfr)
    Qrin = Qrgc + F3 * cpfl * (T2 - Tbasef)
    dWr = Frgc - Fsc
    dTr = (Qrin - Qrout) / Mcpeff
    dCsc = (Frgc * Crgc + Fcoke - Fsc * Csc - Csc * dWr) / Wr
    dP5 = 0.833 * (Fwg - FV11 - FV12 + FV13)
    FlowCAB = ((F6 / 18.01528) * 10.731557 * (Tatm + 459.67) / P1) * 60
    FlowWGC = ((Fwg / 453.59) * 10.731557 * 560.96 / P7) * 60
    PCAB = (((Tatm + 459.67) / 0.9) * (14.7 / 491.67) * FlowCAB * 144 * (P2 / P1 - 1)) / 33000
    PWGC = (0.5 * (((Tcondenser - 273.15) * 1.8 + 491.67) / 0.9) * (14.7 / 491.67) * FlowWGC * 144 * (Crw ** 2 - 1.0)) / 33000
    ACAB = PCAB * 746 / (13800 * 0.9 * 1.1 * 1.73)
    AWGC = PWGC * 746 / (13200 * 0.9 * 0.98 * 1.73)

    d = np.zeros(37)
    d[0] = (F5 * DHfu - UAf * Tlm - Qloss) / taufb
    d[1] = (T2ss - T2) / taufo
    d[2] = 5.0 * (FV11 - F11)
    d[3] = dP5
    d[4] = (R * (Tdla + Tf) / 29.0 / Vdla) * (F8 - FV8 - F9 - F10)
    d[5] = R * (Rn * dTreg + (Treg + Tf) * dn) / Vregg
    d[6] = (Fsc / vcatl / Alp + rhoag - rho) / taufil
    d[7] = R * (Tdca + Tf) * (F6 - FV7 - F7) / 29.0 / Vdca
    d[8] = dCsc
    d[9] = (dWc - Crgc * (Fsc - Fsp)) / Wreg
    d[10] = dTreg
    d[11] = Fsp - Frgc
    d[12] = Fsc - Fsp
    d[13] = dn
    d[14] = dWr
    d[15] = dTr
    d[16] = -Fair + (F7 + F9 + F10) / 29.0
    d[17] = -Pblp + P6 + rho * hlift / 144.0 + (zbed - zlp) * rhocdn / 144.0
    d[18] = R * (Tatm + Tf) * (Fv6 - F6) / 29.0 / Vcms
    d[19:25] = [eTC1, ePC2, ePC1, eTC3, eLC1, eTC2]
    d[25:35] = dG
    d[35] = (Fwgi - Fwg) / 5
    d[36] = (Fcokei - Fcoke) / 5
    fac = xco * 28 + xco2 * 44 + xo2 * 32 + 22.12
    yp = np.array([P4, deltP, Fair * 29.0, P6, T3, T2, Tr, Treg, splev, Tcyc, Tcyc - Treg, xco * 28 * 1e6 / fac, xo2 * Fair * 100 / Fsg,
                   Csc, Crgc, Fair, Wris, Wreg, Wsp, P5, V4, V6, V7, V3, V1, V2, T2, P5, P6, Tr, Treg, Wr, Frgc * 60, Fsc * 60, Fcoke * 60,
                   *yfinal[:10], yfinal.sum() - F3, ACAB, AWGC, F5 * 60, F7 * 60, Fsg * 60, FV11 * 60])
    return d, yp


YP = ["P4", "deltP", "Fair_lb", "P6", "T3", "T2", "Tr", "Treg", "splev", "Tcyc", "dTcyc", "CO_ppm", "O2_pct", "Csc", "Crgc", "Fair", "Wris",
      "Wreg", "Wsp", "P5", "V4", "V6", "V7", "V3", "V1", "V2", "T2b", "P5b", "P6b", "Trb", "Tregb", "Wr", "Frgc", "Fsc", "Fcoke",
      "p5", "p4", "p3", "p2", "p1", "C5", "C4", "C3", "C2", "C1", "MB", "ACAB", "AWGC", "F5", "F7", "Fsg", "FV11"]


# ----------------------------------------------------------------------- running the plant
def lpg_factor0():
    _, yp = fcc(X0, DIST0, U0, Flpg=FLPG0)
    return FLPG0 / wet_gas(np.r_[yp[35:45], 0.0])


def simulate(minutes, feed=None, tatm=None, t1=None, api=None, x0=None, u=None, cat=DEFAULT, every=1, **kw):
    """Run the plant for `minutes` with inputs held for one minute each (arrays of that length, or None for the
    nominal value). Returns the outputs at the end of every `every`-th minute and the final state."""
    lf = lpg_factor0()
    x = X0.copy() if x0 is None else np.asarray(x0, float).copy()
    u = U0.copy() if u is None else np.asarray(u, float).copy()
    out = []
    for m in range(minutes):
        uu, dd = u.copy(), DIST0.copy()
        if feed is not None: uu[0] = feed[m]
        if tatm is not None: dd[0] = tatm[m]
        if api is not None: dd[1] = api[m] if np.ndim(api) else api
        if t1 is not None: dd[2] = t1[m]
        sol = solve_ivp(lambda t, y: fcc(y, dd, uu, cat=cat, lpg_factor=lf, **kw)[0], (0, 60.0), x, method="BDF", rtol=1e-6, atol=1e-9)
        x = sol.y[:, -1]
        if (m + 1) % every == 0:
            out.append(np.r_[fcc(x, dd, uu, cat=cat, lpg_factor=lf, **kw)[1], x[18], x[7]])        # + P1, P2
    return np.array(out), x


DATA_COLS = ["time", "F3", "Tatm", "T1", "P4", "deltP", "P6", "Fair", "T3", "T2", "Tr", "Treg", "splev", "Tcyc", "dTcyc", "CO_ppm", "O2_pct",
             "P5", "V4", "V6", "V7", "V3", "V1", "V2", "Frgc", "Fsc", "ACAB", "AWGC", "F5", "F7", "Fsg", "FV11", "P1", "P2"]


def settle(hours=12.0, x0=None, dist=None, u=None, cat=DEFAULT, **kw):
    """Hold the inputs for `hours` and return the final state, the outputs and the largest remaining drift
    of a physical state (% of its value per minute)."""
    lf = lpg_factor0()
    x = X0.copy() if x0 is None else np.asarray(x0, float)
    dd = DIST0.copy() if dist is None else np.asarray(dist, float)
    uu = U0.copy() if u is None else np.asarray(u, float)
    sol = solve_ivp(lambda t, y: fcc(y, dd, uu, cat=cat, lpg_factor=lf, **kw)[0], (0, hours * 3600.0), x, method="BDF", rtol=1e-7, atol=1e-10)
    x = sol.y[:, -1]
    d, yp = fcc(x, dd, uu, cat=cat, lpg_factor=lf, **kw)
    phys = np.r_[np.arange(19), np.arange(25, 37)]
    return x, yp, float((100 * 60 * np.abs(d[phys]) / np.abs(x[phys])).max())


def yields(yp, feed):
    """Reactor-outlet yields, wt% of feed, grouped here by molecular weight of the lumps (the source separates the
    products in the fractionator, which is not ported): dry gas C1-C2, LPG C3-C4, gasoline (C5+ lump and the 121 g/mol
    lump), light cycle oil (207 g/mol), heavy (292, 379 g/mol and unconverted feed), coke."""
    y = dict(zip(YP, yp))
    g = {"dry_gas": y["C1"] + y["C2"], "lpg": y["C3"] + y["C4"], "gasoline": y["C5"] + y["p1"], "lco": y["p2"],
         "heavy": y["p3"] + y["p4"] + y["p5"], "coke": y["Fcoke"] / 60.0}
    g = {k: 100 * v / feed for k, v in g.items()}
    g["conversion"] = g["dry_gas"] + g["lpg"] + g["gasoline"] + g["coke"]
    return g
