"""Physics verification of pypolar with physverify.

Every reference value here is written from textbook optics (Hecht, Azzam & Bashara,
Goldstein), never computed with pypolar itself, except for the explicitly labelled
sibling-agreement and round-trip checks (numeric vs. symbolic, Jones vs. Mueller).

These checks run only locally, with ``make physverify``.
"""

import numpy as np
import pytest
from physverify import Check
from physverify.checks import run_check
from physverify.identities import check_agree, check_identity, check_roundtrip, check_unitary

from pypolar import ellipsometry, fresnel, jones, mueller, sym_fresnel, sym_jones, sym_mueller

ANGLES = np.linspace(-np.pi / 2, np.pi / 2, 13)
INCIDENCE = np.linspace(0, np.radians(89), 12)
REAL_INDICES = (1.33, 1.5, 2.4, 4.0)
COMPLEX_INDICES = (1.5 - 0.1j, 0.2 - 3.5j, 3.9 - 0.02j)


def _as_float(x):
    """Evaluate a sympy expression or matrix as a complex numpy array."""
    return np.array(np.asarray(x.evalf() if hasattr(x, "evalf") else x).tolist(), dtype=complex)


# --- Fresnel ---------------------------------------------------------------------------------


def _normal_incidence():
    cases = []
    for m in REAL_INDICES + COMPLEX_INDICES:
        R0 = abs((m - 1) / (m + 1)) ** 2
        cases += [(f"R_par m={m}", fresnel.R_par(m, 0), R0), (f"R_per m={m}", fresnel.R_per(m, 0), R0)]
        cases += [(f"R_unpol m={m}", fresnel.R_unpolarized(m, 0), R0)]
    return check_identity(cases, rtol=1e-12, atol=1e-15, what="normal incidence R = |(m-1)/(m+1)|^2")


def _energy_conservation():
    cases = []
    for m in REAL_INDICES:
        for th in INCIDENCE:
            cases.append((f"par m={m} th={th:.3f}", fresnel.R_par(m, th) + fresnel.T_par(m, th), 1.0))
            cases.append((f"per m={m} th={th:.3f}", fresnel.R_per(m, th) + fresnel.T_per(m, th), 1.0))
    # internal reflection below the critical angle
    m = 1 / 1.5
    for th in np.linspace(0, np.arcsin(m) * 0.99, 8):
        cases.append((f"internal par th={th:.3f}", fresnel.R_par(m, th) + fresnel.T_par(m, th), 1.0))
        cases.append((f"internal per th={th:.3f}", fresnel.R_per(m, th) + fresnel.T_per(m, th), 1.0))
    return check_identity(cases, rtol=1e-12, atol=1e-14, what="lossless interface R + T = 1")


def _brewster():
    cases = []
    for m in REAL_INDICES + (1 / 1.5,):
        thB = np.arctan(m)
        cases.append((f"theta_B m={m}", fresnel.brewster(m), thB))
        cases.append((f"R_par(theta_B) m={m}", fresnel.R_par(m, thB), 0.0))
    return check_identity(cases, rtol=1e-12, atol=1e-14, what="Brewster tan(theta_B) = m, R_par = 0")


def _total_internal_reflection():
    m = 1 / 1.5
    thc = np.arcsin(m)
    cases = [("theta_c", fresnel.critical(m), thc)]
    for th in np.linspace(thc * 1.001, np.radians(89), 6):
        cases.append((f"R_par th={th:.3f}", fresnel.R_par(m, th), 1.0))
        cases.append((f"R_per th={th:.3f}", fresnel.R_per(m, th), 1.0))
    return check_identity(cases, rtol=1e-12, atol=1e-14, what="sin(theta_c) = m, R = 1 beyond it")


def _fresnel_numeric_vs_symbolic():
    names = (
        "r_par_amplitude",
        "r_per_amplitude",
        "t_par_amplitude",
        "t_per_amplitude",
        "R_par",
        "R_per",
        "T_par",
        "T_per",
    )
    cases = []
    for name in names:
        for m in REAL_INDICES:
            for th in INCIDENCE[::3]:
                num = getattr(fresnel, name)(m, th)
                sym = complex(getattr(sym_fresnel, name)(m, th).evalf())
                cases.append((f"{name} m={m} th={th:.3f}", num, sym))
    return check_identity(cases, rtol=1e-10, atol=1e-14, what="fresnel agrees with sym_fresnel")


# --- Jones calculus ---------------------------------------------------------------------------


def _malus_jones():
    E = jones.field_linear(0)
    cases = [(f"theta={t:.3f}", jones.intensity(jones.op_linear_polarizer(t) @ E), np.cos(t) ** 2) for t in ANGLES]
    return check_identity(cases, rtol=1e-12, atol=1e-15, what="Malus I = cos^2(theta), Jones")


def _lossless_jones_unitary():
    mats = [jones.op_retarder(t, d) for t in ANGLES for d in (0.1, np.pi / 2, np.pi, 2.5)]
    mats += [jones.op_rotation(t) for t in ANGLES]
    mats += [jones.op_quarter_wave_plate(t) for t in ANGLES] + [jones.op_half_wave_plate(t) for t in ANGLES]
    return check_unitary(np.array(mats), atol=1e-12)


def _half_wave_rotates_linear():
    # a half-wave plate with fast axis at theta maps linear light at alpha to 2*theta - alpha
    cases = []
    for t in ANGLES:
        for a in (0.0, 0.4):
            out = jones.op_half_wave_plate(t) @ jones.field_linear(a)
            S = jones.jones_to_stokes(out)
            want = 2 * (2 * t - a)
            cases.append((f"theta={t:.3f} alpha={a}", S[1:3], [np.cos(want), np.sin(want)]))
    return check_identity(cases, rtol=1e-12, atol=1e-12, what="HWP: azimuth -> 2 theta - alpha")


def _quarter_wave_makes_circular():
    cases = []
    for t in (np.pi / 4, -np.pi / 4):
        S = jones.jones_to_stokes(jones.op_quarter_wave_plate(t) @ jones.field_horizontal())
        cases.append((f"QWP at {t:.3f}: |V| = I", abs(S[3]), S[0]))
        cases.append((f"QWP at {t:.3f}: Q = U = 0", S[1:3], [0, 0]))
    return check_identity(cases, rtol=1e-12, atol=1e-12, what="QWP at 45 deg makes circular light")


def _stokes_of_jones_fully_polarized():
    cases = []
    for az in ANGLES:
        for chi in np.linspace(-np.pi / 4, np.pi / 4, 5):
            S = jones.jones_to_stokes(jones.field_elliptical(az, chi))
            cases.append((f"az={az:.3f} chi={chi:.3f}", S[0] ** 2, S[1] ** 2 + S[2] ** 2 + S[3] ** 2))
            # Poincare sphere: S = I (1, cos2chi cos2az, cos2chi sin2az, +/- sin2chi)
            want = [np.cos(2 * chi) * np.cos(2 * az), np.cos(2 * chi) * np.sin(2 * az)]
            cases.append((f"az={az:.3f} chi={chi:.3f} Q,U", S[1:3] / S[0], want))
            cases.append((f"az={az:.3f} chi={chi:.3f} |V|", abs(S[3] / S[0]), abs(np.sin(2 * chi))))
    return check_identity(cases, rtol=1e-12, atol=1e-12, what="Jones -> Stokes on the Poincare sphere")


def _jones_numeric_vs_symbolic():
    ops = [
        ("op_linear_polarizer", (0.3,)),
        ("op_retarder", (0.3, 0.7)),
        ("op_rotation", (0.3,)),
        ("op_quarter_wave_plate", (0.3,)),
        ("op_half_wave_plate", (0.3,)),
        ("op_attenuator", (0.4,)),
        ("op_mirror", ()),
    ]
    cases = [(n, getattr(jones, n)(*a), _as_float(getattr(sym_jones, n)(*a))) for n, a in ops]
    return check_identity(cases, rtol=1e-12, atol=1e-14, what="jones agrees with sym_jones")


# --- Mueller calculus -------------------------------------------------------------------------


def _malus_mueller():
    S = mueller.stokes_linear(0)
    cases = [(f"theta={t:.3f}", (mueller.op_linear_polarizer(t) @ S)[0], np.cos(t) ** 2) for t in ANGLES]
    S = mueller.stokes_unpolarized()
    cases += [(f"unpolarized theta={t:.3f}", (mueller.op_linear_polarizer(t) @ S)[0], 0.5) for t in ANGLES]
    return check_identity(cases, rtol=1e-12, atol=1e-15, what="Malus I = cos^2(theta), unpolarized I = 1/2")


def _degree_of_polarization():
    cases = [("unpolarized", mueller.degree_of_polarization(mueller.stokes_unpolarized()), 0.0)]
    for dop in (0.0, 0.3, 1.0):
        for az in (0.0, 0.5):
            S = mueller.stokes_elliptical(dop, az, 0.2)
            cases.append((f"DOP={dop} az={az}", mueller.degree_of_polarization(S), dop))
    return check_identity(cases, rtol=1e-12, atol=1e-14, what="degree of polarization")


def _jones_mueller_ops_agree():
    # sibling agreement: M(J) from jones_op_to_mueller_op should equal the hand-written Mueller matrix
    ops = [
        ("op_linear_polarizer", (0.3,)),
        ("op_retarder", (0.3, 0.7)),
        ("op_rotation", (0.3,)),
        ("op_quarter_wave_plate", (0.3,)),
        ("op_half_wave_plate", (0.3,)),
        ("op_attenuator", (0.4,)),
        ("op_mirror", ()),
        ("op_fresnel_reflection", (1.5, 0.6)),
    ]
    cases = [(n, jones.jones_op_to_mueller_op(getattr(jones, n)(*a)), getattr(mueller, n)(*a)) for n, a in ops]
    # transmission acts on power: the amplitude matrix times n cos(theta_t) / cos(theta_i)
    for m, t in ((1.5, 0.6), (1.33, 1.2)):
        flux = m * np.cos(np.arcsin(np.sin(t) / m)) / np.cos(t)
        amplitude = jones.jones_op_to_mueller_op(jones.op_fresnel_transmission(m, t))
        cases.append((f"op_fresnel_transmission m={m}", flux * amplitude, mueller.op_fresnel_transmission(m, t)))
    return check_identity(cases, rtol=1e-12, atol=1e-12, what="jones_op_to_mueller_op(J) = Mueller op")


def _jones_mueller_propagation_agree():
    # S(J E) = M(J) S(E) for any Jones operator J and field E
    cases = []
    for t in ANGLES[::3]:
        J = jones.op_retarder(t, 0.9) @ jones.op_linear_polarizer(t / 2)
        E = jones.field_elliptical(0.2, 0.3)
        lhs = jones.jones_to_stokes(J @ E)
        rhs = jones.jones_op_to_mueller_op(J) @ jones.jones_to_stokes(E)
        cases.append((f"theta={t:.3f}", lhs, rhs))
    return check_identity(cases, rtol=1e-12, atol=1e-12, what="S(J E) = M(J) S(E)")


def _mueller_numeric_vs_symbolic():
    ops = [
        ("op_linear_polarizer", (0.3,)),
        ("op_retarder", (0.3, 0.7)),
        ("op_rotation", (0.3,)),
        ("op_quarter_wave_plate", (0.3,)),
        ("op_half_wave_plate", (0.3,)),
        ("op_attenuator", (0.4,)),
        ("op_mirror", ()),
    ]
    cases = [(n, getattr(mueller, n)(*a), _as_float(getattr(sym_mueller, n)(*a))) for n, a in ops]
    return check_identity(cases, rtol=1e-12, atol=1e-14, what="mueller agrees with sym_mueller")


def _lu_chipman_reference():
    # Goldstein's Mueller matrix of a diattenuating retarder with amplitude transmittances px, py and
    # retardance phi: D = (px^2 - py^2) / (px^2 + py^2), retardance |phi|, no depolarization
    cases = []
    for px, py in ((1.0, 0.6), (0.9, 0.2), (0.5, 0.5)):
        for phi in (0.0, 0.7, 2.0, -1.2):
            a, b = px**2 + py**2, px**2 - py**2
            c, s_ = 2 * px * py * np.cos(phi), 2 * px * py * np.sin(phi)
            M = 0.5 * np.array([[a, b, 0, 0], [b, a, 0, 0], [0, 0, c, s_], [0, 0, -s_, c]])
            p = mueller.lu_chipman_parameters(M)
            name = f"px={px} py={py} phi={phi}"
            cases.append((f"D {name}", p["diattenuation"], b / a))
            cases.append((f"R {name}", p["retardance"], abs(phi)))
            cases.append((f"Tu {name}", p["transmittance"], a / 2))
            cases.append((f"depol {name}", p["depolarization_power"], 0.0))
    for k in (0.0, 0.3, 0.8):  # isotropic depolarizer diag(1, k, k, k) has depolarization power 1 - k
        power = mueller.lu_chipman_parameters(np.diag([1, k, k, k]))["depolarization_power"]
        cases.append((f"depolarizer k={k}", power, 1 - k))
    return check_identity(cases, rtol=1e-12, atol=1e-12, what="Lu-Chipman diattenuation, retardance, depolarization")


def _lu_chipman_product():
    # M = M_Delta M_R M_D for physical (sums of Jones-derived) Mueller matrices
    rng = np.random.default_rng(11)
    cases = []
    for i in range(30):
        J = [rng.normal(size=(2, 2)) + 1j * rng.normal(size=(2, 2)) for _ in range(1 + i % 3)]
        M = sum(jones.jones_op_to_mueller_op(Ji) for Ji in J)
        M_Delta, M_R, M_D = mueller.lu_chipman(M)
        cases.append((f"matrix {i}", (M_Delta @ M_R @ M_D) / M[0, 0], M / M[0, 0]))
    return check_identity(cases, rtol=1e-10, atol=1e-12, what="M = M_Delta M_R M_D")


def _stokes_jones_roundtrip():
    stokes = [jones.jones_to_stokes(jones.field_elliptical(az, chi)) for az in ANGLES for chi in (-0.6, 0.0, 0.3)]
    return check_roundtrip(mueller.stokes_to_jones, jones.jones_to_stokes, stokes, rtol=1e-12, atol=1e-12)


# --- Ellipsometry -----------------------------------------------------------------------------


def _ellipsometry_rho_definition():
    # rho = tan(psi) exp(i Delta) = r_p / r_s
    cases = []
    for m in REAL_INDICES + COMPLEX_INDICES:
        for th in (0.3, 1.0, 1.2):
            want = fresnel.r_par_amplitude(m, th) / fresnel.r_per_amplitude(m, th)
            cases.append((f"m={m} th={th}", ellipsometry.rho_from_m(m, th), want))
    return check_identity(cases, rtol=1e-12, atol=1e-15, what="rho = r_p / r_s")


def _ellipsometry_roundtrip():
    inputs = [complex(m) for m in REAL_INDICES + COMPLEX_INDICES]
    th = np.radians(70)
    return check_roundtrip(
        lambda m: ellipsometry.rho_from_m(m, th), lambda r: ellipsometry.m_from_rho(r, th), inputs, rtol=1e-9
    )


def _tanpsi_delta_roundtrip():
    rhos = [0.3 * np.exp(1j * d) for d in np.linspace(-3, 3, 7)] + [2.0 + 0.5j]
    return check_roundtrip(
        ellipsometry.tanpsi_Delta_from_rho, lambda tp: ellipsometry.rho_from_tanpsi_Delta(*tp), rhos, rtol=1e-12
    )


def _ellipsometry_agree_fresnel():
    th = np.radians(70)
    inputs = [complex(m) for m in REAL_INDICES + COMPLEX_INDICES]
    return check_agree(
        lambda m: ellipsometry.rho_from_m(m, th),
        lambda m: fresnel.ellipsometry_rho(m, th),
        inputs,
        rtol=1e-12,
        names=("ellipsometry.rho_from_m", "fresnel.ellipsometry_rho"),
    )


def checks():
    """Return the physverify checks for pypolar."""
    return [
        Check("reference", "Fresnel: normal-incidence reflectance", _normal_incidence),
        Check("invariant", "Fresnel: R + T = 1 for real index", _energy_conservation),
        Check("limit", "Fresnel: Brewster angle", _brewster),
        Check("limit", "Fresnel: total internal reflection", _total_internal_reflection),
        Check("reference", "Fresnel: numeric agrees with symbolic", _fresnel_numeric_vs_symbolic),
        Check("reference", "Jones: Malus's law", _malus_jones),
        Check("invariant", "Jones: lossless elements are unitary", _lossless_jones_unitary),
        Check("reference", "Jones: half-wave plate rotates linear light", _half_wave_rotates_linear),
        Check("reference", "Jones: quarter-wave plate makes circular light", _quarter_wave_makes_circular),
        Check("reference", "Jones: Stokes of a Jones vector on the Poincare sphere", _stokes_of_jones_fully_polarized),
        Check("reference", "Jones: numeric agrees with symbolic", _jones_numeric_vs_symbolic),
        Check("reference", "Mueller: Malus's law and unpolarized light", _malus_mueller),
        Check("reference", "Mueller: degree of polarization", _degree_of_polarization),
        Check("reference", "Mueller: Jones-derived matrices agree", _jones_mueller_ops_agree),
        Check("reference", "Mueller: S(J E) = M(J) S(E)", _jones_mueller_propagation_agree),
        Check("reference", "Mueller: numeric agrees with symbolic", _mueller_numeric_vs_symbolic),
        Check("reference", "Mueller: Lu-Chipman parameters of known elements", _lu_chipman_reference),
        Check("invariant", "Mueller: Lu-Chipman parts multiply back to M", _lu_chipman_product),
        Check("patch", "Stokes -> Jones -> Stokes round trip", _stokes_jones_roundtrip),
        Check("reference", "Ellipsometry: rho = r_p / r_s", _ellipsometry_rho_definition),
        Check("patch", "Ellipsometry: m -> rho -> m round trip", _ellipsometry_roundtrip),
        Check("patch", "Ellipsometry: rho -> (tan psi, Delta) -> rho", _tanpsi_delta_roundtrip),
        Check("reference", "Ellipsometry agrees with fresnel.ellipsometry_rho", _ellipsometry_agree_fresnel),
    ]


@pytest.mark.parametrize("check", checks(), ids=lambda check: check.label)
def test_physics(check):
    """Every check must pass, not just run."""
    result = run_check(check)
    assert result.ok, f"{result.status}: {result.message}"
