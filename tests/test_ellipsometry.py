"""Unit tests for pypolar.ellipsometry.

Reference signals are built independently with Jones calculus: a polarizer,
an optional quarter-wave plate, the sample diag(r_p, r_s) and an analyzer.
Conventions follow Azzam & Bashara, *Ellipsometry and Polarized Light* (1977):
null zones 2 and 4 use C = +45 degrees and zones 1 and 3 use C = -45 degrees
(sec. 3.7), and the rotating-analyzer inversion is eqn 3.297, whose "+/-"
is the handedness ambiguity of eqn 3.296.
"""

import unittest

import numpy as np

from pypolar import ellipsometry as el
from pypolar import fresnel
from pypolar import jones

PHI = np.linspace(0, 2 * np.pi, 361)[:-1]
THETA_I = np.radians(70)
INDICES = (1.5, 1.5 - 0.2j, 3.9 - 0.02j, 0.2 - 3.5j)


def _polarizer(a):
    """Jones matrix of a linear polarizer, written out independently of pypolar."""
    c, s = np.cos(a), np.sin(a)
    return np.array([[c * c, c * s], [c * s, s * s]])


def _rae_signal(rho, P, QWP=False):
    """Normalized rotating-analyzer signal from Jones calculus."""
    E = jones.field_linear(P)
    if QWP:
        E = jones.op_quarter_wave_plate(np.pi / 4) @ E
    E = np.diag([rho, 1]) @ E
    intensity = np.abs(np.cos(PHI) * E[0] + np.sin(PHI) * E[1]) ** 2
    return intensity / intensity.mean()


class TestConversions(unittest.TestCase):
    """rho, (tan psi, Delta) and m conversions."""

    def test_rho_from_m_is_reflection_ratio(self):
        """The ellipsometric ratio is rho = r_p / r_s."""
        for m in INDICES:
            want = fresnel.r_par_amplitude(m, THETA_I) / fresnel.r_per_amplitude(m, THETA_I)
            self.assertAlmostEqual(el.rho_from_m(m, THETA_I), want, places=12)
            self.assertAlmostEqual(el.rho_from_m(m, 70, deg=True), want, places=12)

    def test_tanpsi_delta_round_trip_all_quadrants(self):
        """Every quadrant of rho survives rho -> (tan psi, Delta) -> rho."""
        for rho in (0.3 + 0.2j, -0.3 + 0.2j, -0.3 - 0.2j, 0.3 - 0.2j, 2.0):
            tanpsi, Delta = el.tanpsi_Delta_from_rho(rho)
            self.assertAlmostEqual(tanpsi, abs(rho))
            self.assertAlmostEqual(el.rho_from_tanpsi_Delta(tanpsi, Delta), rho)
            tanpsi, Delta = el.tanpsi_Delta_from_rho(rho, deg=True)
            self.assertAlmostEqual(el.rho_from_tanpsi_Delta(tanpsi, Delta, deg=True), rho)

    def test_tanpsi_delta_accepts_arrays(self):
        """Array input works elementwise."""
        rho = np.array([0.3 + 0.2j, -0.3 - 0.2j])
        tanpsi, Delta = el.tanpsi_Delta_from_rho(rho)
        np.testing.assert_allclose(el.rho_from_tanpsi_Delta(tanpsi, Delta), rho)

    def test_m_from_rho_inverts_rho_from_m(self):
        """Scalar and array inputs, radians and degrees."""
        for m in INDICES:
            rho = el.rho_from_m(m, THETA_I)
            self.assertAlmostEqual(el.m_from_rho(rho, THETA_I), m, places=9)
            self.assertAlmostEqual(el.m_from_rho(rho, 70, deg=True), m, places=9)
        ms = np.array(INDICES, dtype=complex)
        rhos = np.array([el.rho_from_m(m, THETA_I) for m in ms])
        np.testing.assert_allclose(el.m_from_rho(rhos, THETA_I), ms, rtol=1e-9)

    def test_m_from_rho_conjugate_branch(self):
        """A conjugated rho (other time convention, Delta < 0) still gives the absorbing index n - ik."""
        for m in INDICES:
            rho = el.rho_from_m(m, THETA_I)
            self.assertAlmostEqual(el.m_from_rho(np.conjugate(rho), THETA_I), m, places=9)
        rhos = np.conjugate([el.rho_from_m(m, THETA_I) for m in INDICES])
        np.testing.assert_allclose(el.m_from_rho(rhos, THETA_I), INDICES, rtol=1e-9)

    def test_m_from_tanpsi_and_delta(self):
        """Index recovered from measured tan(psi) and Delta."""
        m = 1.5 - 0.2j
        tanpsi, Delta = el.tanpsi_Delta_from_rho(el.rho_from_m(m, THETA_I))
        self.assertAlmostEqual(el.m_from_tanpsi_and_Delta(tanpsi, Delta, THETA_I), m, places=9)
        self.assertAlmostEqual(el.m_from_tanpsi_and_Delta(tanpsi, np.degrees(Delta), 70, deg=True), m, places=9)


class TestNullEllipsometry(unittest.TestCase):
    """Null angles must extinguish the light in a PCSA ellipsometer."""

    @staticmethod
    def _null_intensity(m, P, A, C):
        rho = el.rho_from_m(m, THETA_I)
        E = _polarizer(A) @ np.diag([rho, 1]) @ jones.op_quarter_wave_plate(C) @ jones.field_linear(P)
        return jones.intensity(E)

    def test_every_null_angle_is_a_null(self):
        """Zones 1 and 3 use C = -45 degrees, zones 2 and 4 use C = +45 degrees."""
        for m in INDICES:
            pa = el.null_angles(m, THETA_I)
            for zone, C in ((1, -np.pi / 4), (2, np.pi / 4), (3, -np.pi / 4), (4, np.pi / 4)):
                self.assertEqual(pa[zone].shape, (4, 2))
                self.assertTrue(np.all((pa[zone] >= 0) & (pa[zone] < 2 * np.pi)))
                for P, A in pa[zone]:
                    self.assertAlmostEqual(self._null_intensity(m, P, A, C), 0, places=12, msg=f"{m} zone {zone}")

    def test_null_angles_in_degrees(self):
        """deg=True takes theta_i in degrees and returns degrees."""
        pa = el.null_angles(1.5 - 0.2j, THETA_I)
        pa_deg = el.null_angles(1.5 - 0.2j, 70, deg=True)
        for zone in (1, 2, 3, 4):
            np.testing.assert_allclose(pa_deg[zone], np.degrees(pa[zone]))

    def test_zone_2_and_4_recover_rho(self):
        """Null angles from zones 2 and 4 give back rho."""
        for m in INDICES:
            rho = el.rho_from_m(m, THETA_I)
            P2, A2 = el.null_angles(m, THETA_I)[2][0]
            P2 = (P2 + np.pi / 4) % np.pi - np.pi / 4  # into (-pi/4, 3pi/4)
            self.assertAlmostEqual(el.rho_from_zone_2_null_angles(P2, A2), rho, places=12)
            self.assertAlmostEqual(
                el.rho_from_zone_2_null_angles(np.degrees(P2), np.degrees(A2), deg=True), rho, places=12
            )
            P4, A4 = el.null_angles(m, THETA_I)[4][0]
            P4 = (P4 + 3 * np.pi / 4) % np.pi - 3 * np.pi / 4  # into (-3pi/4, pi/4)
            A4 = A4 - np.pi  # into (-pi/2, 0)
            self.assertAlmostEqual(el.rho_from_zone_4_null_angles(P4, A4), rho, places=12)
            self.assertAlmostEqual(
                el.rho_from_zone_4_null_angles(np.degrees(P4), np.degrees(A4), deg=True), rho, places=12
            )

    def test_zone_angles_out_of_range(self):
        """Angles outside the zone raise ValueError naming the right angle."""
        cases = (
            (el.rho_from_zone_2_null_angles, (0.1, 2.0), "Analyzer", "2.00"),
            (el.rho_from_zone_2_null_angles, (3.0, 0.5), "Polarizer", "3.00"),
            (el.rho_from_zone_4_null_angles, (-0.1, 0.5), "Analyzer", "0.50"),
            (el.rho_from_zone_4_null_angles, (1.0, -0.5), "Polarizer", "1.00"),
        )
        for func, (P, A), which, value in cases:
            with self.subTest(func=func.__name__, P=P, A=A):
                with self.assertRaises(ValueError) as cm:
                    func(P, A)
                self.assertIn(which, str(cm.exception))
                self.assertIn(value, str(cm.exception))

    def test_null_angles_report(self):
        """The report lists null angles in degrees whatever unit theta_i is given in."""
        m = 1.5 - 0.2j
        report = el.null_angles_report(m, THETA_I)
        self.assertEqual(report, el.null_angles_report(m, 70, deg=True))
        self.assertIn("theta_i =    70.0°", report)
        P, A = np.degrees(el.null_angles(m, THETA_I)[2][0])
        self.assertIn(f"  2  {P:7.1f}°  {A:7.1f}°", report)
        Delta = np.degrees(np.angle(el.rho_from_m(m, THETA_I)))
        self.assertIn(f"Delta   = {Delta:7.1f}°", report)


class TestRotatingAnalyzer(unittest.TestCase):
    """Rotating-analyzer signal synthesis and inversion."""

    def test_signals_match_jones_calculus(self):
        """Without a QWP, every synthesis routine matches the Jones-calculus signal."""
        for m in INDICES:
            rho = el.rho_from_m(m, THETA_I)
            for P in (0.3, 1.0, -0.4, 2.0):
                ref = _rae_signal(rho, P)
                np.testing.assert_allclose(el.RAE_from_rho(PHI, rho, P), ref, atol=1e-12)
                np.testing.assert_allclose(el.rotating_analyzer_signal_from_rho(PHI, rho, P), ref, atol=1e-12)
                np.testing.assert_allclose(
                    el.rotating_analyzer_signal_from_rho(np.degrees(PHI), rho, np.degrees(P), deg=True), ref, atol=1e-12
                )
                np.testing.assert_allclose(
                    el.RAE_from_rho(np.degrees(PHI), rho, np.degrees(P), deg=True), ref, atol=1e-12
                )
                sig = el.rotating_analyzer_signal_from_m(PHI, m, THETA_I, P)
                np.testing.assert_allclose(sig / sig.mean(), ref, atol=1e-12)
                sig = el.rotating_analyzer_signal_from_m(np.degrees(PHI), m, 70, np.degrees(P), deg=True)
                np.testing.assert_allclose(sig / sig.mean(), ref, atol=1e-12)

    def test_qwp_signal_matches_jones_calculus(self):
        """With a QWP at +45 degrees the signal matches the Jones-calculus signal."""
        for m in INDICES:
            rho = el.rho_from_m(m, THETA_I)
            for P in (0.1, 0.7, -0.4, 2.0):
                got = el.rotating_analyzer_signal_from_rho(PHI, rho, P, QWP=True)
                np.testing.assert_allclose(got, _rae_signal(rho, P, QWP=True), atol=1e-12)

    def test_rotating_analyzer_signal(self):
        """Plain Fourier synthesis, with average, noise and degrees."""
        np.testing.assert_allclose(
            el.rotating_analyzer_signal(PHI, 2, 0.5, 0.25), 2 + 0.5 * np.sin(2 * PHI) + 0.25 * np.cos(2 * PHI)
        )
        np.testing.assert_allclose(
            el.rotating_analyzer_signal(np.degrees(PHI), 2, 0.5, 0.25, deg=True),
            el.rotating_analyzer_signal(PHI, 2, 0.5, 0.25),
        )
        np.random.seed(1)
        noisy = el.rotating_analyzer_signal(PHI, 2, 0.5, 0.25, noise=0.01)
        self.assertLess(np.std(noisy - el.rotating_analyzer_signal(PHI, 2, 0.5, 0.25)), 0.02)

    def test_find_fourier(self):
        """Fourier coefficients of a synthetic signal."""
        sig = 3 * (1 + 0.2 * np.cos(2 * PHI) - 0.4 * np.sin(2 * PHI))
        for args in ((PHI, sig), (np.degrees(PHI), sig, True)):
            I_ave, alpha, beta = el.find_fourier(*args)
            self.assertAlmostEqual(I_ave, 3)
            self.assertAlmostEqual(alpha, 0.2)
            self.assertAlmostEqual(beta, -0.4)

    def test_rho_from_rotating_analyzer_data(self):
        """The ratio rho is recovered exactly when 0 < Delta < pi, for P in any quadrant."""
        m = 1.5 - 0.2j  # Delta = 14 degrees
        rho = el.rho_from_m(m, THETA_I)
        for P in (0.3, 1.0, 2.0):
            ref = _rae_signal(rho, P)
            got, fit = el.rho_from_rotating_analyzer_data(PHI, ref, P)
            self.assertAlmostEqual(got, rho, places=12)
            np.testing.assert_allclose(fit, ref, atol=1e-12)
            got, _ = el.rho_from_rotating_analyzer_data(np.degrees(PHI), ref, np.degrees(P), deg=True)
            self.assertAlmostEqual(got, rho, places=12)
            got, _ = el.m_from_rotating_analyzer_data(PHI, ref, THETA_I, P)
            self.assertAlmostEqual(got, m, places=9)

    def test_rho_from_rotating_analyzer_data_qwp(self):
        """With a QWP, rho is recovered exactly when 0 < Delta + 2P - pi/2 < pi."""
        for m in INDICES:
            rho = el.rho_from_m(m, THETA_I)
            for P in np.linspace(-1.5, 3.0, 19):
                Delta_eff = np.angle(np.exp(1j * (np.angle(rho) + 2 * P - np.pi / 2)))
                if not 0.05 < Delta_eff < np.pi - 0.05:
                    continue
                got, _ = el.rho_from_rotating_analyzer_data(PHI, _rae_signal(rho, P, QWP=True), P, QWP=True)
                self.assertAlmostEqual(got, rho, places=10, msg=f"m={m} P={P}")

    def test_rho_from_psa(self):
        """Fujiwara eqn 4.24 recovers rho for 0 < P < pi/2 and 0 < Delta < pi."""
        rho = el.rho_from_m(1.5 - 0.2j, THETA_I)
        for P in (0.3, np.pi / 4, 1.2):
            ref = _rae_signal(rho, P)
            got, fit = el.rho_from_PSA(PHI, ref, P)
            self.assertAlmostEqual(got, rho, places=12)
            np.testing.assert_allclose(fit, ref, atol=1e-12)
            got, _ = el.rho_from_PSA(np.degrees(PHI), ref, np.degrees(P), deg=True)
            self.assertAlmostEqual(got, rho, places=12)


class TestAzzamConventions(unittest.TestCase):
    """Azzam & Bashara (1977) conventions: e^{jwt}, N = n - jk, chapters 1, 2 and 4."""

    def test_jones_vector_eqn_1_75(self):
        """field_elliptical is eqn 1.75 up to absolute phase; chi = Ey/Ex is eqn 1.79."""
        th, eps = 0.4, 0.3
        ct, st, ce, se = np.cos(th), np.sin(th), np.cos(eps), np.sin(eps)
        want = np.array([ct * ce - 1j * st * se, st * ce + 1j * ct * se])
        got = jones.field_elliptical(th, eps)
        np.testing.assert_allclose(got * want[0] / got[0], want)
        chi = (np.tan(th) + 1j * np.tan(eps)) / (1 - 1j * np.tan(th) * np.tan(eps))
        self.assertAlmostEqual(jones.polarization_variable(got), chi)
        self.assertAlmostEqual(jones.ellipticity_angle(got), eps)  # e = tan(eps) > 0 is right-handed (1.12-1.14)
        self.assertAlmostEqual(jones.polarization_variable(jones.field_right_circular()), 1j)  # R at chi = j

    def test_retarder_eqn_2_16(self):
        """A retarder with fast axis x is proportional to diag(1, exp(-j delta))."""
        R = jones.op_retarder(0, 0.9)
        np.testing.assert_allclose(R / R[0, 0], np.diag([1, np.exp(-0.9j)]))

    def test_fresnel_eqns_4_4_to_4_7(self):
        """Fresnel coefficients for an absorbing medium N = n - jk."""
        N, p0 = 1.5 - 0.2j, 1.1
        c0, c1 = np.cos(p0), np.sqrt(1 - (np.sin(p0) / N) ** 2)
        want = [
            (N * c0 - c1) / (N * c0 + c1),
            (c0 - N * c1) / (c0 + N * c1),
            2 * c0 / (N * c0 + c1),
            2 * c0 / (c0 + N * c1),
        ]
        funcs = (fresnel.r_par_amplitude, fresnel.r_per_amplitude, fresnel.t_par_amplitude, fresnel.t_per_amplitude)
        got = [f(N, p0) for f in funcs]
        np.testing.assert_allclose(got, want)

    def test_silicon_fig_4_7(self):
        """Air/silicon at 5461 A (N = 4.05 - j0.028): Delta near 180 deg, 90 deg at the principal angle 76.13 deg."""
        _, D = el.tanpsi_Delta_from_rho(el.rho_from_m(4.05 - 0.028j, np.radians([20, 76.13])))
        np.testing.assert_allclose(np.degrees(D), [180, 90], atol=0.5)


class TestTompkinsConventions(unittest.TestCase):
    """Tompkins, A User's Guide to Ellipsometry (1993): N = n - jk, eqns 16-25 and the null zones."""

    def test_normal_incidence_and_brewster(self):
        """r^p = (n-1)/(n+1), r^s = (1-n)/(1+n) at normal incidence; r^p changes sign at tan(phi) = n."""
        n = 2.0
        self.assertAlmostEqual(fresnel.r_par_amplitude(n, 0), (n - 1) / (n + 1))
        self.assertAlmostEqual(fresnel.r_per_amplitude(n, 0), (1 - n) / (1 + n))
        self.assertAlmostEqual(fresnel.brewster(n), np.arctan(n))
        phi = np.radians(np.linspace(1, 89, 89))
        self.assertTrue(np.all(fresnel.r_per_amplitude(n, phi).real < 0))

    def test_null_zones(self):
        """QWP at 45 degrees: zone 2 has Delta = 270 - 2P, Psi = A; zone 4 has Delta = 90 - 2P, Psi = -A."""
        for m in (1.5 - 0.2j, 3.88 - 0.02j, 2.0 - 3.0j):
            tanpsi, Delta = el.tanpsi_Delta_from_rho(el.rho_from_m(m, 70, deg=True), deg=True)
            psi = np.degrees(np.arctan(tanpsi))
            zones = el.null_angles(m, 70, deg=True)

            def wrap(deg, period):
                """Angle difference reduced to (-period/2, period/2]."""
                return np.degrees(np.angle(np.exp(2j * np.pi * deg / period))) * period / 360

            for P, A in zones[2]:
                self.assertAlmostEqual(wrap(270 - 2 * P - Delta, 360), 0, places=6)
                self.assertAlmostEqual(wrap(A - psi, 180), 0, places=6)
            for P, A in zones[4]:
                self.assertAlmostEqual(wrap(90 - 2 * P - Delta, 360), 0, places=6)
                self.assertAlmostEqual(wrap(-A - psi, 180), 0, places=6)


class TestArcherConventions(unittest.TestCase):
    """Archer, Manual on Ellipsometry (1968).

    His eqn 28 for r^p has the opposite overall sign, but his compensator equations (5, 7),
    null settings (17, 18), optical-constant equations (34, 35) and figure 13 all agree with pypolar.
    """

    def test_compensator_eqns_5_and_7(self):
        """Polarizer at P, retarder d at +45: tan D' = sin(d) tan(2P - 90) and cos 2L = -cos(d) cos 2P."""
        for de in (np.pi / 2, 1.2, 2.0):
            for P in np.radians([10, 33, 70, 115, 160]):
                E = jones.op_retarder(np.pi / 4, de) @ jones.field_linear(P)
                Dp = np.angle(E[0]) - np.angle(E[1])
                L = np.arctan(abs(E[0]) / abs(E[1]))
                self.assertAlmostEqual(np.tan(Dp), np.sin(de) * np.tan(2 * P - np.pi / 2))
                self.assertAlmostEqual(np.cos(2 * L), -np.cos(de) * np.cos(2 * P))

    def test_optical_constants_eqns_34_35(self):
        """Recover n and k from psi and Delta for absorbing substrates, N = n - ik."""
        for N, phd in ((4.05 - 0.028j, 70.0), (5.0 - 1.9j, 60.0), (1.5 - 0.2j, 55.0)):
            ph = np.radians(phd)
            n, k = N.real, -N.imag
            tanpsi, D = el.tanpsi_Delta_from_rho(el.rho_from_m(N, ph))
            psi = np.arctan(tanpsi)
            t = np.sin(ph) * np.tan(ph)
            den = (1 + np.sin(2 * psi) * np.cos(D)) ** 2
            want = t * t * (np.cos(2 * psi) ** 2 - np.sin(2 * psi) ** 2 * np.sin(D) ** 2) / den + np.sin(ph) ** 2
            self.assertAlmostEqual(n * n - k * k, want)
            self.assertAlmostEqual(2 * n * k, t * t * np.sin(4 * psi) * np.sin(D) / den)

    def test_silicon_fig_13(self):
        """Clean silicon (4.05 - 0.028i) at 70 degrees: Delta just below 180, psi near 11.8 degrees."""
        tanpsi, D = el.tanpsi_Delta_from_rho(el.rho_from_m(4.05 - 0.028j, 70, deg=True), deg=True)
        self.assertTrue(175 < D < 180)
        self.assertAlmostEqual(np.degrees(np.arctan(tanpsi)), 11.8, delta=0.1)


class TestWoollamConventions(unittest.TestCase):
    """Woollam, A Short Course in Ellipsometry (2001).

    Woollam uses exp(-iwt), n + ik and looks into the beam, so his Jones vectors and
    Fresnel matrices are pypolar's alternate convention.  His Delta plots follow pypolar's default sign.
    """

    @staticmethod
    def _woollam_r(n1, phi):
        """Eqns 2.48 and 2.49 with an ambient index of one."""
        c0 = np.cos(phi)
        c1 = np.sqrt(1 - (np.sin(phi) / n1) ** 2)
        return (n1 * c0 - c1) / (n1 * c0 + c1), (c0 - n1 * c1) / (c0 + n1 * c1)

    def test_alternate_convention_matches(self):
        """Circular states (p. 14) and the sample Jones matrix (eqn 2.38) with n + ik."""
        m, th = 3.875 - 0.023j, np.radians(70)
        jones.use_alternate_convention(True)
        try:
            np.testing.assert_allclose(jones.field_right_circular(), np.array([1, -1j]) / np.sqrt(2), atol=1e-12)
            np.testing.assert_allclose(jones.field_left_circular(), np.array([1, 1j]) / np.sqrt(2), atol=1e-12)
            np.testing.assert_allclose(jones.op_fresnel_reflection(m, th), np.diag(self._woollam_r(np.conj(m), th)))
        finally:
            jones.use_alternate_convention(False)

    def test_rotating_analyzer_eqn_2_24(self):
        """The Jones chain of eqn 2.18 gives the normalized signal of eqn 2.24."""
        m, th = 3.875 - 0.023j, np.radians(70)
        rho = el.rho_from_m(m, th)
        sample = jones.op_fresnel_reflection(m, th)
        A = np.linspace(0, np.pi, 90, endpoint=False)
        for P in np.radians([20, 45, -30]):
            sig = np.array([abs((jones.op_rotation(a) @ sample @ jones.field_linear(P))[0]) ** 2 for a in A])
            np.testing.assert_allclose(sig / sig.mean(), el.RAE_from_rho(A, rho, P))

    def test_bulk_figures(self):
        """Glass (figs 2.20-2.22) and crystalline silicon (figs 2.23-2.27)."""
        self.assertAlmostEqual(fresnel.brewster(1.5, deg=True), 56.31, places=2)
        for theta, want in ((10, 180), (50, 180), (60, 0), (80, 0)):
            _, D = el.tanpsi_Delta_from_rho(el.rho_from_m(1.5, theta, deg=True), deg=True)
            self.assertAlmostEqual(abs(D), want)
        si = 3.875 - 0.023j
        self.assertAlmostEqual(fresnel.R_par(si, 0), 0.35, delta=0.005)
        _, D70 = el.tanpsi_Delta_from_rho(el.rho_from_m(si, 70, deg=True), deg=True)
        _, D78 = el.tanpsi_Delta_from_rho(el.rho_from_m(si, 78, deg=True), deg=True)
        self.assertTrue(170 < D70 < 180)
        self.assertTrue(0 < D78 < 5)

    def test_figs_2_28_and_2_29(self):
        """Psi minimum and Delta = 90 for c-Si (3.875 - 0.023i) and a-Si (4.516 - 0.249i)."""
        th = np.linspace(65, 85, 20001)
        for m, psi_min, theta_b in ((3.875 - 0.023j, 0.18, 75.53), (4.516 - 0.249j, 1.65, 77.53)):
            tanpsi, D = el.tanpsi_Delta_from_rho(el.rho_from_m(m, th, deg=True), deg=True)
            psi = np.degrees(np.arctan(tanpsi))
            self.assertAlmostEqual(psi.min(), psi_min, delta=0.01)
            self.assertAlmostEqual(th[psi.argmin()], theta_b, delta=0.01)
            self.assertAlmostEqual(th[np.argmin(abs(D - 90))], theta_b, delta=0.01)
            self.assertTrue(np.all((D > 0) & (D < 180)))


class TestBornWolfConventions(unittest.TestCase):
    """Born and Wolf, Principles of Optics (7th ed., 2005).

    Real fields a cos(wt - kz + delta) match pypolar's default Jones phases, but their complex
    amplitudes use exp(-iwt) and n(1 + i kappa), the conjugates of pypolar's.  In section 14.2
    their tan(psi) = rho_perp / rho_par and Delta = phi_par - phi_perp, so tan(psi_B) = 1 / tan(psi)
    and Delta_B = -Delta.
    """

    def test_stokes_1_4_eqns_43_45(self):
        """s3 = 2 a1 a2 sin(delta) and sin(delta) > 0 is right-handed."""
        a1, a2 = 0.8, 0.6
        for d in np.radians([30, 90, 150, -60, -120]):
            J = np.array([a1, a2 * np.exp(1j * d)])
            s0 = a1**2 + a2**2
            want = [s0, a1**2 - a2**2, 2 * a1 * a2 * np.cos(d), 2 * a1 * a2 * np.sin(d)]
            np.testing.assert_allclose(jones.jones_to_stokes(J), want, atol=1e-12)
            chi, psi = jones.ellipticity_angle(J), jones.ellipse_azimuth(J)
            np.testing.assert_allclose(
                want[1:],
                s0 * np.array([np.cos(2 * chi) * np.cos(2 * psi), np.cos(2 * chi) * np.sin(2 * psi), np.sin(2 * chi)]),
            )
            self.assertEqual(chi > 0, np.sin(d) > 0)

    def test_coherency_10_9_eqn_63a(self):
        """s2 = Jxy + Jyx and s3 = i(Jyx - Jxy) with Born's (conjugated) amplitudes."""
        J = jones.field_elliptical(0.3, 0.4)
        B = np.conj(J)
        Jxy = B[0] * np.conj(B[1])
        np.testing.assert_allclose([2 * Jxy.real, np.real(1j * (np.conj(Jxy) - Jxy))], jones.jones_to_stokes(J)[2:])

    def test_fresnel_formulae_1_5_eqns_20_21(self):
        """Dielectric amplitudes have the same signs as pypolar, including R_par = (n-1)/(n+1) at normal incidence."""
        for n, th in ((1.5, 0.0), (1.5, 0.5), (1.5, 1.2), (2.4, 0.9)):
            ci, ct = np.cos(th), np.sqrt(1 - (np.sin(th) / n) ** 2)
            self.assertAlmostEqual((n * ci - ct) / (n * ci + ct), fresnel.r_par_amplitude(n, th))
            self.assertAlmostEqual((ci - n * ct) / (ci + n * ct), fresnel.r_per_amplitude(n, th))
            self.assertAlmostEqual(2 * ci / (n * ci + ct), fresnel.t_par_amplitude(n, th))
            self.assertAlmostEqual(2 * ci / (ci + n * ct), fresnel.t_per_amplitude(n, th))

    def test_metal_14_2(self):
        """Eqns 10, 14 and 24 with n_hat = n(1 + i kappa) and pypolar m = conj(n_hat)."""
        for n, kap, thd in ((0.2, 17.0, 70.0), (1.5, 0.3, 60.0), (2.0, 1.5, 45.0)):
            nh = n * (1 + 1j * kap)
            th = np.radians(thd)
            m = np.conj(nh)
            tt = np.arcsin(np.sin(th) / nh)
            Rpar = np.tan(th - tt) / np.tan(th + tt)
            Rper = -np.sin(th - tt) / np.sin(th + tt)
            self.assertAlmostEqual(Rpar, np.conj(fresnel.r_par_amplitude(m, th)))
            psiB = np.arctan(abs(Rper) / abs(Rpar))
            DB = np.angle(Rpar) - np.angle(Rper)
            tanpsi, D = el.tanpsi_Delta_from_rho(el.rho_from_m(m, th))
            self.assertAlmostEqual(np.tan(psiB), 1 / tanpsi)
            self.assertAlmostEqual(np.exp(1j * DB), np.exp(-1j * D))
            den = (1 + np.sin(2 * psiB) * np.cos(DB)) ** 2
            lhs = (
                np.cos(2 * psiB) ** 2 - np.sin(2 * psiB) ** 2 * np.sin(DB) ** 2 + 1j * np.sin(4 * psiB) * np.sin(DB)
            ) / den
            self.assertAlmostEqual(lhs, (nh**2 - np.sin(th) ** 2) / (np.sin(th) * np.tan(th)) ** 2)

    def test_principal_angle_eqn_26(self):
        """At the principal angle (pypolar Delta = 90, Born Delta = -90) eqns 26a and 26b hold."""
        n, kap = 0.20, 3.44 / 0.20  # silver, table 14.2
        th = np.radians(np.linspace(60, 89, 290001))
        tanpsi, D = el.tanpsi_Delta_from_rho(el.rho_from_m(n * (1 - 1j * kap), th))
        i = np.argmin(abs(D - np.pi / 2))
        psiB = np.pi / 2 - np.arctan(tanpsi[i])
        s2t2 = (np.sin(th[i]) * np.tan(th[i])) ** 2
        self.assertAlmostEqual(
            n**2 * (1 - kap**2), np.sin(th[i]) ** 2 * (1 + np.tan(th[i]) ** 2 * np.cos(4 * psiB)), places=3
        )
        self.assertAlmostEqual(2 * n**2 * kap, -s2t2 * np.sin(4 * psiB), places=3)

    def test_table_14_2_reflectivity(self):
        """Normal-incidence reflectivity of metals from n and n kappa (eqn 28)."""
        for n, nk, R in (
            (0.20, 3.44, 0.94),
            (1.44, 5.23, 0.83),
            (0.47, 2.83, 0.82),
            (0.62, 2.57, 0.73),
            (1.51, 1.63, 0.33),
        ):
            self.assertAlmostEqual(fresnel.R_par(n - 1j * nk, 0), R, delta=0.01)


def _humlicek_r(N, ph):
    """Humlicek eqns 1.221 and 1.229 (Fresnel convention, ambient N1 = 1, N = n + ik)."""
    c1 = np.cos(ph)
    c2 = np.sqrt(1 - (np.sin(ph) / N) ** 2 + 0j)
    return (c2 - N * c1) / (c2 + N * c1), (c1 - N * c2) / (c1 + N * c2)


class TestTompkinsIreneHandbook(unittest.TestCase):
    """Tompkins and Irene, eds., Handbook of Ellipsometry (2005).

    Jellison (ch. 3) and Collins (ch. 7) use exp(iwt) and n - ik, exactly as pypolar.
    Humlicek (ch. 1) uses n + ik and the Fresnel-convention r_p (r_p = r_s at normal
    incidence), so his Delta is 180 - Delta(pypolar). His Jones matrices and Stokes
    vectors match pypolar's default convention.
    """

    def test_jellison_fresnel_3_15(self):
        """r_pp and r_ss of eqn 3.15 (n - ik) are pypolar's r_par and r_per."""
        for m, d in ((3.87 - 0.02j, 70), (1.5 - 0.5j, 55), (0.2 - 3.4j, 75)):
            th = np.radians(d)
            c1 = np.sqrt(1 - (np.sin(th) / m) ** 2 + 0j)
            c0 = np.cos(th)
            self.assertAlmostEqual((m * c0 - c1) / (m * c0 + c1), fresnel.r_par_amplitude(m, th))
            self.assertAlmostEqual((c0 - m * c1) / (c0 + m * c1), fresnel.r_per_amplitude(m, th))

    def test_jellison_mueller_jones_3_7(self):
        """M = A (J kron J*) A^-1 is jones_op_to_mueller_op."""
        A = np.array([[1, 0, 0, 1], [1, 0, 0, -1], [0, 1, 1, 0], [0, 1j, -1j, 0]])
        rng = np.random.default_rng(2005)
        for _ in range(3):
            J = rng.normal(size=(2, 2)) + 1j * rng.normal(size=(2, 2))
            M = (A @ np.kron(J, J.conj()) @ np.linalg.inv(A)).real
            np.testing.assert_allclose(M, jones.jones_op_to_mueller_op(J), atol=1e-12)

    def test_jellison_nsc_3_9(self):
        """Isotropic sample Mueller matrix in N, S, C form and rho = (C + iS)/(1 + N)."""
        rho = el.rho_from_m(3.87 - 0.02j, 70, deg=True)
        tanpsi, D = el.tanpsi_Delta_from_rho(rho)
        psi = np.arctan(tanpsi)
        N, S, C = np.cos(2 * psi), np.sin(2 * psi) * np.sin(D), np.sin(2 * psi) * np.cos(D)
        rp = fresnel.r_par_amplitude(3.87 - 0.02j, np.radians(70))
        rs = fresnel.r_per_amplitude(3.87 - 0.02j, np.radians(70))
        M = jones.jones_op_to_mueller_op(np.diag([rp, rs]))
        want = [[1, -N, 0, 0], [-N, 1, 0, 0], [0, 0, C, S], [0, 0, -S, C]]
        np.testing.assert_allclose(M / M[0, 0], want, atol=1e-12)
        self.assertAlmostEqual(rho, (C + 1j * S) / (1 + N))

    def test_collins_delta_range(self):
        """Ch. 7: 0 < Delta < 180 for a single absorbing interface in the exp(iwt) convention."""
        for m in (3.87 - 0.02j, 1.5 - 0.5j, 0.2 - 3.4j):
            for d in (30, 60, 80):
                D = el.tanpsi_Delta_from_rho(el.rho_from_m(m, d, deg=True), deg=True)[1]
                self.assertTrue(0 < D < 180)

    def test_humlicek_fresnel_1_221_1_229(self):
        """r_s = conj(r_per), r_p = -conj(r_par), so Delta = 180 - Delta(pypolar)."""
        for N, d in ((3, 30), (3 + 0.3j, 50), (3 + 1j, 80), (1.5 + 0.2j, 60)):
            ph = np.radians(d)
            m = np.conj(N)
            rp, rs = _humlicek_r(N, ph)
            self.assertAlmostEqual(rs, np.conj(fresnel.r_per_amplitude(m, ph)))
            self.assertAlmostEqual(rp, -np.conj(fresnel.r_par_amplitude(m, ph)))
            self.assertAlmostEqual(rp / rs, -np.conj(el.rho_from_m(m, ph)))

    def test_humlicek_jones_1_122_and_1_147(self):
        """[1, i]/sqrt(2) is right circular; eqn 1.147 retarder is op_retarder times exp(-i d/2)."""
        np.testing.assert_allclose(jones.field_right_circular(), np.array([1, 1j]) / np.sqrt(2))
        c, s = np.cos, np.sin
        for a in (0.3, np.pi / 4, -np.pi / 4):
            for d in (np.pi / 2, 1.1):
                H = [
                    [c(d / 2) + 1j * s(d / 2) * c(2 * a), 1j * s(d / 2) * s(2 * a)],
                    [1j * s(d / 2) * s(2 * a), c(d / 2) - 1j * s(d / 2) * c(2 * a)],
                ]
                np.testing.assert_allclose(H, jones.op_retarder(a, d), atol=1e-12)
        out = jones.op_quarter_wave_plate(np.pi / 4) @ jones.field_horizontal()
        self.assertAlmostEqual(jones.jones_to_stokes(out)[3], 1)

    def test_humlicek_stokes_1_160(self):
        """Stokes vector of the Jones vector [sin(psi) exp(i Delta), cos(psi)] (eqns 1.7, 1.160)."""
        for psi, D in ((np.pi / 4, np.pi / 2), (0.4, 1.0), (1.2, -2.0)):
            v = np.array([np.sin(psi) * np.exp(1j * D), np.cos(psi)])
            want = [1, -np.cos(2 * psi), np.sin(2 * psi) * np.cos(D), -np.sin(2 * psi) * np.sin(D)]
            np.testing.assert_allclose(jones.jones_to_stokes(v), want, atol=1e-12)

    def test_humlicek_null_1_18(self):
        """C = +45, tau_c = i: nulls at psi = A1, Delta = 2 P1 + 90 and at (P1 + 90, -A1), not (+/-P1, -A1)."""
        C = np.pi / 4
        for N, d in ((3 + 1j, 70), (1.5 + 0.3j, 55), (0.2 + 3.4j, 75)):
            rp, rs = _humlicek_r(N, np.radians(d))
            psi = np.arctan(abs(rp / rs))
            P1 = (np.angle(rp / rs) - np.pi / 2) / 2

            def signal(P, A, rp=rp, rs=rs):
                fast, slow = np.cos(P - C), 1j * np.sin(P - C)
                Ep = rp * (fast * np.cos(C) - slow * np.sin(C))
                Es = rs * (fast * np.sin(C) + slow * np.cos(C))
                return abs(Ep * np.cos(A) + Es * np.sin(A)) ** 2

            self.assertAlmostEqual(signal(P1, psi), 0)
            self.assertAlmostEqual(signal(P1 + np.pi / 2, -psi), 0)
            self.assertGreater(signal(-P1, -psi), 1e-4)



class TestReviewRegressions(unittest.TestCase):
    """Regressions for bugs found in the December 2026 review."""

    phi = np.linspace(0, 2 * np.pi, 72, endpoint=False)

    def test_rho_from_PSA_any_polarizer_angle(self):
        """rho_from_PSA recovers rho for polarizer angles outside (0, 90°)."""
        for m in (1.5 - 0.2j, 3.5 - 3j, 0.2 - 3.5j):
            rho = el.rho_from_m(m, np.radians(70))
            for P_deg in (30, -30, 120, 150, -60):
                with self.subTest(m=m, P=P_deg):
                    P = np.radians(P_deg)
                    signal = el.rotating_analyzer_signal_from_rho(self.phi, rho, P)
                    rho_fit, _ = el.rho_from_PSA(self.phi, signal, P)
                    self.assertAlmostEqual(rho_fit, rho, places=10)

    def test_rho_from_PSA_noisy_linear_light_is_finite(self):
        """Noise near Delta = 0 must not push arccos outside [-1, 1]."""
        np.random.seed(0)
        rho = np.exp(0.001j)
        P = np.radians(45)
        signal = el.rotating_analyzer_signal_from_rho(self.phi, rho, P, noise=0.01)
        rho_fit, _ = el.rho_from_PSA(self.phi, signal, P)
        self.assertTrue(np.isfinite(rho_fit))
        self.assertAlmostEqual(abs(rho_fit), 1, delta=0.05)

    def test_signal_from_m_average_and_shape(self):
        """The signal from m has the requested average and matches the signal from rho."""
        m, theta = 1.5 - 0.2j, np.radians(70)
        rho = el.rho_from_m(m, theta)
        for P_deg in (30, 120):
            with self.subTest(P=P_deg):
                P = np.radians(P_deg)
                signal = el.rotating_analyzer_signal_from_m(self.phi, m, theta, P, average=3)
                self.assertAlmostEqual(np.mean(signal), 3)
                expected = el.rotating_analyzer_signal_from_rho(self.phi, rho, P, average=3)
                np.testing.assert_allclose(signal, expected, atol=1e-12)

    def test_signal_with_scalar_phi(self):
        """The signal generators accept a single analyzer angle."""
        phi = 0.3
        rho = 0.5 + 0.2j
        array_value = el.rotating_analyzer_signal(np.array([phi]), 1, 0.2, 0.1)[0]
        self.assertAlmostEqual(el.rotating_analyzer_signal(phi, 1, 0.2, 0.1), array_value)
        self.assertAlmostEqual(el.RAE_from_rho(phi, rho, 0.5), el.RAE_from_rho(np.array([phi]), rho, 0.5)[0])
        self.assertAlmostEqual(
            el.rotating_analyzer_signal_from_rho(phi, rho, 0.5),
            el.rotating_analyzer_signal_from_rho(np.array([phi]), rho, 0.5)[0],
        )
        self.assertAlmostEqual(
            el.rotating_analyzer_signal_from_m(phi, 1.5, 1.0, 0.5),
            el.rotating_analyzer_signal_from_m(np.array([phi]), 1.5, 1.0, 0.5)[0],
        )

    def test_m_from_rho_input_types(self):
        """m_from_rho accepts scalars, 0-d arrays, lists and arrays."""
        rhos = [0.3 + 0.1j, 0.2 - 0.1j]
        expected = [el.m_from_rho(r, 1.0) for r in rhos]
        self.assertIsInstance(expected[0], complex)
        np.testing.assert_allclose(el.m_from_rho(rhos, 1.0), expected)
        np.testing.assert_allclose(el.m_from_rho(np.array(rhos), 1.0), expected)
        self.assertAlmostEqual(complex(el.m_from_rho(np.array(rhos[0]), 1.0)), expected[0])

    def test_m_from_rho_branch_matches_fresnel(self):
        """Both inversions return an absorbing index (Im m <= 0), even for Delta < 0."""
        for rho in (0.3 * np.exp(-2j), 0.3 * np.exp(2j), 0.5 * np.exp(-0.5j)):
            with self.subTest(rho=rho):
                m1 = el.m_from_rho(rho, 1.0)
                m2 = fresnel.ellipsometry_index(rho, 1.0)
                self.assertLessEqual(np.imag(m1), 0)
                self.assertAlmostEqual(m1, m2)


class TestIncidentMedium(unittest.TestCase):
    """The ellipsometry functions take the incident-medium index n_i, like fresnel."""

    def test_round_trip(self):
        """The round trip m -> rho -> m recovers m for an immersed sample."""
        for n_i in (1, 1.33, 1.5):
            for m in (1.5 - 0.2j, 3 - 3j, 0.2 - 3.5j):
                with self.subTest(n_i=n_i, m=m):
                    rho = el.rho_from_m(m, 1.0, n_i=n_i)
                    self.assertAlmostEqual(rho, fresnel.ellipsometry_rho(m, 1.0, n_i=n_i))
                    self.assertAlmostEqual(el.m_from_rho(rho, 1.0, n_i=n_i), m)
                    tanpsi, Delta = el.tanpsi_Delta_from_rho(rho)
                    self.assertAlmostEqual(el.m_from_tanpsi_and_Delta(tanpsi, Delta, 1.0, n_i=n_i), m)

    def test_derived_functions(self):
        """Null angles, signals and the rotating-analyzer inversion all use n_i."""
        m, n_i, theta = 1.5 - 0.2j, 1.33, np.radians(60)
        rho = el.rho_from_m(m, theta, n_i=n_i)
        P, A = el.null_angles(m, theta, n_i=n_i)[2][0]
        self.assertAlmostEqual(el.rho_from_zone_2_null_angles(P, A), rho)
        self.assertIn("n_i     = 1.3300", el.null_angles_report(m, theta, n_i=n_i))
        self.assertNotIn("n_i", el.null_angles_report(m, theta))
        phi = np.linspace(0, 2 * np.pi, 72, endpoint=False)
        P = np.radians(30)
        signal = el.rotating_analyzer_signal_from_m(phi, m, theta, P, n_i=n_i)
        np.testing.assert_allclose(signal, el.rotating_analyzer_signal_from_rho(phi, rho, P), atol=1e-12)
        m_fit, _ = el.m_from_rotating_analyzer_data(phi, signal, theta, P, n_i=n_i)
        self.assertAlmostEqual(m_fit, m)


if __name__ == "__main__":
    unittest.main()
