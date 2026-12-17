"""Unit tests for pypolar.ellipsometry.

Reference signals are built independently with Jones calculus: a polarizer,
an optional quarter-wave plate, the sample diag(r_p, r_s) and an analyzer.
Conventions follow Azzam & Bashara, *Ellipsometry and Polarized Light* (1977):
null zones 2 and 4 use C = +45 degrees and zones 1 and 3 use C = -45 degrees
(sec. 3.7), and the rotating-analyzer inversion is eqn 3.297, whose "+/-"
is the handedness ambiguity of eqn 3.296.
"""

import io
import unittest
from contextlib import redirect_stdout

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
        self.assertAlmostEqual(
            el.m_from_tanpsi_and_Delta(tanpsi, np.degrees(Delta), 70, deg=True), m, places=9
        )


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
        """Angles outside the zone print a message naming the right angle and return 0."""
        cases = (
            (el.rho_from_zone_2_null_angles, (0.1, 2.0), "Analyzer", "2.00"),
            (el.rho_from_zone_2_null_angles, (3.0, 0.5), "Polarizer", "3.00"),
            (el.rho_from_zone_4_null_angles, (-0.1, 0.5), "Analyzer", "0.50"),
            (el.rho_from_zone_4_null_angles, (1.0, -0.5), "Polarizer", "1.00"),
        )
        for func, (P, A), which, value in cases:
            buf = io.StringIO()
            with redirect_stdout(buf):
                self.assertEqual(func(P, A), 0)
            self.assertIn(which, buf.getvalue())
            self.assertIn(value, buf.getvalue())

    def test_null_angles_report(self):
        """The report lists null angles in degrees whatever unit theta_i is given in."""
        m = 1.5 - 0.2j
        report = el.null_angles_report(m, THETA_I)
        self.assertEqual(report, el.null_angles_report(m, 70, deg=True))
        self.assertIn("theta_i =    70.0°", report)
        P, A = np.degrees(el.null_angles(m, THETA_I)[2][0])
        self.assertIn("  2  %7.1f°  %7.1f°" % (P, A), report)
        Delta = np.degrees(np.angle(el.rho_from_m(m, THETA_I)))
        self.assertIn("Delta   = %7.1f°" % Delta, report)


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


if __name__ == "__main__":
    unittest.main()
