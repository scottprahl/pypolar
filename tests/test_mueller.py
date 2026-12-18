"""Additional unit tests for numeric Mueller/Stokes operators and edge cases."""

import doctest
import io
import unittest
from contextlib import redirect_stdout

import numpy as np

from pypolar import fresnel
from pypolar import jones
from pypolar import mueller


class TestMuellerOperators(unittest.TestCase):
    """Test Mueller matrix operators beyond the basic stokes tests."""

    def test_basic_component_operators(self):
        """Attenuator, mirror, rotation, and wave-plate wrapper behavior."""
        t = 0.23
        self.assertTrue(np.allclose(mueller.op_attenuator(t), t * np.eye(4)))
        self.assertTrue(np.allclose(mueller.op_attenuator(0.01), 0.01 * np.eye(4)))
        self.assertTrue(np.allclose(mueller.op_mirror(), np.diag([1, 1, -1, -1])))

        theta = 0.31
        rot = mueller.op_rotation(theta)
        self.assertTrue(np.allclose(rot @ mueller.op_rotation(-theta), np.eye(4)))

        self.assertTrue(np.allclose(mueller.op_quarter_wave_plate(theta), mueller.op_retarder(theta, np.pi / 2)))
        self.assertTrue(np.allclose(mueller.op_half_wave_plate(theta), mueller.op_retarder(theta, np.pi)))

    def test_linear_polarizer_action(self):
        """Linear polarizer should pass aligned states and block orthogonal states."""
        H = mueller.stokes_horizontal()
        V = mueller.stokes_vertical()
        P0 = mueller.op_linear_polarizer(0)
        P90 = mueller.op_linear_polarizer(np.pi / 2)
        self.assertTrue(np.allclose(P0 @ H, H))
        self.assertTrue(np.allclose(P0 @ V, np.zeros(4)))
        self.assertTrue(np.allclose(P90 @ V, V))
        self.assertTrue(np.allclose(P90 @ H, np.zeros(4)))

    def test_fresnel_operators_at_normal_incidence(self):
        """Fresnel Mueller operators should match expected normal-incidence coefficients."""
        m = 1.5
        theta = 0.0
        R = fresnel.R_par(m, theta)

        M_ref = mueller.op_fresnel_reflection(m, theta)
        self.assertTrue(np.allclose(M_ref, np.diag([R, R, -R, -R])))

        M_trn = mueller.op_fresnel_transmission(m, theta)
        self.assertTrue(np.allclose(M_trn, 4 * m / (m + 1) ** 2 * np.eye(4)))  # transmitted power, R + T = 1

    def test_fresnel_transmission_complex_index_is_real_matrix(self):
        """Transmission Mueller matrix entries should remain real-valued."""
        M = mueller.op_fresnel_transmission(1.5 - 0.1j, np.radians(30))
        self.assertTrue(np.isrealobj(M))

    def test_fresnel_operators_match_jones_conversion(self):
        """Numeric Fresnel Mueller operators should match Jones-to-Mueller conversion."""
        cases = [
            (1.5, np.radians(30), 1.0),
            (1.5 - 0.1j, np.radians(30), 1.0),
            (1.5, np.radians(60), 1.0),
            (1.33, np.radians(45), 1.5),
        ]
        for m, theta, n_i in cases:
            self.assertTrue(
                np.allclose(
                    mueller.op_fresnel_reflection(m, theta, n_i=n_i),
                    jones.jones_op_to_mueller_op(jones.op_fresnel_reflection(m, theta, n_i=n_i)),
                )
            )

    def test_fresnel_transmission_is_scaled_jones_conversion(self):
        """For a real index M_T is the Jones conversion times m cos(theta_t) / (n_i cos(theta_i))."""
        for m, theta, n_i in ((1.5, np.radians(30), 1.0), (1.5, np.radians(60), 1.0), (1.33, np.radians(45), 1.5)):
            f = m * np.cos(np.arcsin(n_i * np.sin(theta) / m)) / (n_i * np.cos(theta))
            np.testing.assert_allclose(
                mueller.op_fresnel_transmission(m, theta, n_i=n_i),
                f * jones.jones_op_to_mueller_op(jones.op_fresnel_transmission(m, theta, n_i=n_i)),
            )

    def test_fresnel_transmission_is_power(self):
        """M_T acts on power: R + T = 1 for every input polarization, and T = 0 beyond the critical angle."""
        cases = [(1.5, 0.3, 1), (1.5 - 0.2j, 1.0, 1), (1.33, np.radians(45), 1.5), (1, np.radians(60), 1.5)]
        for m, theta, n_i in cases:
            T = mueller.op_fresnel_transmission(m, theta, n_i=n_i)
            R = mueller.op_fresnel_reflection(m, theta, n_i=n_i)
            self.assertAlmostEqual(T[0, 0], fresnel.T_unpolarized(m, theta, n_i))
            self.assertAlmostEqual(T[0, 1], (fresnel.T_par(m, theta, n_i) - fresnel.T_per(m, theta, n_i)) / 2)
            for S in (mueller.stokes_horizontal(), mueller.stokes_vertical(), mueller.stokes_right_circular()):
                self.assertAlmostEqual((R @ S)[0] + (T @ S)[0], 1)
        np.testing.assert_allclose(mueller.op_fresnel_transmission(1, np.radians(60), n_i=1.5), 0, atol=1e-15)


class TestMuellerStokesConstructors(unittest.TestCase):
    """Test additional stokes constructors and edge paths."""

    def test_stokes_components_scalar_and_array(self):
        """Explicit component constructor should support scalar and broadcasted array inputs."""
        S = mueller.stokes_components(1.0, 0.2, -0.3, 0.4)
        self.assertTrue(np.allclose(S, np.array([1.0, 0.2, -0.3, 0.4])))

        I = np.array([1.0, 2.0])  # noqa: E741
        Q = np.array([0.0, 0.1])
        U = 0.5
        V = np.array([0.0, -0.2])
        SS = mueller.stokes_components(I, Q, U, V)
        expected = np.array([[1.0, 0.0, 0.5, 0.0], [2.0, 0.1, 0.5, -0.2]])
        self.assertEqual(SS.shape, (2, 4))
        self.assertTrue(np.allclose(SS, expected))

    def test_stokes_ellipsometry_scalar_and_array(self):
        """Ellipsometry constructor should support scalar and vector inputs."""
        S = mueller.stokes_ellipsometry(1.0, 0.0)
        self.assertTrue(np.allclose(S, np.array([1.0, 0.0, 1.0, 0.0])))

        tanpsi = np.array([1.0, 2.0, 0.5])
        Delta = np.array([0.0, 0.3, -0.7])
        SS = mueller.stokes_ellipsometry(tanpsi, Delta)
        self.assertEqual(SS.shape, (3, 4))
        self.assertTrue(np.allclose(SS[:, 0], np.ones(3)))

    def test_stokes_elliptical_scalar_and_array(self):
        """Elliptical constructor should support scalar and array DOP paths."""
        self.assertTrue(np.allclose(mueller.stokes_elliptical(0, 0, 0), mueller.stokes_unpolarized()))
        self.assertTrue(np.allclose(mueller.stokes_elliptical(1, 0, 0), mueller.stokes_horizontal()))

        dop = np.array([0.0, 1.0])
        S = mueller.stokes_elliptical(dop, 0.0, 0.0)
        self.assertEqual(S.shape, (2, 4))
        self.assertTrue(np.allclose(S[0], mueller.stokes_unpolarized()))
        self.assertTrue(np.allclose(S[1], mueller.stokes_horizontal()))

    def test_degree_of_polarization_zero_intensity_edge(self):
        """Zero-intensity stokes vectors should return zero DOP."""
        self.assertEqual(mueller.degree_of_polarization(np.array([0.0, 1.0, 2.0, 3.0])), 0)
        SS = np.array([[0.0, 1.0, 2.0, 3.0], [1.0, 1.0, 0.0, 0.0]])
        dop = mueller.degree_of_polarization(SS)
        self.assertTrue(np.allclose(dop, np.array([0.0, 1.0])))

    def test_ellipse_helpers_known_states(self):
        """Orientation/ellipticity/axes helpers should match known canonical states."""
        H = mueller.stokes_horizontal()
        self.assertAlmostEqual(mueller.ellipse_orientation(H), 0.0)
        self.assertAlmostEqual(mueller.ellipticity_angle(H), 0.0)
        A, B = mueller.ellipse_axes(H)
        self.assertAlmostEqual(A, 1.0)
        self.assertAlmostEqual(B, 0.0)

        V = mueller.stokes_vertical()
        self.assertAlmostEqual(mueller.ellipse_orientation(V), np.pi / 2)

        R = mueller.stokes_right_circular()
        self.assertAlmostEqual(mueller.ellipticity_angle(R), np.pi / 4)
        A, B = mueller.ellipse_axes(R)
        self.assertAlmostEqual(A, np.sqrt(0.5))
        self.assertAlmostEqual(B, np.sqrt(0.5))


class TestMuellerConversions(unittest.TestCase):
    """Test conversion helpers and edge handling."""

    def test_stokes_to_jones_edges(self):
        """Cover scalar edge paths, shape validation, and alternate-sign branch."""
        self.assertTrue(np.allclose(mueller.stokes_to_jones(np.array([0.0, 0.0, 0.0, 0.0])), np.array([0.0, 0.0])))
        self.assertTrue(np.allclose(mueller.stokes_to_jones(mueller.stokes_vertical()), np.array([0.0, 1.0])))

        bad = np.ones((2, 3))
        with self.assertRaises(ValueError):
            mueller.stokes_to_jones(bad)

        prev = jones.alternate_sign_convention
        S = mueller.stokes_right_circular()
        try:
            jones.use_alternate_convention(False)
            J1 = mueller.stokes_to_jones(S)
            jones.use_alternate_convention(True)
            J2 = mueller.stokes_to_jones(S)
            self.assertTrue(np.allclose(J2, np.conjugate(J1)))
        finally:
            jones.use_alternate_convention(prev)

    def test_mueller_to_jones_known_matrices(self):
        """Known Mueller matrices should map to expected Jones matrices."""
        JJ = mueller.mueller_to_jones(np.eye(4))
        self.assertTrue(np.allclose(JJ, np.eye(2)))

        MM = np.diag([1, 1, -1, -1])
        JJ = mueller.mueller_to_jones(MM)
        self.assertAlmostEqual(JJ[0, 0], 1.0)
        self.assertAlmostEqual(JJ[0, 1], 0.0)
        self.assertAlmostEqual(JJ[1, 0], 0.0)
        self.assertAlmostEqual(JJ[1, 1], -1.0)

    def test_interpret_descriptive_output_and_error_path(self):
        """Interpret should return a useful summary string and report malformed inputs."""
        s = mueller.interpret(mueller.stokes_horizontal())
        self.assertIsInstance(s, str)
        self.assertIn("I = 1\n", s)
        self.assertIn("Q = 1\n", s)
        self.assertIn("Degree of polarization = 1.0000", s)
        self.assertIn("Fully polarized light", s)
        self.assertIn("Linear polarization at 0.0° CCW from x-axis", s)

        bad = mueller.interpret(np.array([1.0, 2.0, 3.0]))
        self.assertIsInstance(bad, str)
        self.assertIn("Malformed input:", bad)

    def test_interpret_classification_branches(self):
        """Interpret should classify unpolarized, circular, elliptical, and dark states."""
        s_un = mueller.interpret(mueller.stokes_unpolarized())
        s_rcp = mueller.interpret(mueller.stokes_right_circular())
        s_lcp = mueller.interpret(mueller.stokes_left_circular())
        s_part = mueller.interpret(mueller.stokes_elliptical(0.6, 0.3, 0.2))
        s_dark = mueller.interpret(np.zeros(4))

        self.assertIn("Unpolarized light", s_un)
        self.assertIn("Right circular polarization", s_rcp)
        self.assertIn("Left circular polarization", s_lcp)
        self.assertIn("Partially polarized:", s_part)
        self.assertIn("Right elliptical polarization", s_part)
        self.assertIn("ellipticity angle =", s_part)
        self.assertIn("No light (zero intensity)", s_dark)

    def test_interpret_rejects_unphysical_stokes_vectors(self):
        """Interpret should explicitly report physically impossible Stokes vectors."""
        s_bad = mueller.interpret(np.array([1.0, 2.0, 0.0, 0.0]))
        self.assertIsInstance(s_bad, str)
        self.assertIn("Physically impossible Stokes vector", s_bad)
        self.assertIn("exceeds I", s_bad)

        bad_complex = mueller.interpret(np.array([1.0 + 1j, 0.0, 0.0, 0.0]))
        self.assertIsInstance(bad_complex, str)
        self.assertIn("Malformed input:", bad_complex)
        self.assertIn("non-zero imaginary parts", bad_complex)

    def test_interpret_mueller_matrix_admissibility_checks(self):
        """Interpret should run basic admissibility diagnostics for 4x4 Mueller input."""
        s_ok = mueller.interpret(np.eye(4))
        self.assertIn("Mueller matrix", s_ok)
        self.assertIn("Physically realizable", s_ok)

        M_bad = np.eye(4)
        M_bad[0, 1] = 2.0
        s_bad = mueller.interpret(M_bad)
        self.assertIn("WARNING: matrix is not physically realizable", s_bad)
        self.assertIn("Diattenuation > 1", s_bad)

    def test_interpret_has_no_stdout_side_effects(self):
        """Interpret should return text without printing it."""
        buf = io.StringIO()
        with redirect_stdout(buf):
            _ = mueller.interpret(mueller.stokes_horizontal())
        self.assertEqual(buf.getvalue(), "")


class TestInterpretEdgeCases(unittest.TestCase):
    """mueller.interpret() diagnostics for unusual input."""

    def test_nearly_real_input_is_accepted(self):
        """Imaginary parts below round-off are dropped."""
        self.assertIn("Unpolarized", mueller.interpret(np.array([1, 0, 0, 0], dtype=complex) + 1e-15j))

    def test_non_numeric_and_non_finite(self):
        """Strings and NaN are reported as malformed."""
        self.assertIn("numeric", mueller.interpret(["a", "b", "c", "d"]))
        self.assertIn("NaN", mueller.interpret([1, np.nan, 0, 0]))

    def test_impossible_stokes_vectors(self):
        """Negative intensity and polarization without intensity are impossible."""
        self.assertIn("intensity I must be >= 0", mueller.interpret([-1, 0, 0, 0]))
        self.assertIn("zero intensity", mueller.interpret([0, 0.5, 0, 0]))

    def test_left_elliptical(self):
        """Negative V and non-circular state is left elliptical."""
        S = mueller.stokes_elliptical(1, 0.3, -0.2)
        self.assertIn("Left elliptical", mueller.interpret(S))

    def test_mueller_matrix_warnings(self):
        """Unphysical Mueller matrices produce the matching warnings."""
        buf = io.StringIO()
        with redirect_stdout(buf):
            negative = mueller.interpret(-np.eye(4))
            zero_m00 = mueller.interpret(np.diag([0, 1, 0, 0]))
            polarizance = mueller.interpret(np.array([[1, 0, 0, 0], [2, 0, 0, 0], [0, 0, 0, 0], [0, 0, 0, 0]]))
        self.assertIn("M[0,0] is negative", negative)
        self.assertIn("M[0,0] is zero while other entries are non-zero", zero_m00)
        self.assertIn("Polarizance > 1", polarizance)
        with redirect_stdout(buf):
            zero = mueller.interpret(np.zeros((4, 4)))
        self.assertNotIn("WARNING", zero)
        self.assertIn("Zero matrix: blocks all light", zero)


class TestStokesEllipsometry(unittest.TestCase):
    """stokes_ellipsometry agrees with the Stokes vector of field_ellipsometry."""

    def test_matches_jones(self):
        """Same state built two ways, scalar and array input."""
        for tanpsi, Delta in ((0.5, 0.3), (2.0, -1.2), (1.0, 2.5)):
            S = jones.jones_to_stokes(jones.field_ellipsometry(tanpsi, Delta))
            np.testing.assert_allclose(mueller.stokes_ellipsometry(tanpsi, Delta), S / S[0], atol=1e-12)
        got = mueller.stokes_ellipsometry(np.array([0.5, 2.0]), np.array([0.3, -1.2]))
        np.testing.assert_allclose(got[1], mueller.stokes_ellipsometry(2.0, -1.2), atol=1e-12)


class TestGoldsteinAppendices(unittest.TestCase):
    """Goldstein, Polarized Light (2003), Appendices A and B.

    His Stokes vectors, Mueller matrices and Jones retarder (B.9, B.10) agree with the default
    convention; his circular Jones vectors (A.5, A.6) are those of the alternate convention.
    """

    def tearDown(self):
        """Restore the default convention."""
        jones.use_alternate_convention(False)

    def test_stokes_vectors(self):
        """A.1-A.6 Stokes vectors."""
        cases = [
            (mueller.stokes_horizontal(), [1, 1, 0, 0]),
            (mueller.stokes_vertical(), [1, -1, 0, 0]),
            (mueller.stokes_linear(np.pi / 4), [1, 0, 1, 0]),
            (mueller.stokes_linear(-np.pi / 4), [1, 0, -1, 0]),
            (mueller.stokes_right_circular(), [1, 0, 0, 1]),
            (mueller.stokes_left_circular(), [1, 0, 0, -1]),
        ]
        for got, want in cases:
            np.testing.assert_allclose(got, want, atol=1e-15)

    def test_circular_jones_vectors_alternate(self):
        """A.5 right circular is [1, -i]/sqrt(2) and A.6 left is [1, i]/sqrt(2) in the alternate convention."""
        jones.use_alternate_convention(True)
        np.testing.assert_allclose(jones.field_right_circular(), np.array([1, -1j]) / np.sqrt(2))
        np.testing.assert_allclose(jones.field_left_circular(), np.array([1, 1j]) / np.sqrt(2))

    def test_jones_retarder(self):
        """B.9 retarder with fast axis theta (up to global phase) and B.10 quarter-wave plate at 0."""
        th, de = 0.37, 0.81
        c, s, e = np.cos(th), np.sin(th), np.exp(1j * de)
        want = np.array([[e * c * c + s * s, (e - 1) * s * c], [(e - 1) * s * c, e * s * s + c * c]])
        got = jones.op_retarder(th, de)
        np.testing.assert_allclose(got * want[0, 0] / got[0, 0], want, atol=1e-12)
        np.testing.assert_allclose(jones.op_quarter_wave_plate(0), np.diag(np.exp([1j * np.pi / 4, -1j * np.pi / 4])))

    def test_mueller_matrices(self):
        """B.15-B.17 and B.20-B.22 (B.14 is misprinted: its last element should be 0)."""
        th, de = 0.37, 0.81
        C, S, cd, sd = np.cos(2 * th), np.sin(2 * th), np.cos(de), np.sin(de)
        B20 = [
            [1, 0, 0, 0],
            [0, C * C + S * S * cd, (1 - cd) * S * C, -S * sd],
            [0, (1 - cd) * S * C, S * S + C * C * cd, C * sd],
            [0, S * sd, -C * sd, cd],
        ]
        cases = [
            (mueller.op_linear_polarizer(0), np.array([[1, 1, 0, 0], [1, 1, 0, 0], [0, 0, 0, 0], [0, 0, 0, 0]]) / 2),
            (mueller.op_linear_polarizer(np.pi / 2), np.array([[1, -1, 0, 0], [-1, 1, 0, 0], [0] * 4, [0] * 4]) / 2),
            (mueller.op_linear_polarizer(np.pi / 4), np.array([[1, 0, 1, 0], [0] * 4, [1, 0, 1, 0], [0] * 4]) / 2),
            (mueller.op_retarder(th, de), B20),
            (mueller.op_quarter_wave_plate(0), [[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 0, 1], [0, 0, -1, 0]]),
            (mueller.op_half_wave_plate(np.pi / 4), np.diag([1, -1, 1, -1])),
        ]
        for got, want in cases:
            np.testing.assert_allclose(got, want, atol=1e-12)


class TestCollettFieldGuide(unittest.TestCase):
    """Collett, Field Guide to Polarization (2005).

    His Jones calculus (pp. 57-61), Stokes vectors (pp. 13-14), rotator (p. 22) and Fresnel
    Mueller matrices (pp. 42-43) agree with pypolar.  His Mueller wave plate (p. 20) is the
    transpose of the one his own Jones wave plate gives, so it is not tested.
    """

    def test_jones_calculus(self):
        """RCP = [1, i]/sqrt(2); wave plate diag(e^{i phi/2}, e^{-i phi/2}); a QWP turns L-45P into RCP."""
        np.testing.assert_allclose(jones.field_right_circular(), np.array([1, 1j]) / np.sqrt(2))
        np.testing.assert_allclose(jones.op_retarder(0, 0.81), np.diag(np.exp([0.405j, -0.405j])))
        out = jones.op_quarter_wave_plate(0) @ np.array([1, -1])
        np.testing.assert_allclose(out / out[0], [1, 1j])
        th = 0.37
        np.testing.assert_allclose(jones.op_rotation(th), [[np.cos(th), np.sin(th)], [-np.sin(th), np.cos(th)]])

    def test_stokes_from_fields(self):
        """S3 = i(Ex Ey* - Ey Ex*), positive for right circular light."""
        Ex, Ey = 0.6 * np.exp(0.3j), 0.8 * np.exp(1.1j)
        S3 = np.real(1j * (Ex * np.conj(Ey) - Ey * np.conj(Ex)))
        self.assertAlmostEqual(jones.jones_to_stokes(np.array([Ex, Ey]))[3], S3)

    def test_fresnel_mueller_matrices(self):
        """M_R and M_T at an air-glass interface.  Collett puts s along x, so swap x and y to compare."""
        n, i = 1.5, 0.7
        r = np.arcsin(np.sin(i) / n)
        am, ap = i - r, i + r
        cm, cp = np.cos(am) ** 2, np.cos(ap) ** 2
        fR = 0.5 * (np.tan(am) / np.sin(ap)) ** 2
        fT = 0.5 * np.sin(2 * i) * np.sin(2 * r) / (np.sin(ap) * np.cos(am)) ** 2
        k = -2 * np.cos(am) * np.cos(ap)
        MR = fR * np.array([[cm + cp, cm - cp, 0, 0], [cm - cp, cm + cp, 0, 0], [0, 0, k, 0], [0, 0, 0, k]])
        q = 2 * np.cos(am)
        MT = fT * np.array([[cm + 1, cm - 1, 0, 0], [cm - 1, cm + 1, 0, 0], [0, 0, q, 0], [0, 0, 0, q]])
        swap = np.diag([1, -1, 1, -1])
        np.testing.assert_allclose(swap @ mueller.op_fresnel_reflection(n, i) @ swap, MR, atol=1e-12)
        np.testing.assert_allclose(swap @ mueller.op_fresnel_transmission(n, i) @ swap, MT, atol=1e-12)


class TestShurcliffTables(unittest.TestCase):
    """Shurcliff, Polarized Light (1962): Table 2.1 and Appendix 2.

    His wave is exp(i(wt - kz)) and right-handed means phi_y - phi_x > 0, as in pypolar.
    """

    def test_table_2_1(self):
        """Jones vectors and their Stokes vectors."""
        rows = [
            ([-1j, 1], [1, 0, 0, 1]),  # right circular
            ([1j, 1], [1, 0, 0, -1]),  # left circular
            ([-1j, 0.5], [1, 0.6, 0, 0.8]),  # right elliptical, azimuth 0, b/a = 1/2
            ([-0.5j, 1], [1, -0.6, 0, 0.8]),  # right elliptical, azimuth 90
        ]
        for j, want in rows:
            j = np.array(j) / np.linalg.norm(j)
            np.testing.assert_allclose(jones.jones_to_stokes(j), want, atol=1e-12)
        J = jones.field_elliptical(0, np.arctan(0.5))  # same state as his [-i, 1/2]
        self.assertAlmostEqual(J[1] / J[0], 0.5j)

    def test_quarter_wave_plates(self):
        """Mueller and Jones matrices for a quarter-wave plate with fast axis at rho (Appendix 2, p. 168-169)."""
        P, Q, r2 = np.exp(1j * np.pi / 4), np.exp(-1j * np.pi / 4), np.sqrt(2)
        rho = 0.37
        C1, S1, C2, S2 = np.cos(rho), np.sin(rho), np.cos(2 * rho), np.sin(2 * rho)
        want_M = [[1, 0, 0, 0], [0, C2 * C2, C2 * S2, -S2], [0, C2 * S2, S2 * S2, C2], [0, S2, -C2, 0]]
        want_J = [[C1 * C1 * P + S1 * S1 * Q, r2 * 1j * C1 * S1], [r2 * 1j * C1 * S1, C1 * C1 * Q + S1 * S1 * P]]
        np.testing.assert_allclose(mueller.op_quarter_wave_plate(rho), want_M, atol=1e-12)
        np.testing.assert_allclose(jones.op_quarter_wave_plate(rho), want_J, atol=1e-12)

    def test_linear_retarder_any_delta(self):
        """General linear retarder in terms of D = M sin(delta/2), E = C sin(delta/2), G = cos(delta/2)."""
        rho, de = 0.37, 0.81
        D, E, G = np.cos(2 * rho) * np.sin(de / 2), np.sin(2 * rho) * np.sin(de / 2), np.cos(de / 2)
        want = [
            [1, 0, 0, 0],
            [0, D * D - E * E + G * G, 2 * D * E, -2 * E * G],
            [0, 2 * D * E, -D * D + E * E + G * G, 2 * D * G],
            [0, 2 * E * G, -2 * D * G, 2 * G * G - 1],
        ]
        np.testing.assert_allclose(mueller.op_retarder(rho, de), want, atol=1e-12)
        c, s, ep, em = np.cos(rho), np.sin(rho), np.exp(0.5j * de), np.exp(-0.5j * de)
        off = 2j * c * s * np.sin(de / 2)
        want_J = [[c * c * ep + s * s * em, off], [off, c * c * em + s * s * ep]]
        np.testing.assert_allclose(jones.op_retarder(rho, de), want_J, atol=1e-12)

    def test_circular_retarders_are_rotations(self):
        """A right (left) circular retarder of retardance delta is op_rotation(+delta/2) (op_rotation(-delta/2))."""
        de = 0.81
        c, s = np.cos(de / 2), np.sin(de / 2)
        np.testing.assert_allclose(jones.op_rotation(de / 2), [[c, s], [-s, c]])
        np.testing.assert_allclose(
            mueller.op_rotation(de / 2),
            [[1, 0, 0, 0], [0, np.cos(de), np.sin(de), 0], [0, -np.sin(de), np.cos(de), 0], [0, 0, 0, 1]],
            atol=1e-12,
        )

    def test_inhomogeneous_circular_polarizer(self):
        """A horizontal polarizer followed by a QWP at 45 degrees makes right circular light."""
        Mm = mueller.op_quarter_wave_plate(np.pi / 4) @ mueller.op_linear_polarizer(0)
        np.testing.assert_allclose(Mm, np.array([[1, 1, 0, 0], [0] * 4, [0] * 4, [1, 1, 0, 0]]) / 2, atol=1e-12)


class TestHechtTables(unittest.TestCase):
    """Hecht, Optics (4th ed., 2002), chapters 4 and 8.

    Hecht writes cos(kz - wt + eps), so pypolar's phase is -eps and his complex Jones vectors and
    matrices are pypolar's alternate convention.  His Stokes vectors and Mueller matrices match the default.
    """

    def test_table_8_5_stokes(self):
        """Stokes vectors for H, V, +45, -45, R and L."""
        rows = [
            (jones.field_horizontal(), [1, 1, 0, 0]),
            (jones.field_vertical(), [1, -1, 0, 0]),
            (jones.field_linear(np.pi / 4), [1, 0, 1, 0]),
            (jones.field_linear(-np.pi / 4), [1, 0, -1, 0]),
            (jones.field_right_circular(), [1, 0, 0, 1]),
            (jones.field_left_circular(), [1, 0, 0, -1]),
        ]
        for J, S in rows:
            np.testing.assert_allclose(jones.jones_to_stokes(J), S, atol=1e-12)

    def test_right_circular_eps(self):
        """Right circular light has eps = -pi/2 (eqns 8.6-8.8), so S3 = -2 E0x E0y sin(eps), not eqn 8.46d."""
        for eps in (-np.pi / 2, np.pi / 2, 0.7):
            J = np.array([1, np.exp(-1j * eps)]) / np.sqrt(2)
            self.assertAlmostEqual(jones.jones_to_stokes(J)[3], -np.sin(eps))
        np.testing.assert_allclose(np.array([1, np.exp(1j * np.pi / 2)]) / np.sqrt(2), jones.field_right_circular())

    def test_table_8_6_jones_alternate(self):
        """Circular states and quarter-wave plates in the alternate convention, and the example on p. 377."""
        r2 = np.sqrt(2)
        jones.use_alternate_convention(True)
        try:
            np.testing.assert_allclose(jones.field_right_circular(), [1 / r2, -1j / r2])
            np.testing.assert_allclose(jones.field_left_circular(), [1 / r2, 1j / r2])
            Q = jones.op_quarter_wave_plate(np.pi / 2)
            np.testing.assert_allclose(Q, np.exp(1j * np.pi / 4) * np.diag([1, -1j]), atol=1e-12)
            E = Q @ np.array([1, 1])
            np.testing.assert_allclose(E / E[0], [1, -1j], atol=1e-12)
            E = Q @ Q @ np.array([1, 1])
            np.testing.assert_allclose(E / E[0], [1, -1], atol=1e-12)
        finally:
            jones.use_alternate_convention(False)

    def test_table_8_6_mueller(self):
        """Mueller matrices for polarizers, quarter-wave plates and the example on p. 378."""
        np.testing.assert_allclose(
            mueller.op_quarter_wave_plate(np.pi / 2),
            [[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 0, -1], [0, 0, 1, 0]],
            atol=1e-12,
        )
        np.testing.assert_allclose(
            mueller.op_quarter_wave_plate(0), [[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 0, 1], [0, 0, -1, 0]], atol=1e-12
        )
        np.testing.assert_allclose(
            mueller.op_linear_polarizer(np.pi / 4),
            np.array([[1, 0, 1, 0], [0] * 4, [1, 0, 1, 0], [0] * 4]) / 2,
            atol=1e-12,
        )
        np.testing.assert_allclose(mueller.op_quarter_wave_plate(np.pi / 2) @ [4, 2, 0, 3], [4, 2, -3, 0], atol=1e-12)
        right = np.array([[1, -1j], [1j, 1]]) / 2  # conjugate of Hecht's homogeneous right circular polarizer
        want = np.array([[1, 0, 0, 1], [0] * 4, [0] * 4, [1, 0, 0, 1]]) / 2
        np.testing.assert_allclose(jones.jones_op_to_mueller_op(right), want, atol=1e-12)

    def test_fresnel_chapter_4(self):
        """Eqns 4.34-4.47 and the internal-reflection phase shifts of fig. 4.44."""
        self.assertAlmostEqual(fresnel.r_par_amplitude(1.5, 0), 0.2)
        self.assertAlmostEqual(fresnel.r_per_amplitude(1.5, 0), -0.2)
        m = 1 / 1.5
        self.assertAlmostEqual(np.angle(fresnel.r_par_amplitude(m, np.radians(30))), np.pi)
        self.assertAlmostEqual(np.angle(fresnel.r_par_amplitude(m, np.radians(40))), 0)
        th = np.radians(np.linspace(42, 89, 471))
        d_par = np.angle(fresnel.r_par_amplitude(m, th))
        d_per = np.angle(fresnel.r_per_amplitude(m, th))
        self.assertTrue(np.all(d_par > d_per) and np.all(d_per > 0))
        self.assertAlmostEqual(np.degrees(np.max(d_par - d_per)), 45.2, delta=0.1)


class TestFowlesTables(unittest.TestCase):
    """Fowles, Introduction to Modern Optics (2nd ed., 1975), chapter 2.

    Fowles uses exp(i(kz - wt)), so his Jones calculus is pypolar's alternate convention.  His r_p
    (eqn 2.55) is -r_par, but his reflection matrix diag(-r_p, r_s) (eqn 2.73) is op_fresnel_reflection.
    """

    @staticmethod
    def _fowles_r(n, th):
        """Eqns 2.58 and 2.59, with eqns 2.62 and 2.63 (the +i root) beyond the critical angle."""
        c = np.cos(th)
        q = np.sqrt(n * n - np.sin(th) ** 2 + 0j)
        return (c - q) / (c + q), (-n * n * c + q) / (n * n * c + q)

    def test_table_2_1(self):
        """Circular states, polarizers, half-wave and axis-aligned quarter-wave plates."""
        r2 = np.sqrt(2)
        jones.use_alternate_convention(True)
        try:
            np.testing.assert_allclose(jones.field_right_circular(), [1 / r2, -1j / r2])
            np.testing.assert_allclose(jones.field_left_circular(), [1 / r2, 1j / r2])
            for theta, want in ((np.pi / 2, np.diag([1, -1j])), (0, np.diag([1, 1j]))):
                Q = jones.op_quarter_wave_plate(theta)
                np.testing.assert_allclose(Q / Q[0, 0], want, atol=1e-12)
            for theta in (0, np.pi / 2):
                H = jones.op_half_wave_plate(theta)
                np.testing.assert_allclose(H / H[0, 0], np.diag([1, -1]), atol=1e-12)
            np.testing.assert_allclose(jones.op_linear_polarizer(np.pi / 4), np.array([[1, 1], [1, 1]]) / 2, atol=1e-12)
            E = jones.op_quarter_wave_plate(0) @ np.array([1, 1])
            np.testing.assert_allclose(E / E[0], [1, 1j], atol=1e-12)  # p. 36: left circular
        finally:
            jones.use_alternate_convention(False)

    def test_table_2_1_qwp_45_signs_swapped(self):
        """His +45 entry [[1, i], [i, 1]] / sqrt(2) is really the plate with its fast axis at -45."""
        jones.use_alternate_convention(True)
        try:
            for theta, sign in ((np.pi / 4, -1), (-np.pi / 4, 1)):
                Q = jones.op_quarter_wave_plate(theta)
                np.testing.assert_allclose(Q / Q[0, 0], [[1, sign * 1j], [sign * 1j, 1]], atol=1e-12)
            fast_h = np.diag([1, 1j])  # his own fast-horizontal entry, rotated to +45
            Q = jones.op_rotation(-np.pi / 4) @ fast_h @ jones.op_rotation(np.pi / 4)
            np.testing.assert_allclose(Q / Q[0, 0], [[1, -1j], [-1j, 1]], atol=1e-12)
        finally:
            jones.use_alternate_convention(False)

    def test_fresnel_section_2_7(self):
        """r_s (2.58) is r_per, r_p (2.59) is -r_par, and both are (1 - n)/(1 + n) at normal incidence."""
        for n, deg in ((1.5, 0), (1.5, 30), (1.5, 70), (1 / 1.5, 20)):
            th = np.radians(deg)
            rs, rp = self._fowles_r(n, th)
            self.assertAlmostEqual(rs, fresnel.r_per_amplitude(n, th))
            self.assertAlmostEqual(-rp, fresnel.r_par_amplitude(n, th))
        self.assertAlmostEqual(self._fowles_r(1.5, 0)[1], -0.2)

    def test_total_internal_reflection_2_10_and_2_11(self):
        """Eqns 2.62-2.73: alternate-convention op_fresnel_reflection and the relative phase of eqn 2.72."""
        n = 1 / 1.5
        jones.use_alternate_convention(True)
        try:
            for deg in (45, 54, 60):
                th = np.radians(deg)
                rs, rp = self._fowles_r(n, th)
                np.testing.assert_allclose(jones.op_fresnel_reflection(n, th), np.diag([-rp, rs]), atol=1e-12)
                c, q = np.cos(th), np.sqrt(np.sin(th) ** 2 - n * n)
                D = 2 * np.arctan(c * q / np.sin(th) ** 2)
                self.assertAlmostEqual(np.exp(1j * D), fresnel.r_par_amplitude(n, th) / fresnel.r_per_amplitude(n, th))
            E = jones.op_fresnel_reflection(1.5, 0) @ jones.field_right_circular()
            np.testing.assert_allclose(E / E[0], [1, 1j], atol=1e-12)  # p. 53: right becomes left
        finally:
            jones.use_alternate_convention(False)


class TestKligerTables(unittest.TestCase):
    """Kliger, Lewis and Randall, Polarized Light in Optics and Spectroscopy (1990), chapter 4 and appendices.

    Kliger uses exp(i(wt + phi)), right circular phi_y = phi_x + pi/2 and V = I_rcp - I_lcp, as pypolar does.
    """

    @staticmethod
    def _elliptical_retarder(rho, omega, delta):
        """Jones matrix with fast eigenvector of azimuth rho and ellipticity tan(omega) (p. 283, general form)."""
        m = jones.op_rotation(-rho) @ np.array([np.cos(omega), 1j * np.sin(omega)])
        n = np.array([-np.conj(m[1]), np.conj(m[0])])
        return np.exp(0.5j * delta) * np.outer(m, m.conj()) + np.exp(-0.5j * delta) * np.outer(n, n.conj())

    def test_appendix_a(self):
        """Stokes vector, azimuth and ellipticity tan(omega) for the tabulated Jones vectors."""
        r2, r3, r6 = np.sqrt(2), np.sqrt(3), np.sqrt(6)
        rows = [
            ([r3, 1], [1, 0.5, r3 / 2, 0], 30, 0),
            ([1, -r3], [1, -0.5, -r3 / 2, 0], -60, 0),
            ([1, 1j], [1, 0, 0, 1], None, 1),
            ([2, -1j], [1, 0.6, 0, -0.8], 0, -0.5),
            ([1, 2j], [1, -0.6, 0, 0.8], 90, 0.5),
            ([2 / r2, 1 + 1j], [1, 0, r2 / 2, r2 / 2], 45, 0.414),
            ([r6, 1 + 1j], [1, 0.5, r6 / 4, r6 / 4], 25.38, 0.342),
            ([2 / r6, -1 - 1j], [1, -0.5, -r6 / 4, -r6 / 4], -64.62, -0.342),
        ]
        for j, S, alpha, tan_omega in rows:
            J = np.array(j, dtype=complex) / np.linalg.norm(j)
            np.testing.assert_allclose(jones.jones_to_stokes(J), S, atol=1e-12)
            self.assertAlmostEqual(np.tan(jones.ellipticity_angle(J)), tan_omega, delta=1e-3)
            if alpha is not None:
                az = (np.degrees(jones.ellipse_azimuth(J)) + 90) % 180 - 90
                self.assertAlmostEqual(abs(az), abs(alpha), delta=0.01)

    def test_jones_chapter_4(self):
        """Linear retarder (4.39, 4.40), rotation S (4.27), circular polarizer (4.52) and retarder (4.53)."""
        de = 0.9
        np.testing.assert_allclose(jones.op_retarder(0, de), np.diag([np.exp(0.5j * de), np.exp(-0.5j * de)]))
        for rho in (0.3, -0.7):
            np.testing.assert_allclose(jones.op_retarder(rho, de), self._elliptical_retarder(rho, 0, de), atol=1e-12)
        np.testing.assert_allclose(jones.op_rotation(0.3), [[np.cos(0.3), np.sin(0.3)], [-np.sin(0.3), np.cos(0.3)]])
        P = np.array([[1, -1j], [1j, 1]]) / 2
        np.testing.assert_allclose(P @ jones.field_right_circular(), jones.field_right_circular())
        np.testing.assert_allclose(P @ jones.field_left_circular(), [0, 0], atol=1e-12)
        np.testing.assert_allclose(self._elliptical_retarder(0, np.pi / 4, de), jones.op_rotation(de / 2), atol=1e-12)

    def test_appendix_b_mueller(self):
        """Quarter-wave plates, a general linear retarder and the right circular retarder."""
        qwp = {
            0: [[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 0, 1], [0, 0, -1, 0]],
            90: [[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 0, -1], [0, 0, 1, 0]],
            45: [[1, 0, 0, 0], [0, 0, 0, -1], [0, 0, 1, 0], [0, 1, 0, 0]],
            -45: [[1, 0, 0, 0], [0, 0, 0, 1], [0, 0, 1, 0], [0, -1, 0, 0]],
        }
        for rho, want in qwp.items():
            np.testing.assert_allclose(mueller.op_quarter_wave_plate(np.radians(rho)), want, atol=1e-12)
        rho, de = 0.4, 1.3
        C2, S2, C4, S4 = np.cos(2 * rho), np.sin(2 * rho), np.cos(4 * rho), np.sin(4 * rho)
        h, c = np.sin(de / 2) ** 2, np.cos(de / 2) ** 2
        want = [
            [1, 0, 0, 0],
            [0, C4 * h + c, S4 * h, -S2 * np.sin(de)],
            [0, S4 * h, -C4 * h + c, C2 * np.sin(de)],
            [0, S2 * np.sin(de), -C2 * np.sin(de), np.cos(de)],
        ]
        np.testing.assert_allclose(mueller.op_retarder(rho, de), want, atol=1e-12)
        M = jones.jones_op_to_mueller_op(self._elliptical_retarder(0, np.pi / 4, de))
        np.testing.assert_allclose(M, mueller.op_rotation(de / 2), atol=1e-12)

    def test_elliptical_retarder_mueller_misprint(self):
        """The general elliptical retarder (p. 289) needs the signs of its DF and EF terms reversed, as Shurcliff's."""

        def kliger(rho, omega, de, sign):
            D = np.cos(2 * omega) * np.cos(2 * rho) * np.sin(de / 2)
            E = np.cos(2 * omega) * np.sin(2 * rho) * np.sin(de / 2)
            F = np.sin(2 * omega) * np.sin(de / 2)
            G = np.cos(de / 2)
            DF, EF = sign * D * F, sign * E * F
            return np.array(
                [
                    [1, 0, 0, 0],
                    [0, D * D - E * E - F * F + G * G, 2 * (D * E + F * G), -2 * (DF + E * G)],
                    [0, 2 * (D * E - F * G), -D * D + E * E - F * F + G * G, 2 * (D * G - EF)],
                    [0, -2 * (DF - E * G), -2 * (D * G + EF), -D * D - E * E + F * F + G * G],
                ]
            )

        for rho, omega, de in ((0.3, 0.2, 1.1), (1.0, -0.35, 2.3), (-0.6, 0.5, 0.4)):
            M = np.real(jones.jones_op_to_mueller_op(self._elliptical_retarder(rho, omega, de)))
            np.testing.assert_allclose(kliger(rho, omega, de, -1), M, atol=1e-12)
            printed = kliger(rho, omega, de, 1)
            self.assertFalse(np.allclose(printed @ printed.T, np.eye(4)))

    def test_vertical_elliptical_handedness(self):
        """His Jones vertical elliptical polarizer (p. 281) passes left light; his Mueller one passes right."""
        om = 0.2
        c, s = np.cos(om), np.sin(om)
        P = np.array([[s * s, 1j * s * c], [-1j * s * c, c * c]])
        left = np.array([s, -1j * c])
        np.testing.assert_allclose(P @ left, left, atol=1e-12)
        self.assertLess(jones.ellipticity_angle(left), 0)
        Pm = (
            np.array([[1, -np.cos(2 * om), 0, np.sin(2 * om)]]).T
            @ np.array([[1, -np.cos(2 * om), 0, np.sin(2 * om)]])
            / 2
        )
        right = jones.jones_to_stokes(np.array([s, 1j * c]))
        np.testing.assert_allclose(Pm @ right, right, atol=1e-12)


class TestClarkeGrainger(unittest.TestCase):
    """Clarke and Grainger, Polarized Light and Optical Measurement (1971).

    They use exp(j(wt - kz)), n - j kappa, right-handed when 0 < dy - dx < pi (S > 0), and
    Fresnel's original r_par = -tan(i - t)/tan(i + t), which is minus pypolar's r_par.
    Their reflection Mueller matrix puts the perpendicular component along x.
    """

    def test_jones_retarder_and_rotation_table_1_1(self):
        """Retarder diag(1, exp(-j D)) and rotation [[c, s], [-s, c]]."""
        for d in (np.pi / 2, 1.1):
            np.testing.assert_allclose(np.exp(1j * d / 2) * np.diag([1, np.exp(-1j * d)]), jones.op_retarder(0, d))
        g = 0.4
        np.testing.assert_allclose(jones.op_rotation(g), [[np.cos(g), np.sin(g)], [-np.sin(g), np.cos(g)]])

    def test_stokes_S_and_handedness(self):
        """S = 2 Ex Ey sin(dy - dx) is positive for right-handed light."""
        for dx, dy in ((0, np.pi / 2), (0.3, 1.2), (1.0, -0.5)):
            v = np.array([0.6 * np.exp(1j * dx), 0.8 * np.exp(1j * dy)])
            self.assertAlmostEqual(jones.jones_to_stokes(v)[3], 2 * 0.6 * 0.8 * np.sin(dy - dx))

    def test_mueller_retarder_table_1_3(self):
        """Retarder with y slow: C* = C cos D + S sin D, S* = -C sin D + S cos D."""
        d = 0.7
        want = [[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, np.cos(d), np.sin(d)], [0, 0, -np.sin(d), np.cos(d)]]
        np.testing.assert_allclose(mueller.op_retarder(0, d), want, atol=1e-12)

    def test_fresnel_2_5_and_2_10(self):
        """r_par = -tan(i - t)/tan(i + t) is minus pypolar's; r_perp = -sin(i - t)/sin(i + t) is the same."""
        for d in (20, 50, 70):
            i = np.radians(d)
            t = np.arcsin(np.sin(i) / 1.5)
            self.assertAlmostEqual(-np.tan(i - t) / np.tan(i + t), -fresnel.r_par_amplitude(1.5, i))
            self.assertAlmostEqual(-np.sin(i - t) / np.sin(i + t), fresnel.r_per_amplitude(1.5, i))

    def test_reflection_matrix_p53(self):
        """Their reflection matrix is the Mueller matrix of diag(r_perp, r_par) with x perpendicular."""
        i = np.radians(30)
        rs, rp = fresnel.r_per_amplitude(1.5, i).real, -fresnel.r_par_amplitude(1.5, i).real
        want = 0.5 * np.array(
            [
                [rs**2 + rp**2, rs**2 - rp**2, 0, 0],
                [rs**2 - rp**2, rs**2 + rp**2, 0, 0],
                [0, 0, -2 * rs * rp, 0],
                [0, 0, 0, -2 * rs * rp],
            ]
        )
        M = jones.jones_op_to_mueller_op(np.diag([rs, -rp]))
        np.testing.assert_allclose(M, want, atol=1e-12)

    def test_tir_2_21_to_2_32(self):
        """TIR for n = 2/3: eqns 2.21, 2.22, 2.29, 2.30 and the minimum 4 arctan(n) at 51 deg 40'."""
        n = 2 / 3
        for d in (45, 50, 60, 80):
            x = np.radians(d)
            a, b = n * n * np.cos(x), np.sqrt(np.sin(x) ** 2 - n * n)
            rp = (-a - 1j * b) / (a - 1j * b)
            rs = (np.cos(x) + 1j * b) / (np.cos(x) - 1j * b)
            self.assertAlmostEqual(rp, -fresnel.r_par_amplitude(n, x))
            self.assertAlmostEqual(rs, fresnel.r_per_amplitude(n, x))
            self.assertAlmostEqual(np.angle(rp), 2 * np.arctan(b / a) - np.pi)
            self.assertAlmostEqual(np.angle(rs), 2 * np.arctan(b / np.cos(x)))
        x = np.arccos(np.sqrt((1 - n * n) / (1 + n * n)))
        self.assertAlmostEqual(np.degrees(x), 51 + 40 / 60, delta=0.01)
        diff = np.angle(fresnel.r_per_amplitude(n, x) / -fresnel.r_par_amplitude(n, x))
        self.assertAlmostEqual(diff, 4 * np.arctan(n))

    def test_tir_mueller_p64_erratum(self):
        """The printed -exp(j(d_perp + d_par)) entries should be the real -cos and -sin of d_perp - d_par."""
        n, x = 2 / 3, np.radians(60)
        rs, rp = fresnel.r_per_amplitude(n, x), -fresnel.r_par_amplitude(n, x)
        dd = np.angle(rs) - np.angle(rp)
        M = jones.jones_op_to_mueller_op(np.diag([rs, -rp]))
        want = [[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, -np.cos(dd), -np.sin(dd)], [0, 0, np.sin(dd), -np.cos(dd)]]
        np.testing.assert_allclose(M, want, atol=1e-12)

    def test_steel_principal_angle_and_azimuth(self):
        """Steel (2.485 - 3.433j): principal angle 77 deg 9'; kappa/n is near tan(2 gamma), not tan(gamma)."""
        m = 2.485 - 3.433j
        angles = np.radians(np.linspace(70, 85, 15001))
        delta = np.angle(fresnel.r_par_amplitude(m, angles) / fresnel.r_per_amplitude(m, angles))
        xp = angles[np.argmin(abs(delta - np.pi / 2))]
        self.assertAlmostEqual(np.degrees(xp), 77 + 9 / 60, delta=0.02)
        g = np.arctan(np.sqrt(fresnel.R_par(m, xp) / fresnel.R_per(m, xp)))
        self.assertAlmostEqual(np.tan(2 * g), 3.433 / 2.485, delta=0.1)
        self.assertLess(np.tan(g), 0.6)
        clarke = np.angle(-fresnel.r_par_amplitude(m, angles) / fresnel.r_per_amplitude(m, angles))
        self.assertTrue(np.all(clarke < 0))


class TestListInputs(unittest.TestCase):
    """Conversion functions accept plain Python lists."""

    def test_conversions_accept_lists(self):
        """jones_to_stokes, stokes_to_jones, jones_op_to_mueller_op and mueller_to_jones take lists."""
        np.testing.assert_allclose(jones.jones_to_stokes([1, 1j]), [2, 0, 0, 2], atol=1e-12)
        np.testing.assert_allclose(mueller.stokes_to_jones([1, 0, 0, 1]), np.array([1, 1j]) / np.sqrt(2))
        np.testing.assert_allclose(jones.jones_op_to_mueller_op([[1, 0], [0, 1]]), np.eye(4))
        np.testing.assert_allclose(mueller.mueller_to_jones(np.eye(4).tolist()), np.eye(2))



class TestReviewRegressions(unittest.TestCase):
    """Regressions for partial polarization and array inputs found in the December 2026 review."""

    def test_stokes_to_jones_unpolarized(self):
        """Unpolarized light has no polarized part: [0, 0], not NaN."""
        np.testing.assert_array_equal(mueller.stokes_to_jones([1, 0, 0, 0]), [0, 0])

    def test_stokes_to_jones_partially_polarized(self):
        """Partially polarized light gives the Jones vector of its polarized part."""
        J = mueller.stokes_to_jones([1, 0, 0, 0.5])
        np.testing.assert_allclose(jones.jones_to_stokes(J), [0.5, 0, 0, 0.5], atol=1e-12)

    def test_stokes_to_jones_array(self):
        """An (..., 4) array gives a complex (..., 2) array."""
        S = np.array([[1, 1, 0, 0], [1, 0, 0, 1], [1, 0, 0, 0]])
        J = mueller.stokes_to_jones(S)
        self.assertEqual(J.shape, (3, 2))
        self.assertEqual(J.dtype, complex)
        for i, s in enumerate(S):
            np.testing.assert_allclose(J[i], mueller.stokes_to_jones(s))
        self.assertEqual(mueller.stokes_to_jones(np.ones((2, 3, 4)) * [1, 0, 0, 1]).shape, (2, 3, 2))

    def test_ellipticity_angle_partially_polarized(self):
        """The ellipticity angle describes the polarized part of the light."""
        self.assertAlmostEqual(mueller.ellipticity_angle([1, 0, 0, 0.5]), np.pi / 4)
        self.assertAlmostEqual(mueller.ellipticity_angle([2, 0.5, 0, 0]), 0)
        self.assertEqual(mueller.ellipticity_angle([1, 0, 0, 0]), 0)
        S = mueller.stokes_elliptical(0.3, 0.4, 0.5)
        self.assertAlmostEqual(np.tan(mueller.ellipticity_angle(S)), 0.5)

    def test_ellipse_axes_partially_polarized(self):
        """The ellipse axes are those of the polarized part."""
        A, B = mueller.ellipse_axes([1, 0, 0, 0.5])
        self.assertAlmostEqual(A, np.sqrt(0.25))
        self.assertAlmostEqual(B, np.sqrt(0.25))
        A, B = mueller.ellipse_axes([1, 0.5, 0, 0])
        self.assertAlmostEqual(A, np.sqrt(0.5))
        self.assertAlmostEqual(B, 0)

    def test_list_input(self):
        """Interpretation functions and stokes_linear accept plain lists."""
        self.assertEqual(mueller.intensity([2, 1, 0, 0]), 2)
        self.assertAlmostEqual(mueller.degree_of_polarization([2, 1, 0, 0]), 0.5)
        self.assertAlmostEqual(mueller.ellipse_orientation([1, 0, 1, 0]), np.pi / 4)
        self.assertEqual(mueller.stokes_linear([0, 0.1]).shape, (2, 4))

    def test_degree_of_polarization_arrays(self):
        """degree_of_polarization works on any (..., 4) array and is 0 for no light."""
        S = np.zeros((2, 3, 4))
        S[..., 0] = 2
        S[..., 1] = 1
        S[1, 2] = 0
        dop = mueller.degree_of_polarization(S)
        self.assertEqual(dop.shape, (2, 3))
        self.assertAlmostEqual(dop[0, 0], 0.5)
        self.assertEqual(dop[1, 2], 0)

    def test_stokes_constructors_keep_axis_order(self):
        """Stokes constructors put the Stokes index last for N-d input."""
        theta = np.zeros((2, 3))
        self.assertEqual(mueller.stokes_linear(theta).shape, (2, 3, 4))
        self.assertEqual(mueller.stokes_ellipsometry(np.ones((2, 3)), theta).shape, (2, 3, 4))
        self.assertEqual(mueller.stokes_elliptical(1, theta, 0).shape, (2, 3, 4))
        angles = np.array([[0.1, 0.2, 0.3], [0.4, 0.5, 0.6]])
        S = mueller.stokes_linear(angles)
        np.testing.assert_allclose(S[1, 2], mueller.stokes_linear(0.6))
        S = mueller.stokes_elliptical(0.5, angles, 0.2)
        np.testing.assert_allclose(S[1, 2], mueller.stokes_elliptical(0.5, 0.6, 0.2))


class TestMuellerToJonesCheck(unittest.TestCase):
    """mueller_to_jones accepts only non-depolarizing Mueller matrices."""

    def test_depolarizing_raises(self):
        """Depolarizers and partial depolarizers have no Jones matrix."""
        for M in (np.diag([1, 0, 0, 0]), np.diag([1, 0.5, 0.5, 0.5]), 0.5 * np.eye(4) + 0.5 * np.diag([1, 0, 0, 0])):
            with self.subTest(M=np.diag(M)), self.assertRaises(ValueError):
                mueller.mueller_to_jones(M)
        with self.assertRaises(ValueError):
            mueller.mueller_to_jones(np.eye(3))

    def test_non_depolarizing_accepted(self):
        """Products of polarizers, retarders and Fresnel reflection still convert."""
        M = mueller.op_retarder(0.3, 1.0) @ mueller.op_linear_polarizer(0.2)
        M = M @ mueller.op_fresnel_reflection(1.5 - 0.2j, 1)
        J = mueller.mueller_to_jones(M)
        np.testing.assert_allclose(jones.jones_op_to_mueller_op(J), M, atol=1e-12)
        np.testing.assert_allclose(mueller.mueller_to_jones(np.zeros((4, 4))), np.zeros((2, 2)))

    def test_round_trip_general_jones_matrices(self):
        """Jones -> Mueller -> Jones recovers any Jones matrix up to a global phase, in both conventions.

        |J01| and |J10| used to be swapped, so only matrices with |J01| = |J10| survived.
        """
        rng = np.random.default_rng(3)
        try:
            for alternate in (False, True):
                jones.use_alternate_convention(alternate)
                for _ in range(20):
                    J = rng.normal(size=(2, 2)) + 1j * rng.normal(size=(2, 2))
                    J2 = mueller.mueller_to_jones(jones.jones_op_to_mueller_op(J))
                    phase = J[0, 0] / J2[0, 0]
                    with self.subTest(alternate=alternate, J=J):
                        self.assertAlmostEqual(abs(phase), 1)
                        np.testing.assert_allclose(J2 * phase, J, atol=1e-12)
        finally:
            jones.use_alternate_convention(False)


class TestInterpretReview(unittest.TestCase):
    """Regressions for the December 2026 review of mueller.interpret()."""

    def test_cloude_rejects_impossible_matrix(self):
        """diag(1, 1, 1, -1) passes the older checks but fails Cloude's test."""
        text = mueller.interpret(np.diag([1.0, 1, 1, -1]))
        self.assertIn("WARNING: matrix is not physically realizable", text)
        self.assertIn("negative eigenvalue -0.5 (Cloude's test)", text)
        self.assertNotIn("Non-depolarizing", text)

    def test_realizable_matrices(self):
        """Library operators and random sums of Jones matrices are realizable; one term is non-depolarizing."""
        ops = [
            mueller.op_linear_polarizer(0.3),
            mueller.op_retarder(0.2, 0.7),
            mueller.op_mirror(),
            mueller.op_fresnel_reflection(1.5 - 0.2j, 1.0),
            mueller.op_fresnel_transmission(1.5, 0.8),
        ]
        for M in ops:
            text = mueller.interpret(M)
            self.assertIn("Physically realizable", text)
            self.assertIn("Non-depolarizing: equivalent to a Jones matrix", text)
        rng = np.random.default_rng(3)
        for alt in (False, True):
            jones.use_alternate_convention(alt)
            try:
                for terms in (1, 2, 3):
                    J = [rng.normal(size=(2, 2)) + 1j * rng.normal(size=(2, 2)) for _ in range(terms)]
                    text = mueller.interpret(sum(jones.jones_op_to_mueller_op(Ji) for Ji in J))
                    self.assertIn("Physically realizable", text)
                    self.assertEqual(terms == 1, "Non-depolarizing" in text)
            finally:
                jones.use_alternate_convention(False)

    def test_matrix_description(self):
        """The matrix description gives M00, diattenuation, polarizance and depolarization index."""
        text = mueller.interpret(mueller.op_linear_polarizer(0))
        for line in ("transmittance for unpolarized light = 0.5", "diattenuation = 1.0000", "polarizance = 1.0000"):
            self.assertIn(line, text)
        text = mueller.interpret(np.diag([1.0, 0, 0, 0]))
        self.assertIn("depolarization index = 0.0000", text)
        self.assertIn("Depolarizing", text)

    def test_relative_tolerances(self):
        """Tiny and huge inputs are judged relative to their own size."""
        text = mueller.interpret(1e-13 * mueller.op_linear_polarizer(0))
        self.assertIn("transmittance for unpolarized light = 5e-14", text)
        self.assertIn("Non-depolarizing", text)
        self.assertIn("M[0,0] is zero", mueller.interpret(np.diag([1e-13, 1, 0, 0])))
        text = mueller.interpret([1e-14, 1e-14, 0, 0])
        self.assertIn("I = 1e-14", text)
        self.assertIn("Linear polarization at 0.0°", text)
        self.assertIn("I = 1e+06", mueller.interpret([1e6, 1e6, 0, 0]))
        self.assertIn("intensity I must be >= 0", mueller.interpret([-1e-13, 0, 0, 0]))
        self.assertIn("Unpolarized", mueller.interpret(np.array([1e-20, 0, 0, 0], dtype=complex) + 1e-35j))
        self.assertIn("imaginary", mueller.interpret(np.array([1e-20, 0, 0, 0], dtype=complex) + 1e-25j))

    def test_azimuth_range_and_negative_zero(self):
        """Azimuths are in (-90, 90] after rounding and never print as -0.0."""
        self.assertIn("at 90.0°", mueller.interpret(mueller.stokes_linear(-np.pi / 2)))
        self.assertIn("at 90.0°", mueller.interpret(mueller.stokes_linear(np.radians(-89.97))))
        text = mueller.interpret([1, 1, -1e-17, -0.0])
        self.assertIn("at 0.0°", text)
        self.assertIn("V = 0\n", text)

    def test_shared_one_in_ten_thousand_rule(self):
        """Nearly linear and nearly circular states follow the same rule as jones.interpret()."""
        for J in (jones.field_elliptical(0.5, 1e-5), jones.field_elliptical(0.2, np.pi / 4 - 1e-6)):
            want = jones.interpret(J).splitlines()[2:]
            got = mueller.interpret(jones.jones_to_stokes(J)).splitlines()[6:]
            self.assertEqual(want, got)

    def test_polarization_labels_match_printed_dop(self):
        """The fully/partially/unpolarized label agrees with the degree of polarization as printed."""
        self.assertIn("Fully polarized", mueller.interpret([1, 0.99996, 0, 0]))
        text = mueller.interpret([1, 0.9998, 0, 0])
        self.assertIn("Degree of polarization = 0.9998", text)
        self.assertIn("Partially polarized", text)
        self.assertIn("Unpolarized", mueller.interpret([1, 0.00004, 0, 0]))
        self.assertIn("Partially polarized", mueller.interpret([1, 0.0002, 0, 0]))

    def test_column_and_row_vectors(self):
        """Stokes vectors shaped (4, 1) or (1, 4) are accepted; other shapes are not."""
        want = mueller.interpret([1, 1, 0, 0])
        self.assertEqual(want, mueller.interpret(np.array([[1], [1], [0], [0]])))
        self.assertEqual(want, mueller.interpret(np.array([[1, 1, 0, 0]])))
        self.assertIn("Malformed input", mueller.interpret(np.eye(2)))

    def test_docstring_examples(self):
        """The examples in the docstring are correct."""
        finder = doctest.DocTestFinder()
        runner = doctest.DocTestRunner()
        for test in finder.find(mueller.interpret, globs=vars(mueller)):
            runner.run(test)
        self.assertEqual(runner.summarize(verbose=False).failed, 0)


class TestLuChipman(unittest.TestCase):
    """Lu-Chipman polar decomposition M = M_Delta M_R M_D."""

    def _check_parts(self, M):
        """The parts multiply back to M and have the right forms."""
        M_Delta, M_R, M_D = mueller.lu_chipman(M)
        np.testing.assert_allclose(M_Delta @ M_R @ M_D, M, atol=1e-12 * M[0, 0])
        mR = M_R[1:, 1:]
        np.testing.assert_allclose(mR @ mR.T, np.eye(3), atol=1e-12)
        self.assertAlmostEqual(np.linalg.det(mR), 1)
        np.testing.assert_allclose(M_R[0], [1, 0, 0, 0], atol=1e-15)
        np.testing.assert_allclose(M_Delta[0], [1, 0, 0, 0], atol=1e-15)
        np.testing.assert_allclose(M_Delta[1:, 1:], M_Delta[1:, 1:].T, atol=1e-12)
        np.testing.assert_allclose(M_D, M_D.T, atol=1e-12)
        return M_Delta, M_R, M_D

    def test_random_physical_matrices(self):
        """Sums of Jones-derived matrices decompose exactly; one term gives no depolarization."""
        rng = np.random.default_rng(5)
        for alt in (False, True):
            jones.use_alternate_convention(alt)
            try:
                for _ in range(40):
                    terms = int(rng.integers(1, 4))
                    J = [rng.normal(size=(2, 2)) + 1j * rng.normal(size=(2, 2)) for _ in range(terms)]
                    M = sum(rng.uniform(0.1, 2) * jones.jones_op_to_mueller_op(Ji) for Ji in J)
                    self._check_parts(M)
                    power = mueller.lu_chipman_parameters(M)["depolarization_power"]
                    if terms == 1:
                        self.assertLess(power, 1e-8)
                    else:
                        self.assertGreater(power, 1e-6)
            finally:
                jones.use_alternate_convention(False)

    def test_rotated_retarders(self):
        """A rotator after a linear retarder gives back its fast axis, retardance and rotation."""
        for theta in np.radians([-80, -30, 10, 60]):
            for delta in np.radians([1, 45, 135, 179]):
                for rotation in np.radians([-40, 0, 25]):
                    M = mueller.op_rotation(-rotation) @ mueller.op_retarder(theta, delta)
                    self._check_parts(M)
                    p = mueller.lu_chipman_parameters(M)
                    self.assertAlmostEqual(p["fast_axis"], theta)
                    self.assertAlmostEqual(p["linear_retardance"], delta)
                    self.assertAlmostEqual(p["optical_rotation"], rotation)
                    self.assertAlmostEqual(p["diattenuation"], 0)
                    self.assertAlmostEqual(p["depolarization_power"], 0)

    def test_retardance_vector(self):
        """op_retarder(theta, delta) has retardance vector delta (cos 2 theta, sin 2 theta, 0)."""
        theta, delta = np.radians(30), np.radians(70)
        p = mueller.lu_chipman_parameters(mueller.op_retarder(theta, delta))
        self.assertAlmostEqual(p["retardance"], delta)
        want = delta * np.array([np.cos(2 * theta), np.sin(2 * theta), 0])
        np.testing.assert_allclose(p["retardance_vector"], want, atol=1e-12)
        p = mueller.lu_chipman_parameters(mueller.op_rotation(np.radians(15)))
        np.testing.assert_allclose(p["retardance_vector"], [0, 0, np.radians(30)], atol=1e-12)
        self.assertAlmostEqual(p["optical_rotation"], np.radians(-15))

    def test_half_wave_plates(self):
        """At a retardance of pi the axis in (-45, 45] degrees is reported, with no rotation."""
        for deg, want in ((20, 20), (70, -20), (-89, 1), (45, 45), (-45, 45), (0, 0)):
            with self.subTest(deg=deg):
                p = mueller.lu_chipman_parameters(mueller.op_half_wave_plate(np.radians(deg)))
                self.assertAlmostEqual(np.degrees(p["fast_axis"]), want)
                self.assertAlmostEqual(p["retardance"], np.pi)
                self.assertAlmostEqual(p["optical_rotation"], 0)
        self._check_parts(mueller.op_mirror())
        # just short of pi the antisymmetric part fixes the axis
        p = mueller.lu_chipman_parameters(mueller.op_retarder(np.radians(70), np.pi - 1e-8))
        self.assertAlmostEqual(np.degrees(p["fast_axis"]), 70, places=5)

    def test_polarizers(self):
        """Ideal polarizers (diattenuation 1) decompose with the smallest retarder."""
        p = mueller.lu_chipman_parameters(mueller.op_linear_polarizer(np.radians(25)))
        self.assertAlmostEqual(p["diattenuation"], 1)
        self.assertAlmostEqual(p["transmittance"], 0.5)
        self.assertAlmostEqual(p["retardance"], 0)
        np.testing.assert_allclose(p["diattenuation_vector"], [np.cos(np.radians(50)), np.sin(np.radians(50)), 0])
        M = mueller.op_quarter_wave_plate(np.pi / 4) @ mueller.op_linear_polarizer(0)
        self._check_parts(M)
        p = mueller.lu_chipman_parameters(M)
        self.assertAlmostEqual(p["retardance"], np.pi / 2)
        self._check_parts(mueller.op_half_wave_plate(0) @ mueller.op_linear_polarizer(np.pi / 4))  # opposite states
        self._check_parts(np.diag([1.0, 0, 0, 0]) @ mueller.op_linear_polarizer(0))  # then fully depolarized

    def test_depolarizers_and_diattenuators(self):
        """Depolarization power and diattenuation of simple elements."""
        p = mueller.lu_chipman_parameters(np.diag([1, 0.5, 0.5, 0.5]))
        self.assertAlmostEqual(p["depolarization_power"], 0.5)
        self.assertAlmostEqual(mueller.lu_chipman_parameters(np.diag([1.0, 0, 0, 0]))["depolarization_power"], 1)
        M = jones.jones_op_to_mueller_op(np.diag([1, 0.6]))
        self._check_parts(M)
        p = mueller.lu_chipman_parameters(M)
        self.assertAlmostEqual(p["diattenuation"], (1 - 0.36) / (1 + 0.36))
        self.assertAlmostEqual(p["retardance"], 0)
        M = np.diag([1.0, 0.2, 0.3, -0.4])  # negative determinant: Lu and Chipman's minus sign
        M_Delta, _, _ = self._check_parts(M)
        np.testing.assert_allclose(M_Delta, np.diag([1, -0.2, -0.3, -0.4]), atol=1e-12)
        self._check_parts(np.diag([1.0, 0.5, 0.5, 0]))  # singular

    def test_fresnel_reflection(self):
        """Reflection from a metal is a diattenuator and a retarder with axes along x."""
        M = mueller.op_fresnel_reflection(1.5 - 0.2j, 1.0)
        self._check_parts(M)
        p = mueller.lu_chipman_parameters(M)
        self.assertAlmostEqual(p["fast_axis"], 0)
        self.assertAlmostEqual(p["depolarization_power"], 0)

    def test_interpret_describes_parts(self):
        """interpret() names the diattenuator state, the retarder and the depolarization power."""
        diattenuator = jones.jones_op_to_mueller_op(np.diag([1, np.sqrt(0.6)]))
        retarder = mueller.op_rotation(np.radians(-15)) @ mueller.op_retarder(np.radians(30), np.radians(60))
        text = mueller.interpret(np.diag([1, 0.7, 0.7, 0.7]) @ retarder @ diattenuator)
        for line in (
            "Lu-Chipman decomposition (diattenuator, then retarder, then depolarizer):",
            "    diattenuator (D = 0.2500) transmits best:\n        Linear polarization at 0.0° CCW from x-axis",
            "        linear retardance = 60.0°, fast axis at 30.0° CCW from x-axis",
            "        optical rotation = 15.0°",
            "    depolarizer: depolarization power = 0.3000",
        ):
            self.assertIn(line, text)
        self.assertNotIn("not unique", text)

    def test_interpret_simple_parts(self):
        """Missing parts are "none"; an ideal polarizer before a retarder gets a note."""
        text = mueller.interpret(mueller.op_rotation(np.radians(20)))
        self.assertIn("diattenuator: none", text)
        self.assertIn("optical rotation = -20.0°", text)
        self.assertNotIn("linear retardance", text)
        self.assertIn("depolarizer: none", text)
        text = mueller.interpret(mueller.op_quarter_wave_plate(np.pi / 6) @ mueller.op_linear_polarizer(0))
        self.assertIn("the retarder is not unique; the smallest is shown", text)
        text = mueller.interpret(np.diag([1, 0.5, 0.5, 0.5]))
        self.assertIn("retarder: none", text)
        self.assertIn("depolarization power = 0.5000", text)
        self.assertNotIn("Lu-Chipman", mueller.interpret(np.diag([1.0, 1, 1, -1])))  # not realizable

    def test_interpret_elliptical_diattenuator(self):
        """An elliptical diattenuator is described by its elliptical eigenstate."""
        J = jones.op_retarder(0.3, 1.0) @ np.diag([1, 0.5]) @ jones.op_retarder(0.3, -1.0)
        text = mueller.interpret(jones.jones_op_to_mueller_op(J))
        self.assertIn("diattenuator (D = 0.6000) transmits best:\n        Right elliptical polarization", text)

    def test_interpret_docstring_examples(self):
        """The examples in interpret()'s docstring are correct."""
        runner = doctest.DocTestRunner()
        for test in doctest.DocTestFinder().find(mueller.interpret, globs=vars(mueller)):
            runner.run(test)
        self.assertEqual(runner.summarize(verbose=False).failed, 0)

    def test_bad_input(self):
        """Wrong shapes and M00 <= 0 raise ValueError."""
        with self.assertRaises(ValueError):
            mueller.lu_chipman(np.eye(3))
        with self.assertRaises(ValueError):
            mueller.lu_chipman(np.zeros((4, 4)))
        with self.assertRaises(ValueError):
            mueller.lu_chipman_parameters(-np.eye(4))


if __name__ == "__main__":
    unittest.main()
