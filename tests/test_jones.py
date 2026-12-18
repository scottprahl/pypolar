"""Unit tests for Jones vector operations and conversions."""

import unittest
import numpy as np
from pypolar import jones
from pypolar import mueller
from pypolar import fresnel


class TestBasic(unittest.TestCase):
    """Test basic Jones vector creation, intensity, phase, and Stokes conversion."""

    def test_field_linear_H(self):
        """Test that horizontal polarization matches linear at 0 degrees."""
        H = jones.field_horizontal()
        J = jones.field_linear(0)
        for pair in zip(H, J):
            self.assertAlmostEqual(pair[0], pair[1])

    def test_field_linear_V(self):
        """Test that vertical polarization matches linear at 90 degrees."""
        V = jones.field_vertical()
        J = jones.field_linear(np.pi / 2)
        for pair in zip(V, J):
            self.assertAlmostEqual(pair[0], pair[1])

    def test_field_linear_multi(self):
        """Test that linear polarization works with multiple angles."""
        N = 3
        angles = np.linspace(0, np.pi / 2, N)
        #        H = jones.field_horizontal()
        #        V = jones.field_vertical()
        J = jones.field_linear(angles)
        self.assertEqual(len(J), N)

    def test_intensity_scalar(self):
        """Test intensity calculation for scalar Jones vectors."""
        J = jones.field_right_circular()
        II = jones.intensity(J)
        self.assertAlmostEqual(II, 1)
        J = jones.field_horizontal()
        II = jones.intensity(J)
        self.assertAlmostEqual(II, 1)

    def test_intensity_array(self):
        """Test intensity calculation for array of Jones vectors."""
        N = 3
        angles = np.linspace(0, np.pi / 2, N)
        J = jones.field_linear(angles)
        II = jones.intensity(J)
        self.assertEqual(len(II), N)
        for intensity in II:
            self.assertAlmostEqual(intensity, 1)

    def test_intensity_array_with_nonunity_amplitudes(self):
        """Vectorized intensity should scale as amplitude squared for mixed amplitudes."""
        angles = np.array([0.0, np.pi / 4, np.pi / 2])
        base = jones.field_linear(angles)
        scales = np.array([0.5, 2.0, 3.0])
        J = base * scales[:, None]
        II = jones.intensity(J)
        self.assertTrue(np.allclose(II, scales**2))

    def test_phase_scalar(self):
        """Test phase calculation for scalar Jones vectors."""
        J = jones.field_left_circular()
        phi = jones.phase(J)
        self.assertAlmostEqual(phi, -np.pi / 2)
        J = jones.field_right_circular()
        phi = jones.phase(J)
        self.assertAlmostEqual(phi, np.pi / 2)
        J = jones.field_horizontal()
        phi = jones.phase(J)
        self.assertEqual(phi, 0)

    def test_phase_array(self):
        """Test phase calculation for array of Jones vectors."""
        N = 3
        angles = np.linspace(0, np.pi / 2, N)
        J = jones.field_linear(angles)
        phi = jones.phase(J)
        self.assertEqual(len(phi), N)
        for p in phi:
            self.assertAlmostEqual(p, 0)

    def test_to_stokes_scalar(self):
        """Test Jones to Stokes conversion for scalar input."""
        J = jones.field_left_circular()
        S = mueller.stokes_left_circular()
        SS = jones.jones_to_stokes(J)
        for pair in zip(S, SS):
            self.assertAlmostEqual(pair[0], pair[1])

    def test_to_stokes_array(self):
        """Test Jones to Stokes conversion for array input."""
        N = 3
        angles = np.linspace(0, np.pi / 2, N)
        J = jones.field_linear(angles)
        S = jones.jones_to_stokes(J)
        n, m = S.shape
        self.assertEqual(n, N)
        self.assertEqual(m, 4)

    def test_to_stokes_scales_with_field_amplitude(self):
        """Stokes output should scale with squared magnitude of a global field factor."""
        J = np.array([1 + 2j, 3 - 4j], dtype=complex)
        S = jones.jones_to_stokes(J)

        scale = 2.5 * np.exp(1j * 0.7)
        S_scaled = jones.jones_to_stokes(scale * J)

        self.assertTrue(np.allclose(S_scaled, abs(scale) ** 2 * S))

    def test_phase_global_phase_invariance(self):
        """Test phase invariance under global phase changes and signed-zero representations."""
        a = np.array([1.0, 1j])
        b = np.array([-1.0, -1j])

        self.assertAlmostEqual(jones.phase(a), np.pi / 2)
        self.assertAlmostEqual(jones.phase(-a), np.pi / 2)
        self.assertAlmostEqual(jones.phase(b), np.pi / 2)

    def test_ellipticity_angle_signed_zero_representation(self):
        """Test ellipticity invariance for equivalent vectors with different signed zeros."""
        a = np.array([1.0, 1j])
        b = np.array([-1.0, -1j])

        for J in (a, -a, b):
            self.assertAlmostEqual(jones.ellipticity_angle(J), np.pi / 4, places=12)
            self.assertAlmostEqual(jones.ellipticity(J), 1.0, places=12)

    def test_ellipticity_angle_consistent_for_c_and_d(self):
        """Test that nearby equivalent vectors produce the same ellipticity sign."""
        c = np.array([-1.0 + 0.1j, -1j])
        d = np.array([-1.0 - 0.1j, -1j])

        self.assertAlmostEqual(jones.ellipticity_angle(c), jones.ellipticity_angle(d), places=12)
        self.assertAlmostEqual(jones.ellipticity(c), jones.ellipticity(d), places=12)
        self.assertGreater(jones.ellipticity_angle(c), 0)

    def test_ellipticity_global_phase_invariance(self):
        """Test ellipticity invariance under arbitrary global phase shifts."""
        J = np.array([-1.0 + 0.1j, -1j])
        expected_angle = jones.ellipticity_angle(J)
        expected_ellipticity = jones.ellipticity(J)

        for theta in np.linspace(-np.pi, np.pi, 9):
            JJ = J * np.exp(1j * theta)
            self.assertAlmostEqual(jones.ellipticity_angle(JJ), expected_angle, places=12)
            self.assertAlmostEqual(jones.ellipticity(JJ), expected_ellipticity, places=12)

    def test_fresnel_transmission_operator_matches_field_amplitudes(self):
        """Jones Fresnel transmission operator should return Fresnel field amplitudes."""
        m = 1.5
        theta = np.radians(45)
        J = jones.op_fresnel_transmission(m, theta)
        self.assertAlmostEqual(J[0, 0], fresnel.t_par_amplitude(m, theta), places=12)
        self.assertAlmostEqual(J[1, 1], fresnel.t_per_amplitude(m, theta), places=12)

    def test_fresnel_transmission_operator_matches_field_amplitudes_under_tir(self):
        """Jones Fresnel transmission operator should preserve complex TIR amplitudes."""
        m = 0.8
        theta = np.radians(70)
        J = jones.op_fresnel_transmission(m, theta)
        self.assertAlmostEqual(J[0, 0], fresnel.t_par_amplitude(m, theta), places=12)
        self.assertAlmostEqual(J[1, 1], fresnel.t_per_amplitude(m, theta), places=12)
        self.assertGreater(abs(J[0, 0]), 0)
        self.assertGreater(abs(J[1, 1]), 0)

    def test_fresnel_operators_with_nonunity_incident_index(self):
        """Jones Fresnel operators should support n_i != 1."""
        m = 1.0
        n_i = 1.5
        theta = np.radians(30)

        R = jones.op_fresnel_reflection(m, theta, n_i=n_i)
        T = jones.op_fresnel_transmission(m, theta, n_i=n_i)

        self.assertAlmostEqual(R[0, 0], fresnel.r_par_amplitude(m, theta, n_i=n_i), places=12)
        self.assertAlmostEqual(R[1, 1], fresnel.r_per_amplitude(m, theta, n_i=n_i), places=12)
        self.assertAlmostEqual(T[0, 0], fresnel.t_par_amplitude(m, theta, n_i=n_i), places=12)
        self.assertAlmostEqual(T[1, 1], fresnel.t_per_amplitude(m, theta, n_i=n_i), places=12)

    def test_use_alternate_convention_for_circular_fields(self):
        """Alternate convention should conjugate circular basis fields."""
        previous = jones.alternate_sign_convention
        try:
            jones.use_alternate_convention(False)
            right_default = jones.field_right_circular()
            left_default = jones.field_left_circular()

            jones.use_alternate_convention(True)
            self.assertTrue(np.allclose(jones.field_right_circular(), np.conjugate(right_default)))
            self.assertTrue(np.allclose(jones.field_left_circular(), np.conjugate(left_default)))
        finally:
            jones.use_alternate_convention(previous)

    def test_linear_polarizer_and_rotation_operators(self):
        """Linear polarizer should project and rotation should be invertible."""
        H = jones.field_horizontal()
        V = jones.field_vertical()
        P0 = jones.op_linear_polarizer(0)
        P90 = jones.op_linear_polarizer(np.pi / 2)
        self.assertTrue(np.allclose(P0 @ H, H))
        self.assertTrue(np.allclose(P0 @ V, np.array([0, 0])))
        self.assertTrue(np.allclose(P90 @ V, V))
        self.assertTrue(np.allclose(P90 @ H, np.array([0, 0])))

        theta = 0.37
        R = jones.op_rotation(theta)
        self.assertTrue(np.allclose(R @ jones.op_rotation(-theta), np.eye(2)))

    def test_basic_component_operators(self):
        """Attenuator, mirror, and wave-plate wrappers should behave as defined."""
        A = jones.op_attenuator(0.25)
        self.assertTrue(np.allclose(A, np.array([[0.5, 0.0], [0.0, 0.5]])))
        self.assertTrue(np.allclose(jones.op_attenuator(0.01), np.array([[0.1, 0.0], [0.0, 0.1]])))

        M = jones.op_mirror()
        self.assertTrue(np.allclose(M @ jones.field_horizontal(), jones.field_horizontal()))
        self.assertTrue(np.allclose(M @ jones.field_vertical(), -jones.field_vertical()))

        theta = 0.22
        self.assertTrue(np.allclose(jones.op_quarter_wave_plate(theta), jones.op_retarder(theta, np.pi / 2)))
        self.assertTrue(np.allclose(jones.op_half_wave_plate(theta), jones.op_retarder(theta, np.pi)))

    def test_field_ellipsometry_parameterization(self):
        """Ellipsometry constructor should preserve tanpsi and Delta convention."""
        tanpsi = 2.0
        Delta = 0.35
        J = jones.field_ellipsometry(tanpsi, Delta)
        self.assertAlmostEqual(abs(J[0] / J[1]), tanpsi, places=12)
        self.assertAlmostEqual(jones.phase(J), np.angle(np.exp(-1j * Delta)), places=12)

    def test_field_elliptical_roundtrip(self):
        """Elliptical constructor should preserve azimuth, ellipticity, phase, and intensity."""
        azimuth = np.radians(20)
        ell = np.radians(10)
        phi_x = 0.7
        E_0 = 2.3
        J = jones.field_elliptical(azimuth, ell, phi_x=phi_x, E_0=E_0)

        self.assertAlmostEqual(jones.intensity(J), E_0**2, places=12)
        self.assertAlmostEqual(jones.ellipse_azimuth(J), azimuth, places=12)
        self.assertAlmostEqual(jones.ellipticity_angle(J), ell, places=12)
        self.assertAlmostEqual(np.angle(J[0]), phi_x, places=12)

    def test_field_components_constructor_and_convention(self):
        """Raw-component constructor should preserve values and follow sign convention toggles."""
        Ex = 1 + 2j
        Ey = 3 - 4j
        prev = jones.alternate_sign_convention
        try:
            jones.use_alternate_convention(False)
            J = jones.field_components(Ex, Ey)
            self.assertTrue(np.allclose(J, np.array([Ex, Ey])))

            jones.use_alternate_convention(True)
            J_alt = jones.field_components(Ex, Ey)
            self.assertTrue(np.allclose(J_alt, np.conjugate(np.array([Ex, Ey]))))
        finally:
            jones.use_alternate_convention(prev)

    def test_normalize_and_ratio_utilities(self):
        """Normalization and ratio helpers should handle edge and nominal cases."""
        z = np.array([0 + 0j, 0 + 0j])
        self.assertTrue(np.array_equal(jones.normalize(z), z))

        J = np.array([3 + 4j, 0])
        JJ = jones.normalize(J)
        self.assertAlmostEqual(np.linalg.norm(JJ), 1.0, places=12)

        H = jones.field_horizontal()
        V = jones.field_vertical()
        self.assertAlmostEqual(jones.amplitude_ratio(H), 0.0, places=12)
        self.assertTrue(np.isinf(jones.amplitude_ratio(V)))
        self.assertAlmostEqual(jones.amplitude_ratio_angle(H), 0.0, places=12)
        self.assertAlmostEqual(jones.amplitude_ratio_angle(V), np.pi / 2, places=12)

    def test_polarization_variable_and_poincare_point(self):
        """Polarization variable and Poincare helper should match their definitions."""
        J = np.array([2 + 0j, 0 + 2j])
        self.assertAlmostEqual(jones.polarization_variable(J), 1j, places=12)

        latitude, longitude = jones.poincare_point(J)
        self.assertAlmostEqual(longitude, 2 * jones.ellipse_azimuth(J), places=12)
        self.assertAlmostEqual(latitude, np.pi / 2, places=12)  # [1, j] is right circular: north pole
        latitude, _ = jones.poincare_point(jones.field_left_circular())
        self.assertAlmostEqual(latitude, -np.pi / 2, places=12)  # left circular: south pole

    def test_canonical_ellipse_aliases(self):
        """Canonical ellipse naming aliases should match legacy Jones helper outputs."""
        J = jones.field_elliptical(np.radians(20), np.radians(10))
        self.assertAlmostEqual(jones.ellipse_orientation(J), jones.ellipse_azimuth(J), places=12)

    def test_interpret_and_normalize(self):
        """Interpret should classify a simple state and normalize should support both phase modes."""
        description = jones.interpret(np.array([1.0, 1.0]))
        self.assertIn("Linear polarization", description)

        J = np.array([1 + 2j, 3 - 4j])
        J_norm_keep = jones.normalize(J)
        J_norm_strip = jones.normalize(J, preserve_global_phase=False)
        self.assertAlmostEqual(np.linalg.norm(J_norm_keep), 1.0, places=12)
        self.assertAlmostEqual(np.linalg.norm(J_norm_strip), 1.0, places=12)
        self.assertAlmostEqual(jones.phase(J_norm_keep), jones.phase(J_norm_strip), places=12)
        self.assertAlmostEqual(jones.ellipse_azimuth(J_norm_keep), jones.ellipse_azimuth(J_norm_strip), places=12)
        self.assertAlmostEqual(jones.ellipticity(J_norm_keep), jones.ellipticity(J_norm_strip), places=12)

        self.assertAlmostEqual(np.imag(J_norm_strip[0]), 0.0, places=12)
        self.assertGreaterEqual(np.real(J_norm_strip[0]), 0.0)

        Jv = np.array([0 + 0j, -1j])
        Jv_norm_strip = jones.normalize(Jv, preserve_global_phase=False)
        self.assertAlmostEqual(np.imag(Jv_norm_strip[1]), 0.0, places=12)
        self.assertGreaterEqual(np.real(Jv_norm_strip[1]), 0.0)

        z = np.array([0 + 0j, 0 + 0j])
        self.assertTrue(np.array_equal(jones.normalize(z), z))

    def test_jones_op_to_mueller_matches_known_operators(self):
        """Jones-to-Mueller conversion should match direct Mueller operators."""
        theta = 0.31
        M_lp = jones.jones_op_to_mueller_op(jones.op_linear_polarizer(theta))
        self.assertTrue(np.allclose(M_lp, mueller.op_linear_polarizer(theta)))

        M_qwp = jones.jones_op_to_mueller_op(jones.op_quarter_wave_plate(theta))
        self.assertTrue(np.allclose(M_qwp, mueller.op_quarter_wave_plate(theta)))

        M_hwp = jones.jones_op_to_mueller_op(jones.op_half_wave_plate(theta))
        self.assertTrue(np.allclose(M_hwp, mueller.op_half_wave_plate(theta)))

    def test_jones_to_stokes_wrong_shape_raises(self):
        """Jones-to-Stokes should raise for inputs that are not (..., 2)."""
        for bad in (np.ones((2, 3)), np.ones(3), 1.0):
            with self.subTest(shape=np.shape(bad)), self.assertRaises(ValueError):
                jones.jones_to_stokes(bad)


class TestAlternateConvention(unittest.TestCase):
    """The alternate sign convention conjugates fields and operators."""

    def setUp(self):
        """Switch to the alternate convention."""
        jones.use_alternate_convention(True)

    def tearDown(self):
        """Restore the default convention."""
        jones.use_alternate_convention(False)

    def _default(self, func, *args):
        jones.use_alternate_convention(False)
        try:
            return func(*args)
        finally:
            jones.use_alternate_convention(True)

    def test_retarder_is_conjugated(self):
        """op_retarder is the conjugate of the default one and has the same Mueller matrix."""
        theta, delta = 0.3, 0.7
        want = np.conjugate(self._default(jones.op_retarder, theta, delta))
        np.testing.assert_allclose(jones.op_retarder(theta, delta), want)
        np.testing.assert_allclose(
            jones.jones_op_to_mueller_op(jones.op_retarder(theta, delta)), mueller.op_retarder(theta, delta), atol=1e-12
        )

    def test_mueller_matrices_are_convention_independent(self):
        """Every complex Jones operator, including Fresnel, gives the same Mueller matrix in both conventions."""
        ops = (
            ("op_retarder", (0.3, 0.7)),
            ("op_fresnel_reflection", (1.5 - 0.2j, 1.2)),
            ("op_fresnel_transmission", (1.5 - 0.2j, 1.2)),
            ("op_fresnel_reflection", (1 / 1.5, 1.2)),
        )
        for name, args in ops:
            M_alt = jones.jones_op_to_mueller_op(getattr(jones, name)(*args))
            M_def = self._default(lambda n=name, a=args: jones.jones_op_to_mueller_op(getattr(jones, n)(*a)))
            np.testing.assert_allclose(M_alt, M_def, atol=1e-12, err_msg=name)

    def test_handedness_is_convention_independent(self):
        """Right circular light has positive ellipticity in both conventions; phase follows the convention."""
        R = jones.field_right_circular()
        self.assertAlmostEqual(jones.ellipticity_angle(R), np.pi / 4)
        self.assertAlmostEqual(jones.ellipticity(R), 1)
        self.assertAlmostEqual(jones.phase(R), -np.pi / 2)

    def test_mueller_to_jones_follows_convention(self):
        """mueller_to_jones of a retarder matches the retarder up to global phase."""
        J = mueller.mueller_to_jones(mueller.op_retarder(0, np.pi / 2))
        want = jones.op_retarder(0, np.pi / 2)
        ratio = J[1, 1] / J[0, 0]
        self.assertAlmostEqual(ratio, want[1, 1] / want[0, 0])

    def test_retarder_does_not_modify_input(self):
        """An array of angles passed in is left unchanged."""
        theta = np.array([0.3, 0.5])
        jones.op_retarder(theta, 0.7)
        np.testing.assert_array_equal(theta, [0.3, 0.5])

    def test_stokes_vectors_are_convention_independent(self):
        """Physical Stokes vectors, and S(J E) = M(J) S(E), do not depend on the convention."""
        np.testing.assert_allclose(jones.jones_to_stokes(jones.field_right_circular()), [1, 0, 0, 1], atol=1e-12)
        qwp_on_h = jones.op_quarter_wave_plate(np.pi / 4) @ jones.field_horizontal()
        np.testing.assert_allclose(jones.jones_to_stokes(qwp_on_h), [1, 0, 0, 1], atol=1e-12)
        E = jones.field_elliptical(0.2, 0.3)
        J = jones.op_retarder(0.4, 0.9) @ jones.op_linear_polarizer(0.1)
        np.testing.assert_allclose(
            jones.jones_to_stokes(J @ E), jones.jones_op_to_mueller_op(J) @ jones.jones_to_stokes(E), atol=1e-12
        )
        S = np.array([1, 0, 0.6, 0.8])
        np.testing.assert_allclose(jones.jones_to_stokes(mueller.stokes_to_jones(S)), S, atol=1e-12)

    def test_field_ellipsometry_is_conjugated(self):
        """field_ellipsometry returns the conjugate of the default field."""
        want = np.conjugate(self._default(jones.field_ellipsometry, 0.4, 0.9))
        np.testing.assert_allclose(jones.field_ellipsometry(0.4, 0.9), want)

    def test_mueller_from_jones_is_unchanged_for_real_operators(self):
        """A real Jones matrix gives the same Mueller matrix in both conventions."""
        J = jones.op_linear_polarizer(0.3)
        np.testing.assert_allclose(jones.jones_op_to_mueller_op(J), mueller.op_linear_polarizer(0.3), atol=1e-12)


class TestEllipseHelpers(unittest.TestCase):
    """Ellipse parameters and input checks."""

    def test_normalize_rejects_wrong_size(self):
        """normalize() needs exactly two components."""
        with self.assertRaises(ValueError):
            jones.normalize(np.array([1, 0, 0]))

    def test_axes_and_ellipticity_angle(self):
        """Axes are (major, minor) and tan(ellipticity angle) = minor / major."""
        for az in (0.0, 0.4, np.pi / 2, 2.0):
            for chi in (-0.6, -0.2, 0.0, 0.3, np.pi / 4):
                J = jones.field_elliptical(az, chi)
                a, b = jones.ellipse_axes(J)
                self.assertGreaterEqual(a, b)
                self.assertAlmostEqual(a**2 + b**2, jones.intensity(J))
                self.assertAlmostEqual(abs(jones.ellipticity_angle(J)), abs(chi))



class TestReviewRegressions(unittest.TestCase):
    """Regressions for list, array and edge-case inputs found in the December 2026 review."""

    vectors = np.array([[1, 0], [1, 1j], [1, 1], [0.3, -0.2 + 0.5j], [0, 1]], dtype=complex)

    def test_list_input(self):
        """Interpretation functions accept plain lists."""
        self.assertAlmostEqual(jones.intensity([1, 1j]), 2)
        self.assertAlmostEqual(jones.phase([1, 1j]), np.pi / 2)
        self.assertAlmostEqual(jones.ellipticity_angle([1, 1j]), np.pi / 4)

    def test_arrays_of_vectors(self):
        """Every interpretation function works on an (N, 2) array, element by element."""
        funcs = (
            jones.intensity,
            jones.phase,
            jones.ellipse_azimuth,
            jones.ellipse_orientation,
            jones.ellipticity,
            jones.ellipticity_angle,
            jones.amplitude_ratio,
            jones.amplitude_ratio_angle,
            jones.polarization_variable,
        )
        for func in funcs:
            with self.subTest(func=func.__name__):
                expected = [func(v) for v in self.vectors]
                np.testing.assert_allclose(func(self.vectors), expected)
        a, b = jones.ellipse_axes(self.vectors)
        for i, v in enumerate(self.vectors):
            self.assertAlmostEqual(a[i], jones.ellipse_axes(v)[0])
            self.assertAlmostEqual(b[i], jones.ellipse_axes(v)[1])

    def test_jones_to_stokes_array(self):
        """An (N, 2) array gives a float (N, 4) array; a column vector is accepted."""
        S = jones.jones_to_stokes(self.vectors)
        self.assertEqual(S.shape, (5, 4))
        self.assertEqual(S.dtype, float)
        for i, v in enumerate(self.vectors):
            np.testing.assert_allclose(S[i], jones.jones_to_stokes(v))
        np.testing.assert_allclose(jones.jones_to_stokes(np.array([[1], [1j]])), [2, 0, 0, 2], atol=1e-12)
        self.assertEqual(jones.jones_to_stokes(np.ones((3, 4, 2))).shape, (3, 4, 4))

    def test_field_elliptical_array_shape(self):
        """field_elliptical returns (N, 2) for array angles, like field_linear."""
        azimuth = np.array([0, 0.5, 1.0])
        J = jones.field_elliptical(azimuth, 0.2, phi_x=0.3)
        self.assertEqual(J.shape, (3, 2))
        self.assertEqual(jones.field_linear(azimuth).shape, (3, 2))
        for i, az in enumerate(azimuth):
            np.testing.assert_allclose(J[i], jones.field_elliptical(az, 0.2, phi_x=0.3))

    def test_zero_field(self):
        """A zero field has zero ellipticity, as its ellipticity angle already was."""
        self.assertEqual(jones.ellipticity([0, 0]), 0)
        self.assertEqual(jones.ellipticity_angle([0, 0]), 0)

    def test_convention_is_shared(self):
        """The numeric, symbolic and top-level switches all change one shared setting."""
        import pypolar  # pylint: disable=import-outside-toplevel
        from pypolar import sym_jones  # pylint: disable=import-outside-toplevel

        try:
            for switch in (jones.use_alternate_convention, sym_jones.use_alternate_convention):
                for state in (True, False):
                    with self.subTest(switch=switch.__module__, state=state):
                        switch(state)
                        self.assertIs(jones.alternate_sign_convention, state)
                        self.assertIs(sym_jones.alternate_sign_convention, state)
            with self.assertWarns(FutureWarning):
                pypolar.use_alternate_convention(True)
            self.assertTrue(jones.alternate_sign_convention)
        finally:
            jones.use_alternate_convention(False)

    def test_polarization_variable_without_Ex(self):
        """With Ex = 0 the polarization variable is infinite, as amplitude_ratio is."""
        self.assertTrue(np.isinf(jones.polarization_variable([0, 1])))
        self.assertTrue(np.isinf(jones.polarization_variable(np.array([0, 1]))))
        self.assertTrue(np.isinf(jones.amplitude_ratio([0, 1])))


if __name__ == "__main__":
    unittest.main()
