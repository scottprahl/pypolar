"""Unit tests for symbolic Jones vector operations."""

import doctest
import io
import unittest
from contextlib import redirect_stdout

import numpy as np
import sympy
from pypolar import jones
from pypolar import sym_jones
from pypolar import fresnel
from pypolar import sym_fresnel


class TestSymJones(unittest.TestCase):
    """Test symbolic Jones helpers."""

    def test_ellipse_orientation_linear(self):
        """Test that orientation for linear polarization is computed as a scalar expression."""
        theta = sympy.pi / 6
        J = sym_jones.field_linear(theta)
        psi = sym_jones.ellipse_orientation(J)
        self.assertEqual(sympy.simplify(psi - theta), 0)

    def test_ellipse_axes_linear(self):
        """Test that ellipse axes are returned without unpack errors."""
        theta = sympy.pi / 6
        J = sym_jones.field_linear(theta)
        a, b = sym_jones.ellipse_axes(J)
        self.assertEqual(sympy.simplify(a), 1)
        self.assertEqual(sympy.simplify(b), 0)

    def test_fresnel_transmission_operator_matches_symbolic_field_amplitudes(self):
        """Symbolic Jones Fresnel transmission should return Fresnel field amplitudes."""
        m = sympy.Rational(3, 2)
        theta = sympy.pi / 4
        J = sym_jones.op_fresnel_transmission(m, theta)
        self.assertEqual(sympy.simplify(J[0, 0] - sym_fresnel.t_par_amplitude(m, theta)), 0)
        self.assertEqual(sympy.simplify(J[1, 1] - sym_fresnel.t_per_amplitude(m, theta)), 0)

    def test_fresnel_transmission_operator_matches_numeric_field_amplitudes_under_tir(self):
        """Symbolic Jones Fresnel transmission should preserve complex TIR amplitudes."""
        m = sympy.Rational(4, 5)
        theta = 70 * sympy.pi / 180
        J = sym_jones.op_fresnel_transmission(m, theta)
        tpar = fresnel.t_par_amplitude(float(m), float(sympy.N(theta)))
        tper = fresnel.t_per_amplitude(float(m), float(sympy.N(theta)))
        self.assertAlmostEqual(complex(sympy.N(J[0, 0])), tpar, places=12)
        self.assertAlmostEqual(complex(sympy.N(J[1, 1])), tper, places=12)
        self.assertGreater(abs(complex(sympy.N(J[0, 0]))), 0)
        self.assertGreater(abs(complex(sympy.N(J[1, 1]))), 0)

    def test_fresnel_operators_with_nonunity_incident_index(self):
        """Symbolic Jones Fresnel operators should support n_i != 1."""
        m = sympy.Integer(1)
        n_i = sympy.Rational(3, 2)
        theta = sympy.pi / 6

        R = sym_jones.op_fresnel_reflection(m, theta, n_i=n_i)
        T = sym_jones.op_fresnel_transmission(m, theta, n_i=n_i)

        theta_num = float(sympy.N(theta))
        m_num = float(sympy.N(m))
        n_i_num = float(sympy.N(n_i))
        self.assertAlmostEqual(
            complex(sympy.N(R[0, 0])), fresnel.r_par_amplitude(m_num, theta_num, n_i=n_i_num), places=12
        )
        self.assertAlmostEqual(
            complex(sympy.N(R[1, 1])), fresnel.r_per_amplitude(m_num, theta_num, n_i=n_i_num), places=12
        )
        self.assertAlmostEqual(
            complex(sympy.N(T[0, 0])), fresnel.t_par_amplitude(m_num, theta_num, n_i=n_i_num), places=12
        )
        self.assertAlmostEqual(
            complex(sympy.N(T[1, 1])), fresnel.t_per_amplitude(m_num, theta_num, n_i=n_i_num), places=12
        )

    def test_field_constructors_and_phase(self):
        """Symbolic field constructors and phase helper should match conventions."""
        self.assertEqual(sym_jones.field_horizontal(), sym_jones.field_linear(0))
        self.assertEqual(sym_jones.field_vertical(), sym_jones.field_linear(sympy.pi / 2))

        phase_r = sym_jones.phase(sym_jones.field_right_circular())
        phase_l = sym_jones.phase(sym_jones.field_left_circular())
        self.assertEqual(sympy.simplify(phase_r - sympy.pi / 2), 0)
        self.assertEqual(sympy.simplify(phase_l + sympy.pi / 2), 0)

    def test_field_ellipsometry_constructor(self):
        """Ellipsometry constructor should reproduce expected symbolic Jones vectors."""
        J = sym_jones.field_ellipsometry(1, 0)
        self.assertEqual(sympy.simplify(J), sympy.Matrix([sympy.sqrt(2) / 2, sympy.sqrt(2) / 2]))

    def test_symbolic_operator_basics(self):
        """Symbolic Jones operators should satisfy basic projection and inversion identities."""
        H = sym_jones.field_horizontal()
        V = sym_jones.field_vertical()
        P0 = sym_jones.op_linear_polarizer(0)
        self.assertEqual(P0 * H, H)
        self.assertEqual(P0 * V, sympy.Matrix([0, 0]))

        theta = sympy.Symbol("theta", real=True)
        R = sym_jones.op_rotation(theta)
        self.assertEqual(sympy.simplify(R * sym_jones.op_rotation(-theta)), sympy.eye(2))

        self.assertEqual(sym_jones.op_mirror(), sympy.Matrix([[1, 0], [0, -1]]))

        self.assertEqual(
            sym_jones.op_attenuator(sympy.Rational(1, 4)),
            sympy.Matrix([[sympy.Rational(1, 2), 0], [0, sympy.Rational(1, 2)]]),
        )

        theta2 = sympy.Symbol("theta2", real=True)
        self.assertEqual(
            sympy.simplify(sym_jones.op_quarter_wave_plate(theta2) - sym_jones.op_retarder(theta2, sympy.pi / 2)),
            sympy.zeros(2),
        )
        self.assertEqual(
            sympy.simplify(sym_jones.op_half_wave_plate(theta2) - sym_jones.op_retarder(theta2, sympy.pi)),
            sympy.zeros(2),
        )

        t = sympy.Rational(1, 100)
        self.assertEqual(
            sym_jones.op_attenuator(t),
            sympy.Matrix([[sympy.Rational(1, 10), 0], [0, sympy.Rational(1, 10)]]),
        )

    def test_intensity_and_elliptical_constructors(self):
        """Intensity helper and elliptical constructors should match expected behavior."""
        J = sym_jones.field_right_circular()
        intensity = sym_jones.intensity(J)
        self.assertEqual(sympy.simplify(intensity[0] - 1), 0)

        A = 1 + sympy.I
        B = 2 - sympy.I
        J2 = sym_jones.field_components(A, B)
        self.assertEqual(J2, sympy.Matrix([A, B]))

        azimuth = sympy.pi / 9
        ell = sympy.pi / 18
        phi_x = sympy.Rational(1, 5)
        E_0 = sympy.Rational(23, 10)
        Js = sym_jones.field_elliptical(azimuth, ell, phi_x=phi_x, E_0=E_0)
        Jn = jones.field_elliptical(
            float(sympy.N(azimuth)), float(sympy.N(ell)), phi_x=float(sympy.N(phi_x)), E_0=float(sympy.N(E_0))
        )
        self.assertTrue(
            np.allclose(
                np.array([complex(sympy.N(Js[0])), complex(sympy.N(Js[1]))]),
                np.array([complex(Jn[0]), complex(Jn[1])]),
            )
        )
        self.assertEqual(sympy.simplify(sym_jones.ellipticity_angle(sym_jones.field_linear(sympy.pi / 6))), 0)

    def test_aliases_and_ratio_helpers(self):
        """Backward-compatible aliases should map to new names and ratio helpers should work."""
        J = sym_jones.field_linear(sympy.pi / 6)
        self.assertEqual(sympy.simplify(sym_jones.ellipse_azimuth(J) - sym_jones.ellipse_orientation(J)), 0)
        self.assertEqual(sympy.simplify(sym_jones.ellipticity(J)), 0)

        J2 = sympy.Matrix([1, 2 * sympy.I])
        self.assertEqual(sympy.simplify(sym_jones.amplitude_ratio(J2) - 2), 0)
        self.assertEqual(sympy.simplify(sym_jones.amplitude_ratio_angle(J2) - sympy.atan(2)), 0)
        self.assertEqual(sympy.simplify(sym_jones.polarization_variable(J2) - 2 * sympy.I), 0)

    def test_interpret_and_convention_toggle(self):
        """Interpret should produce a summary string and convention toggle should conjugate constructors."""
        summary = sym_jones.interpret(sym_jones.field_linear(sympy.pi / 4))
        self.assertIn("Intensity is 1", summary)
        self.assertIn("Phase difference phi_y - phi_x is 0.0°", summary)
        self.assertIn("Linear polarization at 45.0° CCW from x-axis", summary)

        buf = io.StringIO()
        with redirect_stdout(buf):
            bad = sym_jones.interpret(sympy.Matrix([1, 2, 3]))
        self.assertEqual(bad, "Malformed input: Jones vector must have exactly two elements")
        self.assertEqual(buf.getvalue(), "")  # returned, not printed, like jones.interpret()

        prev = sym_jones.alternate_sign_convention
        try:
            sym_jones.use_alternate_convention(False)
            J_default = sym_jones.field_right_circular()
            sym_jones.use_alternate_convention(True)
            J_alt = sym_jones.field_right_circular()
            self.assertEqual(sympy.simplify(J_alt - sympy.conjugate(J_default)), sympy.zeros(2, 1))
        finally:
            sym_jones.use_alternate_convention(prev)

    def test_symbolic_fresnel_reflection_matches_symbolic_amplitudes(self):
        """Symbolic reflection operator should map directly to symbolic Fresnel amplitudes."""
        m = sympy.Rational(3, 2)
        n_i = sympy.Rational(6, 5)
        theta = sympy.pi / 7
        m_rel = m / n_i
        R = sym_jones.op_fresnel_reflection(m, theta, n_i=n_i)
        self.assertEqual(sympy.simplify(R[0, 0] - sym_fresnel.r_par_amplitude(m_rel, theta)), 0)
        self.assertEqual(sympy.simplify(R[1, 1] - sym_fresnel.r_per_amplitude(m_rel, theta)), 0)

    def test_symbolic_jones_to_stokes_known_states(self):
        """Jones-to-Stokes conversion should match canonical symbolic circular states."""
        self.assertEqual(
            sympy.simplify(sym_jones.jones_to_stokes(sym_jones.field_right_circular())),
            sympy.Matrix([1, 0, 0, 1]),
        )
        self.assertEqual(
            sympy.simplify(sym_jones.jones_to_stokes(sym_jones.field_left_circular())),
            sympy.Matrix([1, 0, 0, -1]),
        )

    def test_symbolic_jones_op_to_mueller_op_known_matrices(self):
        """Jones-operator conversion should reproduce known Mueller operators."""
        self.assertEqual(sympy.simplify(sym_jones.jones_op_to_mueller_op(sympy.eye(2))), sympy.eye(4))
        mirror_j = sympy.Matrix([[1, 0], [0, -1]])
        self.assertEqual(
            sympy.simplify(sym_jones.jones_op_to_mueller_op(mirror_j)),
            sympy.Matrix([[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, -1, 0], [0, 0, 0, -1]]),
        )


class TestSymbolicAlternateConvention(unittest.TestCase):
    """Symbolic fields are conjugated in the alternate convention."""

    def tearDown(self):
        """Restore the default convention."""
        sym_jones.use_alternate_convention(False)

    def test_fields_are_conjugated(self):
        """Each complex field constructor returns the conjugate of its default."""
        calls = (
            (sym_jones.field_left_circular, ()),
            (sym_jones.field_ellipsometry, (sympy.Rational(1, 2), sympy.pi / 3)),
            (sym_jones.field_elliptical, (sympy.pi / 6, sympy.pi / 8)),
            (sym_jones.field_components, (1, sympy.I)),
        )
        for func, args in calls:
            sym_jones.use_alternate_convention(False)
            default = func(*args)
            sym_jones.use_alternate_convention(True)
            self.assertEqual(sympy.simplify(func(*args) - sympy.conjugate(default)), sympy.zeros(*default.shape))

    def test_jones_to_stokes_accepts_row_vector(self):
        """A 1x2 row vector gives the same Stokes vector as a column vector."""
        J = sym_jones.field_linear(sympy.pi / 6)
        self.assertEqual(sympy.simplify(sym_jones.jones_to_stokes(J.T) - sym_jones.jones_to_stokes(J)),
                         sympy.zeros(4, 1))


def _num(x):
    """Evaluate a sympy matrix or expression as a complex numpy array."""
    return np.array(sympy.N(sympy.Matrix(x) if hasattr(x, "shape") else x), dtype=complex).squeeze()


class TestNumericParity(unittest.TestCase):
    """sym_jones gives the same numbers as jones, in both sign conventions."""

    def tearDown(self):
        """Restore the default convention in both modules."""
        jones.use_alternate_convention(False)
        sym_jones.use_alternate_convention(False)

    def test_parity_in_both_conventions(self):
        """Fields, operators, Stokes and Mueller conversions match the numeric module."""
        for alt in (False, True):
            jones.use_alternate_convention(alt)
            sym_jones.use_alternate_convention(alt)
            for name in ("field_right_circular", "field_left_circular"):
                np.testing.assert_allclose(_num(getattr(sym_jones, name)()), getattr(jones, name)(), atol=1e-12)
            for args in ((0.3, 0.7), (1.2, np.pi / 2)):
                np.testing.assert_allclose(_num(sym_jones.op_retarder(*args)), jones.op_retarder(*args), atol=1e-12)
            for name in ("op_fresnel_reflection", "op_fresnel_transmission"):
                got = _num(getattr(sym_jones, name)(1.5 - 0.2 * sympy.I, 1.2))
                np.testing.assert_allclose(got, getattr(jones, name)(1.5 - 0.2j, 1.2), atol=1e-12)
            J = jones.op_quarter_wave_plate(np.pi / 4)
            sJ = sym_jones.op_quarter_wave_plate(sympy.pi / 4)
            np.testing.assert_allclose(
                _num(sym_jones.jones_op_to_mueller_op(sJ)).real, jones.jones_op_to_mueller_op(J), atol=1e-12
            )
            for E, sE in (
                (jones.field_right_circular(), sym_jones.field_right_circular()),
                (jones.field_elliptical(0.3, 0.2), sym_jones.field_elliptical(0.3, 0.2)),
            ):
                got = _num(sym_jones.jones_to_stokes(sE)).real
                np.testing.assert_allclose(got, jones.jones_to_stokes(E), atol=1e-12)
            # a quarter-wave plate at 45 degrees makes horizontal light right circular
            S = sym_jones.jones_to_stokes(sJ * sym_jones.field_horizontal())
            np.testing.assert_allclose(_num(S), [1, 0, 0, 1], atol=1e-12)

    def test_ellipse_helpers_match_numeric(self):
        """Ellipticity angle, orientation and phase agree, including circular and zero components."""
        for E in (np.array([0.3, 0.9 * np.exp(-0.4j)]), np.array([1, 2j]) / np.sqrt(5), jones.field_left_circular()):
            sE = sympy.Matrix(E)
            self.assertAlmostEqual(float(sympy.N(sym_jones.ellipticity_angle(sE))), jones.ellipticity_angle(E))
        for E in (np.array([0.3, 0.9 * np.exp(-0.4j)]), np.array([1, 0.5j])):  # orientation is undefined for circular
            got = float(sympy.N(sym_jones.ellipse_orientation(sympy.Matrix(E))))
            self.assertAlmostEqual(got, jones.ellipse_azimuth(E))
        self.assertEqual(sym_jones.ellipse_orientation(sym_jones.field_right_circular()), 0)
        sE = sympy.Matrix([sympy.exp(-3 * sympy.I), sympy.exp(3 * sympy.I)])
        self.assertAlmostEqual(float(sympy.N(sym_jones.phase(sE))), jones.phase(np.exp([-3j, 3j])))
        self.assertEqual(sym_jones.phase(sympy.Matrix([0, 1])), 0)
        self.assertNotIn("nan", sym_jones.interpret(sym_jones.field_right_circular()))


class TestSymZeroField(unittest.TestCase):
    """Zero fields match the numeric module."""

    def test_zero_ellipticity(self):
        """The ellipticity of a zero field is 0, not NaN."""
        self.assertEqual(sym_jones.ellipticity(sympy.Matrix([0, 0])), 0)
        self.assertEqual(sym_jones.ellipticity(sympy.Matrix([1, sympy.I])), 1)


class TestSymInterpretMatchesNumeric(unittest.TestCase):
    """sym_jones.interpret() follows jones.interpret(), with exact values."""

    def tearDown(self):
        """Restore the default convention."""
        sym_jones.use_alternate_convention(False)

    def test_numeric_fields_match(self):
        """Without symbols, everything after the exact intensity is the numeric description."""
        fields = (
            [1, sympy.I],
            [1, -sympy.I],
            [1, sympy.I / 2],
            [sympy.Rational(1, 2), sympy.I],
            [1, 1],
            [sympy.exp(-sympy.I * sympy.pi), sympy.exp(-sympy.I * sympy.pi / 3)],
        )
        for alt in (False, True):
            sym_jones.use_alternate_convention(alt)
            for J in fields:
                with self.subTest(J=J, alt=alt):
                    want = jones.interpret(np.array([complex(v) for v in J])).splitlines()[1:]
                    self.assertEqual(sym_jones.interpret(sympy.Matrix(J)).splitlines()[1:], want)

    def test_exact_intensity_and_diagnostics(self):
        """The intensity is exact; malformed input and a zero field give the numeric diagnostics."""
        self.assertIn("Intensity is 5/4", sym_jones.interpret(sympy.Matrix([1, sympy.I / 2])))
        self.assertIn("zero intensity", sym_jones.interpret(sympy.Matrix([0, 0])))
        self.assertIn("NaN or infinite", sym_jones.interpret([1, sympy.oo]))
        self.assertIn("two numeric elements", sym_jones.interpret([object(), 1]))

    def test_symbolic_fields(self):
        """With symbols, handedness and angles are given when SymPy can decide them."""
        a = sympy.Symbol("a", positive=True)
        text = sym_jones.interpret(sympy.Matrix([1, a * sympy.I]))
        self.assertIn("Intensity is a**2 + 1", text)
        self.assertIn("Phase difference phi_y - phi_x is 90.0°", text)
        self.assertIn("Right elliptical polarization", text)
        self.assertIn("ellipticity angle = asin(2*a/(a**2 + 1))/2 radians", text)
        sym_jones.use_alternate_convention(True)
        self.assertIn("Left elliptical polarization", sym_jones.interpret(sympy.Matrix([1, a * sympy.I])))
        sym_jones.use_alternate_convention(False)
        self.assertIn("Linear polarization at 0.0°", sym_jones.interpret(sympy.Matrix([a, 0])))
        self.assertIn("Right circular polarization", sym_jones.interpret(sympy.Matrix([a, a * sympy.I])))
        delta = sympy.Symbol("delta", real=True)
        text = sym_jones.interpret(sympy.Matrix([a, a * sympy.exp(sympy.I * delta)]))
        self.assertIn("handedness follows the sign of V", text)
        self.assertIn("radians", text)

    def test_docstring_examples(self):
        """The examples in the docstring are correct."""
        runner = doctest.DocTestRunner()
        for test in doctest.DocTestFinder().find(sym_jones.interpret, globs=vars(sym_jones)):
            runner.run(test)
        self.assertEqual(runner.summarize(verbose=False).failed, 0)


if __name__ == "__main__":
    unittest.main()
