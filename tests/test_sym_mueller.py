"""Unit tests for symbolic Mueller/Stokes vector operations."""

import doctest
import io
import unittest
from contextlib import redirect_stdout

import numpy as np
import sympy
from pypolar import jones
from pypolar import mueller
from pypolar import sym_jones
from pypolar import sym_mueller


class TestSymMuellerConstructors(unittest.TestCase):
    """Test symbolic Stokes constructors and interpretation helpers."""

    def test_stokes_constructors(self):
        """Canonical symbolic constructors should match expected vectors."""
        self.assertEqual(sym_mueller.stokes_horizontal(), sympy.Matrix([1, 1, 0, 0]))
        self.assertEqual(sym_mueller.stokes_vertical(), sympy.Matrix([1, -1, 0, 0]))
        self.assertEqual(sym_mueller.stokes_right_circular(), sympy.Matrix([1, 0, 0, 1]))
        self.assertEqual(sym_mueller.stokes_left_circular(), sympy.Matrix([1, 0, 0, -1]))
        self.assertEqual(sym_mueller.stokes_unpolarized(), sympy.Matrix([1, 0, 0, 0]))
        self.assertEqual(sym_mueller.stokes_linear(sympy.pi / 4), sympy.Matrix([1, 0, 1, 0]))

        S_ellips = sym_mueller.stokes_ellipsometry(1, 0)
        self.assertEqual(sympy.simplify(S_ellips), sympy.Matrix([1, 0, 1, 0]))

        S_ellip = sym_mueller.stokes_elliptical(1, 0, 0)
        self.assertEqual(sympy.simplify(S_ellip), sym_mueller.stokes_horizontal())

        self.assertEqual(sym_mueller.stokes_components(1, 2, 3, 4), sympy.Matrix([1, 2, 3, 4]))

    def test_intensity_and_dop(self):
        """Intensity and DOP should evaluate correctly for common states."""
        S = sym_mueller.stokes_left_circular()
        self.assertEqual(sym_mueller.intensity(S), 1)
        self.assertEqual(sympy.simplify(sym_mueller.degree_of_polarization(S)), 1)
        self.assertEqual(sympy.simplify(sym_mueller.degree_of_polarization(sym_mueller.stokes_unpolarized())), 0)
        self.assertEqual(sympy.simplify(sym_mueller.degree_of_polarization(sympy.Matrix([0, 1, 2, 3]))), 0)

        S = sympy.Matrix([1, sympy.Rational(1, 2), 0, 0])
        self.assertEqual(sympy.simplify(sym_mueller.degree_of_polarization(S)), sympy.Rational(1, 2))

    def test_ellipse_helpers_known_states(self):
        """Orientation, ellipticity, and axes should match canonical states."""
        H = sym_mueller.stokes_horizontal()
        self.assertEqual(sympy.simplify(sym_mueller.ellipse_orientation(H)), 0)
        self.assertEqual(sympy.simplify(sym_mueller.ellipticity_angle(H)), 0)
        A, B = sym_mueller.ellipse_axes(H)
        self.assertEqual(sympy.simplify(A), 1)
        self.assertEqual(sympy.simplify(B), 0)

        V = sym_mueller.stokes_vertical()
        self.assertEqual(sympy.simplify(sym_mueller.ellipse_orientation(V) - sympy.pi / 2), 0)

        R = sym_mueller.stokes_right_circular()
        self.assertEqual(sympy.simplify(sym_mueller.ellipticity_angle(R) - sympy.pi / 4), 0)


class TestSymMuellerOperators(unittest.TestCase):
    """Test symbolic Mueller matrix operators."""

    def test_basic_operator_identities(self):
        """Mirror, attenuator, rotation, and waveplate wrappers should match definitions."""
        self.assertEqual(
            sym_mueller.op_mirror(),
            sympy.Matrix([[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, -1, 0], [0, 0, 0, -1]]),
        )
        self.assertEqual(sym_mueller.op_attenuator(sympy.Rational(1, 3)), sympy.Rational(1, 3) * sympy.eye(4))
        self.assertEqual(sym_mueller.op_attenuator(sympy.Rational(1, 100)), sympy.Rational(1, 100) * sympy.eye(4))

        theta = sympy.Symbol("theta", real=True)
        self.assertEqual(sympy.simplify(sym_mueller.op_rotation(theta) * sym_mueller.op_rotation(-theta)), sympy.eye(4))

        theta2 = sympy.Symbol("theta2", real=True)
        self.assertEqual(
            sympy.simplify(sym_mueller.op_quarter_wave_plate(theta2) - sym_mueller.op_retarder(theta2, sympy.pi / 2)),
            sympy.zeros(4),
        )
        self.assertEqual(
            sympy.simplify(sym_mueller.op_half_wave_plate(theta2) - sym_mueller.op_retarder(theta2, sympy.pi)),
            sympy.zeros(4),
        )

    def test_linear_polarizer_at_zero(self):
        """A zero-angle polarizer should transmit horizontal Stokes state."""
        P0 = sym_mueller.op_linear_polarizer(0)
        self.assertEqual(
            sympy.simplify(P0 * sym_mueller.stokes_horizontal() - sym_mueller.stokes_horizontal()), sympy.zeros(4, 1)
        )

    def test_fresnel_operators_match_numeric(self):
        """Symbolic Fresnel operators should match numeric Mueller operators on evaluation."""
        m = 1.5 - 0.1j
        theta = np.radians(30)

        R_sym = np.array(sym_mueller.op_fresnel_reflection(m, theta).evalf(), dtype=complex)
        R_num = jones.jones_op_to_mueller_op(jones.op_fresnel_reflection(m, theta))
        self.assertTrue(np.allclose(R_sym.imag, 0, atol=1e-12))
        self.assertTrue(np.allclose(R_sym.real, R_num))

        T_sym = np.array(sym_mueller.op_fresnel_transmission(m, theta).evalf(), dtype=complex)
        T_num = mueller.op_fresnel_transmission(m, theta)
        self.assertTrue(np.allclose(T_sym.imag, 0, atol=1e-12))
        self.assertTrue(np.allclose(T_sym.real, T_num))

    def test_fresnel_operators_with_nonunity_incident_index(self):
        """Symbolic Fresnel Mueller operators should support n_i != 1."""
        m = 1.33
        theta = np.radians(45)
        n_i = 1.5

        R_sym = np.array(sym_mueller.op_fresnel_reflection(m, theta, n_i=n_i).evalf(), dtype=complex)
        R_num = jones.jones_op_to_mueller_op(jones.op_fresnel_reflection(m, theta, n_i=n_i))
        self.assertTrue(np.allclose(R_sym.imag, 0, atol=1e-12))
        self.assertTrue(np.allclose(R_sym.real, R_num))

        T_sym = np.array(sym_mueller.op_fresnel_transmission(m, theta, n_i=n_i).evalf(), dtype=complex)
        T_num = mueller.op_fresnel_transmission(m, theta, n_i=n_i)
        self.assertTrue(np.allclose(T_sym.imag, 0, atol=1e-12))
        self.assertTrue(np.allclose(T_sym.real, T_num))

    def test_fresnel_reflection_accepts_symbolic_inputs(self):
        """Reflection operator should support symbolic refractive index and angle."""
        m = sympy.Symbol("m")
        theta = sympy.Symbol("theta")
        R = sym_mueller.op_fresnel_reflection(m, theta)
        self.assertEqual(R.shape, (4, 4))
        self.assertIn(m, R.free_symbols)
        self.assertIn(theta, R.free_symbols)


class TestSymMuellerConversions(unittest.TestCase):
    """Test symbolic Stokes/Mueller conversion helpers."""

    def test_stokes_to_jones_known_states(self):
        """Symbolic Stokes-to-Jones conversion should match canonical states."""
        H = sym_mueller.stokes_to_jones(sym_mueller.stokes_horizontal())
        self.assertEqual(sympy.simplify(H), sympy.Matrix([1, 0]))

        V = sym_mueller.stokes_to_jones(sym_mueller.stokes_vertical())
        self.assertEqual(sympy.simplify(V), sympy.Matrix([0, 1]))

        R = sym_mueller.stokes_to_jones(sym_mueller.stokes_right_circular())
        self.assertEqual(sympy.simplify(R), sympy.Matrix([sympy.sqrt(2) / 2, sympy.I * sympy.sqrt(2) / 2]))

        U = sym_mueller.stokes_to_jones(sym_mueller.stokes_unpolarized())
        self.assertEqual(sympy.simplify(U), sympy.Matrix([0, 0]))

        Z = sym_mueller.stokes_to_jones(sympy.Matrix([0, 0, 0, 0]))
        self.assertEqual(sympy.simplify(Z), sympy.Matrix([0, 0]))

    def test_mueller_to_jones_known_matrices(self):
        """Symbolic Mueller-to-Jones conversion should match known matrices."""
        JI = sym_mueller.mueller_to_jones(sympy.eye(4))
        self.assertEqual(sympy.simplify(JI), sympy.eye(2))

        MM = sympy.diag(1, 1, -1, -1)
        JM = sym_mueller.mueller_to_jones(MM)
        self.assertEqual(sympy.simplify(JM[0, 0]), 1)
        self.assertEqual(sympy.simplify(JM[0, 1]), 0)
        self.assertEqual(sympy.simplify(JM[1, 0]), 0)
        self.assertEqual(sympy.simplify(JM[1, 1]), -1)


class TestSymMuellerInterpret(unittest.TestCase):
    """Test symbolic Mueller/Stokes interpretation helper."""

    def test_interpret_stokes_vector_summary(self):
        """Interpret should summarize symbolic Stokes vectors."""
        with redirect_stdout(io.StringIO()):
            summary = sym_mueller.interpret(sym_mueller.stokes_horizontal())
        self.assertIsInstance(summary, str)
        self.assertIn("I = 1", summary)
        self.assertIn("Degree of polarization = 1", summary)
        self.assertIn("Fully polarized light", summary)
        self.assertIn("Linear polarization at 0.0° CCW from x-axis", summary)

    def test_interpret_rejects_malformed_and_unphysical_inputs(self):
        """Interpret should report malformed shape and unphysical numeric vectors."""
        with redirect_stdout(io.StringIO()):
            bad_shape = sym_mueller.interpret(sympy.Matrix([[1, 2, 3]]))
        self.assertIn("Malformed input:", bad_shape)

        with redirect_stdout(io.StringIO()):
            unphysical = sym_mueller.interpret(sympy.Matrix([1, 2, 0, 0]))
        self.assertIn("Physically impossible Stokes vector", unphysical)

    def test_interpret_mueller_matrix_path(self):
        """Interpret should provide matrix admissibility diagnostics for 4x4 input."""
        with redirect_stdout(io.StringIO()):
            summary = sym_mueller.interpret(sympy.eye(4))
        self.assertIn("Mueller matrix", summary)
        self.assertIn("Physically realizable", summary)


class TestSymbolicInterpretEdgeCases(unittest.TestCase):
    """sym_mueller.interpret() diagnostics for unusual input."""

    def _interpret(self, S):
        buf = io.StringIO()
        with redirect_stdout(buf):
            return sym_mueller.interpret(S)

    def test_malformed(self):
        """Unconvertible, non-finite and complex inputs are malformed."""
        self.assertIn("convertible", self._interpret("abc"))
        self.assertIn("NaN or infinite", self._interpret([1, sympy.oo, 0, 0]))
        self.assertIn("must be real", self._interpret([1, sympy.I, 0, 0]))

    def test_row_vector(self):
        """A 1x4 row vector is accepted."""
        self.assertIn("Unpolarized", self._interpret(sympy.Matrix([[1, 0, 0, 0]])))

    def test_impossible_stokes_vectors(self):
        """Negative intensity and polarization without intensity are impossible."""
        self.assertIn("intensity I must be >= 0", self._interpret([-1, 0, 0, 0]))
        self.assertIn("zero intensity", self._interpret([0, 1, 0, 0]))

    def test_no_light_and_partial(self):
        """Zero vector, partial polarization and an undetermined symbolic state."""
        self.assertIn("No light", self._interpret([0, 0, 0, 0]))
        self.assertIn("Partially polarized", self._interpret([1, sympy.Rational(1, 2), 0, 0]))
        x = sympy.Symbol("x", positive=True)
        self.assertIn("undetermined", self._interpret([1, x, 0, 0]))

    def test_mueller_matrix_warnings(self):
        """Unphysical symbolic Mueller matrices produce the matching warnings."""
        self.assertIn("M[0,0] is negative", self._interpret(-sympy.eye(4)))
        self.assertIn("M[0,0] is zero while other entries are non-zero",
                      self._interpret(sympy.diag(0, 1, 0, 0)))
        D = sympy.Matrix([[1, 2, 0, 0], [0, 0, 0, 0], [0, 0, 0, 0], [0, 0, 0, 0]])
        self.assertIn("Diattenuation > 1", self._interpret(D))
        self.assertIn("Polarizance > 1", self._interpret(D.T))
        self.assertNotIn("M[0,0] is zero while", self._interpret(sympy.zeros(4, 4)))


class TestSymMuellerParity(unittest.TestCase):
    """sym_mueller gives the same numbers as mueller."""

    def test_stokes_to_jones_matches_numeric(self):
        """Partially polarized elliptical light converts the same way."""
        S = [1, 0.2, 0.3, 0.4]
        got = np.array(sympy.N(sym_mueller.stokes_to_jones(sympy.Matrix(S))), dtype=complex).squeeze()
        np.testing.assert_allclose(got, mueller.stokes_to_jones(np.array(S)), atol=1e-12)

    def test_mueller_to_jones_alternate_convention(self):
        """mueller_to_jones is conjugated in the alternate convention, like sym_jones operators."""
        M = sym_mueller.op_retarder(0, sympy.pi / 2)
        default = sym_mueller.mueller_to_jones(M)
        sym_jones.use_alternate_convention(True)
        try:
            alt = sym_mueller.mueller_to_jones(M)
        finally:
            sym_jones.use_alternate_convention(False)
        self.assertEqual(sympy.simplify(alt - sympy.conjugate(default)), sympy.zeros(2, 2))

    def test_stokes_to_jones_alternate_convention(self):
        """In the alternate convention the Jones vector is conjugated, as in mueller.stokes_to_jones."""
        sym_jones.use_alternate_convention(True)
        try:
            R = sym_mueller.stokes_to_jones(sym_mueller.stokes_right_circular())
            self.assertEqual(sympy.simplify(R - sym_jones.field_right_circular()), sympy.zeros(2, 1))
        finally:
            sym_jones.use_alternate_convention(False)

    def test_stokes_to_jones_with_symbol(self):
        """Substituting Q = -1 afterwards still gives vertical light."""
        Q = sympy.Symbol("Q", real=True)
        J = sym_mueller.stokes_to_jones(sympy.Matrix([1, Q, 0, 0])).subs(Q, -1)
        self.assertEqual(sympy.simplify(J), sympy.Matrix([0, 1]))

    def test_stokes_elliptical_takes_axis_ratio(self):
        """The third argument is b/a, as in mueller.stokes_elliptical."""
        got = np.array(sympy.N(sym_mueller.stokes_elliptical(0.7, 0.3, 0.2)), dtype=float).squeeze()
        np.testing.assert_allclose(got, mueller.stokes_elliptical(0.7, 0.3, 0.2), atol=1e-12)

    def test_circular_orientation_is_zero(self):
        """Orientation of circular light is reported as 0, not NaN."""
        self.assertEqual(sym_mueller.ellipse_orientation(sym_mueller.stokes_right_circular()), 0)



class TestSymPartialPolarization(unittest.TestCase):
    """The symbolic ellipse helpers describe the polarized part, like the numeric ones."""

    def test_partially_polarized(self):
        """Symbolic and numeric agree for partially polarized and unpolarized light."""
        for S in ([1, 0, 0, sympy.Rational(1, 2)], [2, sympy.Rational(1, 2), 0, 0], [1, 0, 0, 0]):
            with self.subTest(S=S):
                SS = sympy.Matrix(S)
                Sn = np.array(S, dtype=float)
                self.assertAlmostEqual(float(sym_mueller.ellipticity_angle(SS)), mueller.ellipticity_angle(Sn))
                A, B = sym_mueller.ellipse_axes(SS)
                An, Bn = mueller.ellipse_axes(Sn)
                self.assertAlmostEqual(float(A), An)
                self.assertAlmostEqual(float(B), Bn)


class TestSymMuellerToJonesCheck(unittest.TestCase):
    """The symbolic mueller_to_jones rejects numeric depolarizing matrices."""

    def test_depolarizing_raises(self):
        """A numeric depolarizer raises; symbolic and pure matrices convert."""
        with self.assertRaises(ValueError):
            sym_mueller.mueller_to_jones(sympy.diag(1, 0, 0, 0))
        theta = sympy.Symbol("theta", real=True)
        self.assertEqual(sym_mueller.mueller_to_jones(sym_mueller.op_linear_polarizer(theta)).shape, (2, 2))
        J = sym_mueller.mueller_to_jones(sym_mueller.op_linear_polarizer(0))
        self.assertEqual(sympy.simplify(J - sympy.Matrix([[1, 0], [0, 0]])), sympy.zeros(2, 2))

    def test_matches_numeric_for_asymmetric_jones(self):
        """The symbolic conversion agrees with the numeric one when |J01| != |J10|."""
        M = jones.jones_op_to_mueller_op(np.array([[1, 0.5j], [0.2, 0.7]]))
        J = np.array(sympy.Matrix(sym_mueller.mueller_to_jones(sympy.Matrix(M))).evalf(), dtype=complex)
        np.testing.assert_allclose(J, mueller.mueller_to_jones(M), atol=1e-12)


class TestSymInterpretMatchesNumeric(unittest.TestCase):
    """sym_mueller.interpret() follows mueller.interpret(), with exact values."""

    def test_no_printing(self):
        """Like mueller.interpret(), the symbolic version returns its text without printing it."""
        buf = io.StringIO()
        with redirect_stdout(buf):
            sym_mueller.interpret(sym_mueller.stokes_horizontal())
            sym_mueller.interpret(sympy.eye(4))
            sym_mueller.interpret([1, 2, 3])
        self.assertEqual(buf.getvalue(), "")

    def test_numeric_vectors_match(self):
        """Without symbols, the description after the exact values is the numeric one."""
        vectors = (
            [1, 0, 0, 0],
            [2, sympy.Rational(3, 5), 0, sympy.Rational(4, 5)],
            [1, 0, 0, -1],
            [1, sympy.Rational(1, 2), 0, 0],
            [0, 0, 0, 0],
            [1, 2, 0, 0],
        )
        for S in vectors:
            with self.subTest(S=S):
                sym_text = sym_mueller.interpret(S).splitlines()
                num_text = mueller.interpret(np.array(S, dtype=float)).splitlines()
                if num_text[0].startswith("I = "):
                    self.assertEqual(sym_text[5:], num_text[5:])
                else:
                    self.assertEqual(sym_text, num_text)

    def test_exact_values(self):
        """Stokes parameters and the degree of polarization are exact."""
        text = sym_mueller.interpret(sym_mueller.stokes_linear(sympy.pi / 12))
        self.assertIn("Q = sqrt(3)/2", text)
        self.assertIn("Linear polarization at 15.0° CCW from x-axis", text)
        self.assertIn("Degree of polarization = 1/2", sym_mueller.interpret([2, 0, 0, 1]))

    def test_numeric_matrices_use_cloude(self):
        """A matrix without symbols gets the numeric description, including Cloude's test."""
        self.assertIn("negative eigenvalue -0.5 (Cloude's test)", sym_mueller.interpret(sympy.diag(1, 1, 1, -1)))
        self.assertEqual(
            sym_mueller.interpret(sym_mueller.op_linear_polarizer(sympy.pi / 6)),
            mueller.interpret(mueller.op_linear_polarizer(np.pi / 6)),
        )
        self.assertIn("Zero matrix", sym_mueller.interpret(sympy.zeros(4, 4)))

    def test_symbolic_matrix(self):
        """A matrix with symbols gets its properties as expressions."""
        theta = sympy.Symbol("theta", real=True)
        text = sym_mueller.interpret(sym_mueller.op_linear_polarizer(theta))
        self.assertIn("transmittance for unpolarized light = 1/2", text)
        self.assertIn("diattenuation = 1", text)
        self.assertIn("depolarization index = 1", text)
        self.assertIn("Cloude's test of realizability needs values for the symbols", text)

    def test_symbolic_vectors(self):
        """Handedness, circular light and angles are reported when SymPy can decide them."""
        x = sympy.Symbol("x", positive=True)
        theta = sympy.Symbol("theta", real=True)
        self.assertIn("Right circular polarization", sym_mueller.interpret([1, 0, 0, x]))
        text = sym_mueller.interpret([1, 0, x / 2, -x / 2])
        self.assertIn("Left elliptical polarization", text)
        self.assertIn("azimuth = 45.0° CCW from x-axis", text)
        self.assertIn("ellipticity angle = -22.5°", text)
        text = sym_mueller.interpret([1, sympy.cos(theta) / 2, 0, sympy.sin(theta) / 2])
        self.assertIn("handedness follows the sign of V", text)
        self.assertIn("radians", text)
        self.assertIn("Partially polarized: polarized intensity = 1/2, unpolarized intensity = 1/2", text)

    def test_symbolic_diagnostics(self):
        """Impossible symbolic vectors and matrices are reported when SymPy can prove it."""
        x = sympy.Symbol("x", positive=True)
        self.assertIn("intensity I must be >= 0", sym_mueller.interpret([-x, 0, 0, 0]))
        self.assertIn("zero intensity", sym_mueller.interpret([0, x, 0, 0]))
        self.assertIn("exceeds I", sym_mueller.interpret([x, 2 * x, 0, 0]))
        self.assertIn("Unpolarized light", sym_mueller.interpret([x, 0, 0, 0]))
        theta = sympy.Symbol("theta", real=True)
        text = sym_mueller.interpret(sym_mueller.stokes_linear(theta))
        self.assertIn("Fully polarized light", text)
        self.assertIn("Linear polarization at", text)
        self.assertIn("M[0,0] is negative", sym_mueller.interpret(-x * sympy.eye(4)))
        self.assertIn("M[0,0] is zero while other entries are non-zero", sym_mueller.interpret(sympy.diag(0, x, 0, 0)))
        D = sympy.Matrix([[x, 2 * x, 0, 0], [0, 0, 0, 0], [0, 0, 0, 0], [0, 0, 0, 0]])
        self.assertIn("Diattenuation > 1", sym_mueller.interpret(D))
        self.assertIn("Polarizance > 1", sym_mueller.interpret(D.T))

    def test_docstring_examples(self):
        """The examples in the docstring are correct."""
        runner = doctest.DocTestRunner()
        for test in doctest.DocTestFinder().find(sym_mueller.interpret, globs=vars(sym_mueller)):
            runner.run(test)
        self.assertEqual(runner.summarize(verbose=False).failed, 0)


class TestSymLuChipman(unittest.TestCase):
    """sym_mueller.lu_chipman() agrees with mueller.lu_chipman() for numeric matrices."""

    def test_agrees_with_numeric(self):
        """Parts and parameters match the numeric decomposition."""
        M = sym_mueller.op_rotation(sympy.pi / 9) * sym_mueller.op_retarder(sympy.pi / 6, sympy.pi / 3)
        M = M * sym_mueller.op_attenuator(sympy.Rational(1, 2))
        Mn = np.array(M.evalf(), dtype=float)
        for got, want in zip(sym_mueller.lu_chipman(M), mueller.lu_chipman(Mn)):
            self.assertIsInstance(got, sympy.Matrix)
            np.testing.assert_allclose(np.array(got, dtype=float), want, atol=1e-14)
        params = sym_mueller.lu_chipman_parameters(M)
        for key, want in mueller.lu_chipman_parameters(Mn).items():
            got = params[key]
            if np.ndim(want):
                self.assertEqual(got.shape, (3, 1))
            else:
                self.assertIsInstance(got, sympy.Float)
            np.testing.assert_allclose(np.array(got, dtype=float).reshape(np.shape(want)), want, atol=1e-14)

    def test_symbols_rejected(self):
        """A matrix with symbols raises ValueError naming them."""
        theta = sympy.Symbol("theta", real=True)
        with self.assertRaisesRegex(ValueError, "theta"):
            sym_mueller.lu_chipman(sym_mueller.op_linear_polarizer(theta))
        with self.assertRaisesRegex(ValueError, "theta"):
            sym_mueller.lu_chipman_parameters(sym_mueller.op_linear_polarizer(theta))


if __name__ == "__main__":
    unittest.main()
