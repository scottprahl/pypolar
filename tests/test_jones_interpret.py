"""Branch-focused tests for :func:`pypolar.jones.interpret`."""

import doctest
import io
import unittest
from contextlib import redirect_stdout

import numpy as np
from pypolar import jones


class TestJonesInterpret(unittest.TestCase):
    """Exercise all reachable branches in jones.interpret()."""

    def setUp(self):
        """Use a fixed internal convention for branch-focused raw-vector tests."""
        self._prev = jones.alternate_sign_convention
        jones.use_alternate_convention(True)

    def tearDown(self):
        """Restore global Jones convention state."""
        jones.use_alternate_convention(self._prev)

    def test_interpret_rejects_wrong_length(self):
        """Non-2-element inputs should return a diagnostic string."""
        result = jones.interpret(np.array([1, 2, 3]))
        self.assertIsInstance(result, str)
        self.assertEqual(result, "Malformed input: Jones vector must have exactly two elements")

    def test_interpret_rejects_nonnumeric_and_nonfinite_inputs(self):
        """Malformed value types and non-finite values should be reported."""
        result_bad_type = jones.interpret(["a", "b"])
        self.assertEqual(result_bad_type, "Malformed input: Jones vector must contain two numeric elements")

        result_nonfinite = jones.interpret(np.array([1.0, np.inf]))
        self.assertEqual(result_nonfinite, "Malformed input: Jones vector contains NaN or infinite values")

    def test_interpret_rejects_zero_intensity_vector(self):
        """Zero-field Jones vectors should be reported as unphysical/degenerate."""
        result = jones.interpret(np.array([0.0 + 0.0j, 0.0 + 0.0j]))
        self.assertEqual(result, "Unphysical Jones vector: zero intensity (polarization state is undefined)")

    def test_interpret_linear_branch(self):
        """Linear states should take the early linear-return path."""
        result = jones.interpret(np.array([1.0, 1.0]))
        self.assertIn("Linear polarization at 45.0 degrees CCW from x-axis", result)

    def test_interpret_equal_magnitudes_right_circular_branch(self):
        """Equal magnitudes with +pi/2 phase difference should report right circular."""
        result = jones.interpret(np.array([1.0 + 0.0j, -1.0j]))
        self.assertIn("Right circular polarization", result)
        self.assertNotIn("Left circular polarization", result)

    def test_interpret_equal_magnitudes_left_circular_branch(self):
        """Equal magnitudes with -pi/2 phase difference should report left circular."""
        result = jones.interpret(np.array([1.0 + 0.0j, 1.0j]))
        self.assertIn("Left circular polarization", result)
        self.assertNotIn("Right circular polarization", result)

    def test_interpret_equal_magnitudes_right_elliptical_branch(self):
        """Equal magnitudes with p1>p2 (not circular) should report right elliptical."""
        result = jones.interpret(np.array([np.exp(0.4j), 1.0 + 0.0j]))
        self.assertIn("Right elliptical polarization", result)
        self.assertIn("azimuth =", result)
        self.assertIn("ellipticity angle =", result)
        self.assertIn("ellipticity (b/a) =", result)

    def test_interpret_equal_magnitudes_left_elliptical_branch(self):
        """Equal magnitudes with p1<p2 (not circular) should report left elliptical."""
        result = jones.interpret(np.array([1.0 + 0.0j, np.exp(0.4j)]))
        self.assertIn("Left elliptical polarization", result)
        self.assertIn("azimuth =", result)
        self.assertIn("ellipticity angle =", result)
        self.assertIn("ellipticity (b/a) =", result)

    def test_interpret_unequal_magnitudes_right_axis_aligned(self):
        """An ellipse with its major axis along x reports azimuth 0 (it used to say only "non-rotated")."""
        result = jones.interpret(np.array([2.0 + 0.0j, -1.0j]))
        self.assertIn("Right elliptical polarization", result)
        self.assertIn("azimuth = 0.0° CCW from x-axis", result)
        self.assertIn("ellipticity angle =", result)
        self.assertIn("ellipticity (b/a) =", result)

    def test_interpret_unequal_magnitudes_right_elliptical_branch(self):
        """Unequal magnitudes with p1>p2 (not non-rotated) should report right elliptical."""
        result = jones.interpret(np.array([2.0 * np.exp(0.3j), 1.0 + 0.0j]))
        self.assertIn("Right elliptical polarization", result)
        self.assertIn("azimuth =", result)

    def test_interpret_unequal_magnitudes_left_axis_aligned(self):
        """An ellipse with its major axis along y reports azimuth 90, not the same text as one along x."""
        result = jones.interpret(np.array([1.0 + 0.0j, 2.0j]))
        self.assertIn("Left elliptical polarization", result)
        self.assertIn("azimuth = 90.0° CCW from x-axis", result)
        self.assertIn("ellipticity angle =", result)
        self.assertIn("ellipticity (b/a) =", result)

    def test_interpret_unequal_magnitudes_left_elliptical_branch(self):
        """Unequal magnitudes with p1<p2 (not non-rotated) should report left elliptical."""
        result = jones.interpret(np.array([1.0 + 0.0j, 2.0 * np.exp(0.3j)]))
        self.assertIn("Left elliptical polarization", result)
        self.assertIn("azimuth =", result)

    def test_interpret_has_no_stdout_side_effects(self):
        """Interpret should return text without printing it."""
        buf = io.StringIO()
        with redirect_stdout(buf):
            _ = jones.interpret(np.array([1.0, 1.0]))
        self.assertEqual(buf.getvalue(), "")

    def test_interpret_matches_named_circular_helpers_in_both_conventions(self):
        """Right/left helper constructors should be interpreted consistently."""
        for state in (False, True):
            jones.use_alternate_convention(state)
            self.assertIn("Right circular polarization", jones.interpret(jones.field_right_circular()))
            self.assertIn("Left circular polarization", jones.interpret(jones.field_left_circular()))

    def test_interpret_matches_elliptical_helpers_in_both_conventions(self):
        """Elliptical helper outputs should be interpreted consistently in both conventions."""
        azimuth = np.radians(20)
        ellipticity_angle = np.radians(10)

        for state in (False, True):
            jones.use_alternate_convention(state)
            right = jones.interpret(jones.field_elliptical(azimuth, ellipticity_angle))
            left = jones.interpret(jones.field_elliptical(azimuth, -ellipticity_angle))

            self.assertIn("Right elliptical polarization", right)
            self.assertIn("ellipticity angle =", right)
            self.assertIn("ellipticity (b/a) =", right)

            self.assertIn("Left elliptical polarization", left)
            self.assertIn("ellipticity angle =", left)
            self.assertIn("ellipticity (b/a) =", left)

    def test_interpret_phase_wrapping_and_global_phase_invariance(self):
        """Phase-equivalent circular states should classify identically."""
        jones.use_alternate_convention(True)
        base = jones.interpret(np.array([1.0 + 0.0j, 1.0j]))
        plus_2pi = jones.interpret(np.array([1.0 + 0.0j, np.exp(1j * (np.pi / 2 + 2 * np.pi))]))
        branch_cut = jones.interpret(np.array([-1.0 + 0.0j, -1.0j]))

        self.assertIn("Left circular polarization", base)
        self.assertIn("Left circular polarization", plus_2pi)
        self.assertIn("Left circular polarization", branch_cut)

    def test_interpret_elliptical_invariant_under_global_amplitude_scaling(self):
        """Elliptical classification/metrics should not change under global scaling."""
        jones.use_alternate_convention(True)
        J = np.array([1.0 + 0.0j, np.exp(0.3j)])
        base = jones.interpret(J)

        label = None
        for candidate in ("Right elliptical polarization", "Left elliptical polarization"):
            if candidate in base:
                label = candidate
                break
        self.assertIsNotNone(label)

        base_ellipticity = [line for line in base.splitlines() if "ellipticity (b/a) =" in line][0]
        base_ellipticity_angle = [line for line in base.splitlines() if "ellipticity angle =" in line][0]

        for scale in (0.2, 2.0, 10.0, 2.0 * np.exp(1j * 0.7)):
            summary = jones.interpret(scale * J)
            self.assertIn(label, summary)
            self.assertIn(base_ellipticity, summary)
            self.assertIn(base_ellipticity_angle, summary)


class TestInterpretNumbers(unittest.TestCase):
    """Numbers printed by interpret() agree with the functions that compute them."""

    def tearDown(self):
        """Restore the default convention."""
        jones.use_alternate_convention(False)

    def test_printed_values_match_helpers(self):
        """Phase, ellipticity angle and b/a carry the same sign as phase() and ellipticity_angle()."""
        for alt in (False, True):
            jones.use_alternate_convention(alt)
            for az, chi in ((0.0, 0.3), (0.5, -0.3), (1.0, 0.2)):
                J = jones.field_elliptical(az, chi)
                text = jones.interpret(J)
                self.assertIn("Right" if chi > 0 else "Left", text)
                self.assertIn(f"ellipticity angle = {np.degrees(chi):.1f}°", text)
                self.assertIn(f"ellipticity (b/a) = {np.tan(chi):.3f}", text)
                self.assertAlmostEqual(jones.ellipticity_angle(J), chi)  # handedness is physical
                phase = np.degrees(jones.phase(J))  # the phase is in the user's convention
                self.assertIn(f"Phase difference phi_y - phi_x is {phase:.1f}°", text)

    def test_linear_angles_keep_their_sign(self):
        """Linear light at -45 degrees is not reported as +45, and 120 degrees is linear (at -60)."""
        for deg, want in ((45, 45), (-45, -45), (-30, -30), (120, -60), (90, 90)):
            text = jones.interpret(jones.field_linear(np.radians(deg)))
            self.assertIn(f"Linear polarization at {want:.1f} degrees", text)


class TestDocstringExamples(unittest.TestCase):
    """The examples in the jones docstrings are what the functions print."""

    def test_doctests(self):
        """Run the doctests in pypolar.jones."""
        result = doctest.testmod(jones)
        self.assertGreater(result.attempted, 0)
        self.assertEqual(result.failed, 0)


class TestInterpretReviewFixes(unittest.TestCase):
    """Regressions for the December 2026 review of jones.interpret()."""

    def test_weak_fields(self):
        """Weak fields have a polarization state and their intensity is printed, not 0.000."""
        text = jones.interpret([1e-7, 0])
        self.assertIn("Intensity is 1e-14", text)
        self.assertIn("Linear polarization at 0.0 degrees", text)
        self.assertIn("Intensity is 2e-10", jones.interpret([1e-5, 1e-5j]))
        self.assertIn("zero intensity", jones.interpret([0, 0]))

    def test_no_negative_zero(self):
        """Azimuths that round to zero print as 0.0, not -0.0."""
        for J in ([1, -1e-17], [1, 1e-17], [1, -1e-9]):
            with self.subTest(J=J):
                self.assertIn("at 0.0 degrees", jones.interpret(J))

    def test_azimuth_range(self):
        """Azimuths are reported in (-90, 90] after rounding."""
        for deg, want in ((90, "90.0"), (-89.99, "90.0"), (-89.96, "90.0"), (-89.9, "-89.9"), (-45, "-45.0")):
            with self.subTest(deg=deg):
                J = jones.field_linear(np.radians(deg))
                self.assertIn(f"Linear polarization at {want} degrees", jones.interpret(J))

    def test_nearly_circular_is_circular(self):
        """Light within 1e-4 of circular, like the Fresnel rhomb output in notebook 08, is called circular."""
        m = 1 / 1.5151
        R = jones.op_fresnel_reflection(m, np.radians(48.0440))
        out = R @ R @ jones.field_linear(np.pi / 4)
        self.assertIn("Left circular polarization", jones.interpret(out))
        self.assertIn("Right circular polarization", jones.interpret(jones.field_elliptical(0.2, np.pi / 4 - 1e-6)))
        text = jones.interpret(jones.field_elliptical(0.2, np.pi / 4 - 0.01))
        self.assertIn("Right elliptical polarization", text)

    def test_nearly_linear_is_linear(self):
        """Light within 1e-4 of linear is called linear; further away it is elliptical."""
        nearly_linear = jones.field_elliptical(np.radians(30), 1e-6)
        self.assertIn("Linear polarization at 30.0 degrees", jones.interpret(nearly_linear))
        text = jones.interpret(jones.field_elliptical(np.radians(30), 1e-3))
        self.assertIn("Right elliptical polarization", text)
        self.assertIn("azimuth = 30.0° CCW from x-axis", text)
        self.assertIn("ellipticity angle = 0.1°", text)

    def test_elliptical_values_match_helpers(self):
        """Azimuth, ellipticity angle and b/a agree with the jones helper functions."""
        rng = np.random.default_rng(7)
        for _ in range(20):
            J = rng.normal(size=2) + 1j * rng.normal(size=2)
            text = jones.interpret(J)
            if "elliptical" not in text:
                continue
            with self.subTest(J=J):
                chi = jones.ellipticity_angle(J)
                self.assertIn(f"ellipticity angle = {np.degrees(chi):.1f}°", text)
                self.assertIn(f"ellipticity (b/a) = {jones.ellipticity(J):.3f}", text)
                azimuth = round(float(np.degrees(jones.ellipse_azimuth(J))), 1) + 0.0
                self.assertIn(f"azimuth = {azimuth:.1f}°", text)


if __name__ == "__main__":
    unittest.main()
