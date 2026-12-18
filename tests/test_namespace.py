"""Tests for the top-level pypolar namespace and its deprecated names."""

import unittest
import warnings

import pypolar
from pypolar import fresnel
from pypolar import jones
from pypolar import mueller
from pypolar import ellipsometry
from pypolar import sym_fresnel
from pypolar import sym_jones
from pypolar import sym_mueller
from pypolar import visualization


class TestNamespace(unittest.TestCase):
    """The submodules are the public interface; old top-level names warn."""

    def test_submodules(self):
        """Every submodule is an attribute and in __all__."""
        for name in pypolar.__all__:
            with self.subTest(name=name):
                self.assertTrue(hasattr(pypolar, name))
        self.assertIs(pypolar.jones, jones)
        self.assertIn("jones", dir(pypolar))
        self.assertNotIn("intensity", dir(pypolar))

    def test_deprecated_names_warn_and_keep_old_meaning(self):
        """Old names still return the function they used to (the last star import won)."""
        cases = {
            "intensity": sym_mueller.intensity,
            "op_linear_polarizer": sym_mueller.op_linear_polarizer,
            "field_linear": sym_jones.field_linear,
            "R_par": sym_fresnel.R_par,
            "find_fourier": ellipsometry.find_fourier,
            "draw_jones_ellipse": visualization.draw_jones_ellipse,
        }
        for name, expected in cases.items():
            with self.subTest(name=name), self.assertWarns(FutureWarning) as cm:
                self.assertIs(getattr(pypolar, name), expected)
            self.assertIn(f"pypolar.{name} is deprecated", str(cm.warning))
            self.assertIn(expected.__module__, str(cm.warning))

    def test_warning_lists_every_module(self):
        """The warning names each submodule that defines the name, and points at the caller."""
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            _ = pypolar.intensity
        self.assertEqual(len(caught), 1)
        message = str(caught[0].message)
        for module in (jones, mueller, sym_jones, sym_mueller):
            self.assertIn(f"{module.__name__}.intensity", message)
        self.assertEqual(caught[0].filename, __file__)
        with self.assertWarns(FutureWarning) as cm:
            _ = pypolar.brewster
        self.assertIn(f"{fresnel.__name__}.brewster or", str(cm.warning))

    def test_unknown_name(self):
        """Names that never existed raise AttributeError."""
        with self.assertRaises(AttributeError):
            _ = pypolar.no_such_function


if __name__ == "__main__":
    unittest.main()
