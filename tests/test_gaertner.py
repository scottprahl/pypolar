"""Tests for the Gaertner ellipsometer helpers, using a fake serial connection."""

import importlib
import importlib.util
import io
import os
import tempfile
import unittest
from contextlib import redirect_stdout

import numpy as np

HAVE_SERIAL = importlib.util.find_spec("serial") is not None
gaertner = importlib.import_module("pypolar.gaertner") if HAVE_SERIAL else None


class FakeConnection:
    """Stand-in for serial.Serial that replays queued replies."""

    def __init__(self, replies):
        """Queue the byte strings returned by successive reads."""
        self.replies = list(replies)
        self.resets = 0

    def reset_input_buffer(self):
        """Count buffer resets."""
        self.resets += 1

    def write(self, _data):
        """Accept the trigger byte."""

    def read(self, _n):
        """Return the next queued reply."""
        return self.replies.pop(0)


def _frame(values):
    """Encode readings high byte first, as the Arduino sends them."""
    return bytes(b for v in values for b in (v >> 8, v & 0xFF))


@unittest.skipUnless(HAVE_SERIAL, "pyserial is not installed")
class TestGaertner(unittest.TestCase):
    """Reading, averaging and saving ellipsometer data."""

    def test_get_reflectance_decodes_big_endian(self):
        """144 bytes become 72 readings."""
        values = list(range(1000, 1072))
        conn = FakeConnection([_frame(values)])
        np.testing.assert_array_equal(gaertner.get_reflectance(conn), values)
        self.assertEqual(conn.resets, 1)

    def test_get_reflectance_short_read(self):
        """A short read prints a warning and returns zeros."""
        with redirect_stdout(io.StringIO()):
            np.testing.assert_array_equal(gaertner.get_reflectance(FakeConnection([b"\x00" * 10])), np.zeros(72))

    def test_avg_reflectance_skips_bad_reads(self):
        """A short read is retried, not averaged in as zeros."""
        good = _frame([100] * 72)
        conn = FakeConnection([good, b"\x00", good, good])
        with redirect_stdout(io.StringIO()):
            np.testing.assert_array_equal(gaertner.avg_reflectance(conn, num_samples=3), [100] * 72)

    def test_avg_reflectance_all_bad(self):
        """No complete revolution raises instead of returning zeros."""
        conn = FakeConnection([b""] * 4)
        with redirect_stdout(io.StringIO()), self.assertRaises(RuntimeError):
            gaertner.avg_reflectance(conn, num_samples=2)

    def test_save_and_read_round_trip(self):
        """Every one of the 72 values survives saving and reading back."""
        signal = np.arange(7000, 7072)
        cwd = os.getcwd()
        with tempfile.TemporaryDirectory() as tmp:
            os.chdir(tmp)
            try:
                with redirect_stdout(io.StringIO()):
                    names = [
                        gaertner.save_data_with_time_stamp(signal),
                        gaertner.save_data_with_name(signal, "sample", np.radians(70), np.radians(45), QWP=True),
                    ]
                for name in names:
                    np.testing.assert_array_equal(gaertner.read_data_with_name(name), signal)
            finally:
                os.chdir(cwd)

    def test_read_missing_file(self):
        """A missing file prints an error and returns None."""
        with redirect_stdout(io.StringIO()):
            self.assertIsNone(gaertner.read_data_with_name("/nonexistent/file.txt"))


if __name__ == "__main__":
    unittest.main()
