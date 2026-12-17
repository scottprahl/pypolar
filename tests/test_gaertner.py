"""Tests for the Gaertner ellipsometer helpers, using a fake serial connection."""

import importlib
import importlib.util
import os
import tempfile
import unittest
import warnings
from types import SimpleNamespace
from unittest import mock

import numpy as np

HAVE_SERIAL = importlib.util.find_spec("serial") is not None
gaertner = importlib.import_module("pypolar.gaertner") if HAVE_SERIAL else None
serial = importlib.import_module("serial") if HAVE_SERIAL else None


class FakeConnection:
    """Stand-in for serial.Serial that answers each request like the Arduino sketch.

    Each queued reply is either raw bytes or a function of the request's sequence byte.
    """

    def __init__(self, replies):
        """Queue the replies to successive requests."""
        self.replies = list(replies)
        self.resets = 0
        self.writes = []

    def reset_input_buffer(self):
        """Count buffer resets."""
        self.resets += 1

    def write(self, data):
        """Record the request byte."""
        self.writes.append(data)

    def read(self, _n):
        """Return the reply to the latest request."""
        reply = self.replies.pop(0)
        return reply(self.writes[-1][0]) if callable(reply) else reply


def _frame(values, status=0, start=0xA5, seq_offset=0, bad_checksum=False):
    """Return a function building the sketch's 148-byte reply to a sequence byte."""

    def build(seq):
        data = bytes(b for v in values for b in (v >> 8, v & 0xFF))
        body = bytes([(seq + seq_offset) % 256, status]) + data
        checksum = (sum(body) + bad_checksum) % 256
        return bytes([start]) + body + bytes([checksum])

    return build


@unittest.skipUnless(HAVE_SERIAL, "pyserial is not installed")
class TestAcquisition(unittest.TestCase):
    """Reading and averaging revolutions."""

    def test_get_reflectance_decodes_frame(self):
        """A 148-byte frame becomes 72 integer readings after one buffer reset and one request."""
        values = list(range(4000, 4072))
        conn = FakeConnection([_frame(values)])
        y = gaertner.get_reflectance(conn)
        np.testing.assert_array_equal(y, values)
        self.assertEqual(y.dtype, np.int64)
        self.assertEqual(conn.resets, 1)
        self.assertEqual(len(conn.writes), 1)
        self.assertEqual(len(conn.writes[0]), 1)

    def test_sequence_changes(self):
        """Successive requests carry different sequence bytes."""
        conn = FakeConnection([_frame([1] * 72), _frame([2] * 72)])
        gaertner.get_reflectance(conn)
        gaertner.get_reflectance(conn)
        self.assertNotEqual(conn.writes[0], conn.writes[1])

    def test_bad_replies_raise(self):
        """Short, misframed, corrupted, stale and error replies all raise EllipsometerError."""
        cases = {
            "read 10 of 148 bytes": b"\x00" * 10,
            "starts with 0x00": _frame([1] * 72, start=0x00),
            "checksum": _frame([1] * 72, bad_checksum=True),
            "is for request": _frame([1] * 72, seq_offset=1),
            "never reached 0": _frame([0] * 72, status=1),
            "A/D conversions stopped": _frame([0] * 72, status=2),
            "fewer than 72": _frame([0] * 72, status=3),
            "more than 72": _frame([0] * 72, status=4),
            "unknown status 9": _frame([0] * 72, status=9),
        }
        for message, reply in cases.items():
            with self.subTest(message), self.assertRaisesRegex(gaertner.EllipsometerError, message):
                gaertner.get_reflectance(FakeConnection([reply]))

    def test_avg_reflectance_is_float_mean(self):
        """The average keeps its fractional part."""
        conn = FakeConnection([_frame([100] * 72), _frame([101] * 72)])
        y = gaertner.avg_reflectance(conn, num_samples=2)
        np.testing.assert_allclose(y, 100.5)

    def test_avg_reflectance_skips_bad_reads(self):
        """A failed read is retried, not averaged in as zeros."""
        good = _frame([100] * 72)
        conn = FakeConnection([good, _frame([0] * 72, status=3), good, good])
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            np.testing.assert_array_equal(gaertner.avg_reflectance(conn, num_samples=3), [100] * 72)

    def test_avg_reflectance_warns_when_short(self):
        """Fewer good revolutions than requested gives a warning."""
        conn = FakeConnection([_frame([7] * 72), b"", b"", b""])
        with self.assertWarnsRegex(UserWarning, "only 1 of 2"):
            np.testing.assert_array_equal(gaertner.avg_reflectance(conn, num_samples=2), [7] * 72)

    def test_avg_reflectance_all_bad(self):
        """No complete revolution raises."""
        conn = FakeConnection([b""] * 4)
        with self.assertRaises(gaertner.EllipsometerError):
            gaertner.avg_reflectance(conn, num_samples=2)


@unittest.skipUnless(HAVE_SERIAL, "pyserial is not installed")
class TestConnection(unittest.TestCase):
    """Port discovery and opening, with pyserial mocked out."""

    def test_list_and_describe_ports(self):
        """Ports are listed by device name and description."""
        ports = [SimpleNamespace(device="/dev/ttyACM0", description="Arduino Uno")]
        with mock.patch("serial.tools.list_ports.comports", return_value=ports):
            self.assertEqual(gaertner.list_serial_ports(), [("/dev/ttyACM0", "Arduino Uno")])
            s = gaertner.current_serial_ports()
        self.assertIn("/dev/ttyACM0  Arduino Uno", s)
        self.assertTrue(s.lstrip().startswith("portname"))

    def test_connect(self):
        """The port is opened at the sketch's baud rate and flushed after the reset delay."""
        fake = mock.MagicMock()
        with mock.patch("serial.Serial", return_value=fake) as opener, mock.patch("time.sleep") as sleep:
            conn = gaertner.connect_to_ellipsometer("COM3")
        self.assertIs(conn, fake)
        opener.assert_called_once_with("COM3", gaertner.BAUD_RATE, timeout=gaertner.TIMEOUT)
        sleep.assert_called_once_with(gaertner.RESET_DELAY)
        fake.reset_input_buffer.assert_called_once()

    def test_connect_failure(self):
        """A port that cannot be opened raises ConnectionError."""
        with mock.patch("serial.Serial", side_effect=serial.SerialException("no such port")):
            with self.assertRaisesRegex(ConnectionError, "current_serial_ports"):
                gaertner.connect_to_ellipsometer("/dev/nonexistent")


@unittest.skipUnless(HAVE_SERIAL, "pyserial is not installed")
class TestFiles(unittest.TestCase):
    """Saving and reading data files."""

    def setUp(self):
        """Work in a temporary directory."""
        self.tmp = tempfile.TemporaryDirectory()  # pylint: disable=consider-using-with
        self.dir = self.tmp.name

    def tearDown(self):
        """Remove the temporary directory."""
        self.tmp.cleanup()

    def test_round_trip_integers_and_floats(self):
        """Integer and averaged (float) signals survive saving and reading back."""
        for signal in (np.arange(4000, 4072), np.linspace(0, 4095, 72) + 0.25):
            a = gaertner.save_data_with_time_stamp(signal, directory=self.dir)
            b = gaertner.save_data_with_name(signal, "glass", np.radians(70), np.radians(45), True, directory=self.dir)
            for path in (a, b):
                np.testing.assert_allclose(gaertner.read_data_with_name(path), signal)

    def test_names_and_header(self):
        """Filenames are plain ASCII and the settings are also in the header."""
        path = gaertner.save_data_with_name(np.zeros(72), "si", np.radians(70), np.radians(45), directory=self.dir)
        name = os.path.basename(path)
        self.assertTrue(name.startswith("si_I70.0_P45.0_QWP-off_"))
        self.assertTrue(name.isascii())
        self.assertNotIn(" ", name)
        with open(path, encoding="utf-8") as f:
            text = f.read()
        for item in ("sample=si", "theta_i_deg=70.000", "P_deg=45.000", "QWP=False"):
            self.assertIn(item, text)
        stamp = gaertner.save_data_with_time_stamp(np.zeros(72), prefix="run", directory=self.dir)
        self.assertTrue(os.path.basename(stamp).startswith("run-"))

    def test_never_overwrites(self):
        """Two saves in the same second go to different files."""
        with mock.patch("time.strftime", return_value="2026-01-01-00-00-00"):
            paths = [gaertner.save_data_with_time_stamp(np.full(72, k), directory=self.dir) for k in range(3)]
        self.assertEqual(len(set(paths)), 3)
        for k, path in enumerate(paths):
            np.testing.assert_array_equal(gaertner.read_data_with_name(path), np.full(72, k))

    def test_reads_old_format(self):
        """Files from earlier versions ('v1, v2, ..., v72, ') still read."""
        path = os.path.join(self.dir, "old.txt")
        with open(path, "w", encoding="utf-8") as f:
            f.write(", ".join(str(v) for v in range(72)) + ", ")
        np.testing.assert_array_equal(gaertner.read_data_with_name(path), np.arange(72))

    def test_wrong_length_warns(self):
        """A file without 72 values gives a warning."""
        path = os.path.join(self.dir, "short.txt")
        with open(path, "w", encoding="utf-8") as f:
            f.write("1\n2\n3\n")
        with self.assertWarnsRegex(UserWarning, "3 values"):
            np.testing.assert_array_equal(gaertner.read_data_with_name(path), [1, 2, 3])

    def test_read_missing_file(self):
        """A missing file raises FileNotFoundError."""
        with self.assertRaises(FileNotFoundError):
            gaertner.read_data_with_name(os.path.join(self.dir, "nonexistent.txt"))


if __name__ == "__main__":
    unittest.main()
