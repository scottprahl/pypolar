"""
Simple interface to a Gaertner L116A ellipsometer.

This module is intended for use with a computer connected to an Arduino
that reads the ellipsometer and runs version 5 or later of the sketch
``firmware/gaertner-controller/gaertner-controller.ino`` from the pypolar
repository.  It needs ``pyserial`` and is therefore not imported by
``pypolar`` itself.

Functions for device discovery and connection::

    * list_serial_ports()
    * current_serial_ports()
    * connect_to_ellipsometer(usb_serial_port_id)

Functions for data acquisition::

    * get_reflectance(connection)
    * avg_reflectance(connection, num_samples=10)

Functions for data persistence::

    * save_data_with_time_stamp(signal, prefix="lab3", directory=".")
    * save_data_with_name(signal, basename, theta_i, P, QWP=False, directory=".")
    * read_data_with_name(filename)

The connection returned by ``connect_to_ellipsometer()`` is a ``serial.Serial``
object and should be closed when done, most simply with a ``with`` block::

    with gaertner.connect_to_ellipsometer("/dev/cu.usbmodem1411") as conn:
        signal = gaertner.avg_reflectance(conn)

Errors from the instrument raise ``EllipsometerError``.
"""

import itertools
import os
import time
import warnings

import numpy as np
import serial
import serial.tools.list_ports

__all__ = (
    "EllipsometerError",
    "get_reflectance",
    "avg_reflectance",
    "list_serial_ports",
    "current_serial_ports",
    "connect_to_ellipsometer",
    "save_data_with_time_stamp",
    "save_data_with_name",
    "read_data_with_name",
)

N_POSITIONS = 72  # analyzer readings per revolution (every 5°)
BAUD_RATE = 38400  # must match Serial.begin() in the Arduino sketch
TIMEOUT = 5  # seconds allowed for a reply (the sketch replies within about two revolutions)
RESET_DELAY = 2  # seconds for the Arduino to reboot after the port opens

# reply frame sent by the sketch: start byte, sequence, status, 72 readings, checksum
FRAME_START = 0xA5
FRAME_LENGTH = 3 + 2 * N_POSITIONS + 1
STATUS_MESSAGES = {
    1: "the analyzer never reached 0°; make sure it is rotating",
    2: "A/D conversions stopped during the revolution",
    3: "fewer than 72 readings arrived in one revolution",
    4: "more than 72 readings arrived in one revolution",
}
_sequence = itertools.count(1)


class EllipsometerError(RuntimeError):
    """The ellipsometer did not return a complete revolution."""


def list_serial_ports():
    """
    List the serial ports on this computer.

    Returns:
        list of (device name, description) tuples
    """
    return [(p.device, p.description) for p in serial.tools.list_ports.comports()]


def current_serial_ports():
    """
    Describe the serial ports on this computer.

    Returns:
        string with one line per port, suitable for printing
    """
    s = f"{'portname':>35}  info\n"
    for device, description in list_serial_ports():
        s += f"{device:>35}  {description}\n"
    return s


def connect_to_ellipsometer(usb_serial_port_id):
    """
    Establish a serial connection with the ellipsometer.

    Opening the port resets the Arduino, so this waits for it to reboot and
    then discards anything already in the input buffer.

    Args:
        usb_serial_port_id: name of serial port, e.g. "/dev/cu.usbmodem1411" or "COM3"

    Returns:
        serial.Serial connection, which should be closed when done

    Raises:
        ConnectionError: if the port cannot be opened
    """
    # no os.path.exists() check: Windows ports such as "COM3" are not paths
    try:
        conn = serial.Serial(usb_serial_port_id, BAUD_RATE, timeout=TIMEOUT)
    except serial.SerialException as err:
        msg = f"cannot open serial port '{usb_serial_port_id}'; use current_serial_ports() to list possible names"
        raise ConnectionError(msg) from err

    time.sleep(RESET_DELAY)
    conn.reset_input_buffer()
    return conn


def _read_revolution(conn):
    """Request one revolution and return its readings, or raise EllipsometerError."""
    sequence = next(_sequence) % 256
    conn.reset_input_buffer()  # discard stale bytes left by an earlier failed read
    conn.write(bytes([sequence]))
    a = conn.read(FRAME_LENGTH)

    if len(a) != FRAME_LENGTH:
        msg = (
            f"read {len(a)} of {FRAME_LENGTH} bytes; make sure the analyzer is rotating "
            "and the Arduino runs version 5 or later of gaertner-controller.ino"
        )
        raise EllipsometerError(msg)
    if a[0] != FRAME_START:
        raise EllipsometerError(f"reply starts with 0x{a[0]:02X} instead of 0x{FRAME_START:02X}")
    if sum(a[1:-1]) % 256 != a[-1]:
        raise EllipsometerError("reply checksum does not match; the data were corrupted")
    if a[1] != sequence:
        raise EllipsometerError(f"reply is for request {a[1]}, not {sequence}")
    if a[2] != 0:
        raise EllipsometerError(STATUS_MESSAGES.get(a[2], f"unknown status {a[2]} from the Arduino"))

    # the Arduino sends each 16-bit reading high byte first
    return np.frombuffer(a[3:-1], dtype=">u2").astype(np.int64)


def get_reflectance(conn):
    """
    Obtain one analyzer revolution worth of reflectance values.

    Send a request to the Arduino, which waits for the analyzer to pass 0°,
    records the next revolution and replies with a 16-bit reading for each of
    the 72 analyzer orientations 0°, 5°, ..., 355°.  The reply is checked for
    its start byte, sequence number, status and checksum.

    Args:
        conn: connection from connect_to_ellipsometer()

    Returns:
        array of 72 integer readings

    Raises:
        EllipsometerError: if a complete, valid revolution is not received
    """
    return _read_revolution(conn)


def avg_reflectance(conn, num_samples=10):
    """
    Collect several revolutions and return their average.

    Failed reads are retried (up to ``2 * num_samples`` attempts in all)
    rather than averaged in as zeros.  A warning is issued if fewer than
    ``num_samples`` revolutions could be read.

    Args:
        conn: connection from connect_to_ellipsometer()
        num_samples: number of revolutions to average

    Returns:
        array of 72 floats

    Raises:
        EllipsometerError: if no complete revolution can be read
    """
    total = np.zeros(N_POSITIONS, dtype=np.int64)
    good = 0
    last_error = None
    for _attempt in range(2 * num_samples):
        try:
            total += _read_revolution(conn)
        except EllipsometerError as err:
            last_error = err
            continue
        good += 1
        if good == num_samples:
            break

    if good == 0:
        raise EllipsometerError("no complete revolution could be read from the ellipsometer") from last_error
    if good < num_samples:
        warnings.warn(f"averaged only {good} of {num_samples} revolutions", stacklevel=2)
    return total / good


def _unique_path(directory, name):
    """Return a path in directory for name that does not exist yet."""
    root, ext = os.path.splitext(name)
    path = os.path.join(directory, name)
    n = 1
    while os.path.exists(path):
        path = os.path.join(directory, f"{root}-{n}{ext}")
        n += 1
    return path


def _save(path, signal, header):
    """Write one value per line after a commented header."""
    np.savetxt(path, np.asarray(signal), fmt="%.10g", header=header)
    return path


def save_data_with_time_stamp(signal, prefix="lab3", directory="."):
    """
    Save signal in a time-stamped file.

    Args:
        signal: array of ellipsometer readings
        prefix: start of the filename
        directory: directory for the file

    Returns:
        path of the file created (an existing file is never overwritten)
    """
    stamp = time.strftime("%Y-%m-%d-%H-%M-%S")
    path = _unique_path(directory, f"{prefix}-{stamp}.txt")
    return _save(path, signal, f"Gaertner L116A readings at analyzer angles 0-355 deg\ntime={stamp}")


def save_data_with_name(signal, basename, theta_i, P, QWP=False, directory="."):
    """
    Save signal to a file with the ellipsometer settings in its name and header.

    Args:
        signal:    array of ellipsometer readings
        basename:  start of the filename
        theta_i:   angle of incidence               [radians]
        P:         polarizer angle                  [radians]
        QWP:       True if QWP is present
        directory: directory for the file

    Returns:
        path of the file created (an existing file is never overwritten)
    """
    inc = float(np.degrees(theta_i))
    pol = float(np.degrees(P))
    qwp = "on" if QWP else "off"
    stamp = time.strftime("%Y-%m-%d-%H-%M-%S")

    path = _unique_path(directory, f"{basename}_I{inc:.1f}_P{pol:.1f}_QWP-{qwp}_{stamp}.txt")
    header = (
        "Gaertner L116A readings at analyzer angles 0-355 deg\n"
        f"sample={basename}\ntheta_i_deg={inc:.3f}\nP_deg={pol:.3f}\nQWP={bool(QWP)}\ntime={stamp}"
    )
    return _save(path, signal, header)


def read_data_with_name(filename):
    """
    Read a file of ellipsometer readings into an array.

    This does the opposite of `save_data_with_time_stamp()` or `save_data_with_name()`.
    Lines starting with ``#`` are skipped and values may be separated by commas
    or whitespace, so files written by earlier versions (all 72 values on one
    line, each followed by a comma) can be read too.  A warning is issued if the file does not hold 72 values.

    Args:
        filename: path of the file

    Returns:
        array of floats

    Raises:
        FileNotFoundError: if the file does not exist
    """
    with open(filename, encoding="utf-8") as f:
        text = " ".join(line for line in f if not line.lstrip().startswith("#"))
    values = np.array([float(x) for x in text.replace(",", " ").split()])
    if len(values) != N_POSITIONS:
        warnings.warn(f"'{filename}' holds {len(values)} values, not {N_POSITIONS}", stacklevel=2)
    return values
