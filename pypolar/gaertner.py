"""
Simple interface to a Gaertner 116A ellipsometer.

This module is intended for use with a computer connected to an Arduino
controller that interfaces with the ellipsometer hardware.

Functions for device discovery and connection::

    * current_serial_ports()
    * connect_to_ellipsometer(usb_serial_port_id)

Functions for data acquisition::

    * get_reflectance(connection)
    * avg_reflectance(connection, num_samples=10)

Functions for data persistence::

    * save_data_with_time_stamp(signal)
    * save_data_with_name(signal, basename, theta_i, P, QWP=False)
    * read_data_with_name(filename)
"""

import os.path
import time
import serial
import serial.tools.list_ports
import numpy as np

__all__ = (
    "get_reflectance",
    "avg_reflectance",
    "current_serial_ports",
    "connect_to_ellipsometer",
    "save_data_with_time_stamp",
    "save_data_with_name",
    "read_data_with_name",
)


def current_serial_ports():
    """Return a string listing all current serial port names."""
    ports = list(serial.tools.list_ports.comports())
    s = f"{'portname':>35}  info\n"
    for p in ports:
        s += f"{p[0]:>35}  {p[1]}\n"
    return s


def connect_to_ellipsometer(usb_serial_port_id):
    """
    Establish a serial connection with the ellipsometer.

    Args:
        usb_serial_port_id: name of serial port
    Returns
        Serial connection object
    """
    # 38400 is the fastest baud rate that works
    baud_rate = 38400

    # no os.path.exists() check: Windows ports such as "COM3" are not paths
    try:
        conn = serial.Serial(usb_serial_port_id, baud_rate, timeout=2)

    except serial.serialutil.SerialException:
        print(f"Error: No serial connection to Arduino established on '{usb_serial_port_id}'!")
        print("       Correct the serial port id above")
        print("       Use current_serial_ports() to find possible names")
        return None

    time.sleep(2)  # wait for connection to stablize
    return conn


def get_reflectance(conn):
    """
    Obtain one analyzer revolution worth of reflectance values.

    Trigger the Arduino attached to the ellipsometer and obtain
    readings at each of 72 analyzer orientations.

    The idea is pretty simple. Just send a byte to the Arduino and
    it will send 144=72 * 2 bytes back.

    Returns:
        an array of 72 integers (all zero if the read failed)
    """
    y = _read_revolution(conn)
    if y is None:
        return np.zeros(72, dtype=np.int64)
    return y


def _read_revolution(conn, N=72):
    """Read one revolution of N readings, or return None after a short read."""
    conn.reset_input_buffer()  # discard stale bytes left by an earlier short read
    conn.write(b"1")  # trigger the Arduino
    a = bytearray(conn.read(2 * N))  # read 144 bytes

    if len(a) != 2 * N:
        print(f"Bad number of bytes read ({len(a)} != {2 * N})")
        print("Make sure ellipsometer is rotating!")
        return None

    # the Arduino sends each 16-bit reading high byte first
    return np.array([(a[2 * i] << 8) + a[2 * i + 1] for i in range(N)], dtype=np.int64)


def avg_reflectance(conn, num_samples=10):
    """
    Collect several revolutions and return their average.

    Failed reads are skipped (and retried) rather than averaged in as zeros.

    Returns:
        an array of 72 integers
    """
    total = np.zeros(72, dtype=np.int64)
    good = 0
    for _attempt in range(2 * num_samples):
        y = _read_revolution(conn)
        if y is not None:
            total += y
            good += 1
            if good == num_samples:
                break

    if good == 0:
        raise RuntimeError("no complete revolution could be read from the ellipsometer")
    return total // good


def save_data_with_time_stamp(signal):
    """
    Save signal in time-stamped file.

    Creates a filename using the current time.

    Args:
        signal: array of ellipsometer readings
    Returns:
        filename of the file created
    """
    t = time.localtime()
    time_stamp_name = time.strftime("lab3-%Y-%m-%d-%H-%M-%S.txt", t)
    np.savetxt(time_stamp_name, signal, fmt="%0.f", newline=", ")
    print(f"saved data to file named '{time_stamp_name}'")
    return time_stamp_name


def save_data_with_name(signal, basename, theta_i, P, QWP=False):
    """
    Save signal to file with ellipsometer setting in the filename.

    Creates a filename based on the settings and saves the array signal to it.

    Args:
        signal:   array of ellipsometer readings
        basename: string starting filename
        theta_i:  angle of incidence               [radians]
        P:        polarizer angle                  [radians]
        QWP:      True if QWP is present
    Returns:
        filename of the file created
    """
    II = float(np.degrees(theta_i))
    PP = float(np.degrees(P))

    t = time.localtime()
    time_stamp_name = time.strftime("%Y-%m-%d-%H-%M-%S.txt", t)

    filename = f"{basename}, I={II:.1f}°, P={PP:.1f}°, QWP={QWP!r}, "
    filename = filename + time_stamp_name
    np.savetxt(filename, signal, fmt="%0.f", newline=", ")

    print(f"saved data to file named '{filename}'")
    return filename


def read_data_with_name(filename):
    """
    Read a text file into an array.

    This does the opposite of `save_data_with_time_stamp()` or `save_data_with_name()`
    The data is read and returned in a 72 element array.
    """
    if not os.path.isfile(filename):
        print(f"ERROR: file '{filename}' does not exist")
        return None

    # files hold "v1, v2, ..., v72, " (savetxt with newline=", "); a trailing
    # separator and any newlines are tolerated
    with open(filename, encoding="utf-8") as f:
        fields = f.read().replace("\n", ",").split(",")
    return np.array([float(x) for x in fields if x.strip()])
