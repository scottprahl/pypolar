"""
Useful routines for managing polarization with the Jones calculus.

The routines are broken into four broad categories: creating Jones vectors,
creating Jones Matrices, interpreting Jones Vectors, and converting to the
Mueller / Stokes matrix calculus.

Creating Jones vectors for specific polarization states::

    * field_linear(angle)
    * field_left_circular()
    * field_right_circular()
    * field_horizontal()
    * field_vertical()
    * field_ellipsometry(tanpsi, Delta)
    * field_elliptical(azimuth, elliptic_angle)
    * field_components(Ex, Ey) [raw-component constructor]

Creating Jones Matrices for polarizing elements::

    * op_linear_polarizer(angle)
    * op_retarder(fast_axis_angle, retardance)
    * op_attenuator(transmittance)
    * op_mirror()
    * op_rotation(angle)
    * op_quarter_wave_plate(fast_axis_angle)
    * op_half_wave_plate(fast_axis_angle)
    * op_fresnel_reflection(index_of_refraction, angle, n_i=1)
    * op_fresnel_transmission(index_of_refraction, angle, n_i=1)

Interpreting the polarization state::

    * use_alternate_convention(boolean)
    * interpret(jones_vector)
    * intensity(jones_vector)
    * phase(jones_vector)
    * ellipse_orientation(jones_vector) [alias]
    * ellipse_azimuth(jones_vector)
    * ellipse_axes(jones_vector)
    * ellipticity(jones_vector)
    * ellipticity_angle(jones_vector)
    * amplitude_ratio(jones_vector)
    * amplitude_ratio_angle(jones_vector)
    * normalize(jones_vector, preserve_global_phase=True)
    * polarization_variable(jones_vector)

Converting to Mueller formalism::

    * jones_op_to_mueller_op(jones_matrix)
    * jones_to_stokes(jones_vector)
"""

import sys

import numpy as np
import pypolar.fresnel

__all__ = (
    "use_alternate_convention",
    "op_linear_polarizer",
    "op_retarder",
    "op_attenuator",
    "op_mirror",
    "op_rotation",
    "op_quarter_wave_plate",
    "op_half_wave_plate",
    "op_fresnel_reflection",
    "op_fresnel_transmission",
    "field_linear",
    "field_left_circular",
    "field_right_circular",
    "field_horizontal",
    "field_vertical",
    "field_ellipsometry",
    "field_elliptical",
    "field_components",
    "interpret",
    "intensity",
    "phase",
    "ellipse_orientation",
    "ellipse_azimuth",
    "ellipse_axes",
    "ellipticity",
    "ellipticity_angle",
    "amplitude_ratio",
    "amplitude_ratio_angle",
    "normalize",
    "polarization_variable",
    "jones_op_to_mueller_op",
    "jones_to_stokes",
)

alternate_sign_convention = False


def use_alternate_convention(state):
    """
    Change sign convention used for Jones calculus.

    Read the documentation about the different conventions possible.

    The default convention is to assume the wave function is
    represented by exp(j*(omega * t - k * z)) and that the perspective
    when viewing a sectional pattern is to look back along the
    optical axis towards the source.  This is the most commonly used
    convention, but there are notable exceptions (Wikipedia, Fowles, and
    Hecht (sometimes)).

    Call this function once at the beginning and everything should
    be just fine.  The setting is shared by the numeric (`jones`, `mueller`,
    `visualization`) and symbolic (`sym_jones`, `sym_mueller`) modules, so
    `pypolar.jones.use_alternate_convention()` and
    `pypolar.sym_jones.use_alternate_convention()` both change all of them.
    """
    global alternate_sign_convention
    alternate_sign_convention = bool(state)
    sym_jones = sys.modules.get("pypolar.sym_jones")  # imported only if in use (it needs sympy)
    if sym_jones is not None:  # pragma: no branch  (pypolar/__init__ always imports it)
        sym_jones.alternate_sign_convention = alternate_sign_convention


def op_linear_polarizer(theta):
    """
    Jones matrix operator for a rotated linear polarizer.

    The polarizer has been rotated around a normal to its surface.

    Args:
        theta: rotation angle measured from the horizontal plane [radians]
    """
    return np.array(
        [[np.cos(theta) ** 2, np.sin(theta) * np.cos(theta)], [np.sin(theta) * np.cos(theta), np.sin(theta) ** 2]]
    )


def op_retarder(theta, delta):
    """
    Jones matrix operator for a rotated optical retarder.

    The retarder has been rotated around a normal to its surface.

    Args:
        theta: rotation angle between fast axis and the horizontal plane [radians]
        delta: phase delay introduced between fast and slow - axes         [radians]
    """
    P = np.exp(+delta / 2 * 1j)
    Q = np.exp(-delta / 2 * 1j)
    D = np.sin(delta / 2) * 2j
    C = np.cos(theta)
    S = np.sin(theta)
    retarder = np.array([[C * C * P + S * S * Q, C * S * D], [C * S * D, C * C * Q + S * S * P]])
    if alternate_sign_convention:
        return np.conjugate(retarder)
    return retarder


def op_attenuator(t):
    """
    Jones matrix operator for an isotropic optical attenuator.

    The transmittance t=I / I_0 is the fraction of light getting
    through the attenuator or absorber.

    Args:
        t: fraction of intensity getting through attenuator  [---]
    """
    f = np.sqrt(t)
    return np.array([[f, 0], [0, f]])


def op_mirror():
    """Jones matrix operator for a perfect mirror."""
    return np.array([[1, 0], [0, -1]])


def op_rotation(theta):
    """
    Jones matrix operator that rotates the coordinate frame by +theta about the optical axis.

    Equivalently it rotates the polarization state by -theta: op_rotation(pi/4)
    turns horizontal light into light at -45 degrees.

    Args:
        theta : angle of rotation around optical axis  [radians]

    Returns:
        2x2 matrix of the rotation operator           [-]
    """
    return np.array([[np.cos(theta), np.sin(theta)], [-np.sin(theta), np.cos(theta)]])


def op_quarter_wave_plate(theta):
    """
    Jones matrix operator for a rotated quarter-wave plate.

    The QWP had been rotated around a normal to its surface.

    Args:
        theta : angle of fast axis measured CCW from horizontal  [radians]

    Returns:
        2x2 matrix of the quarter - wave plate operator     [-]
    """
    return op_retarder(theta, np.pi / 2)


def op_half_wave_plate(theta):
    """
    Jones matrix operator for a rotated half - wave plate.

    The half wave plate has been rotated around a normal to
    the surface of the plate.

    Args:
        theta : angle of fast axis measured CCW from horizontal  [radians]

    Returns:
        2x2 matrix of the half - wave plate operator     [-]
    """
    return op_retarder(theta, np.pi)


def op_fresnel_reflection(m, theta, n_i=1):
    """
    Jones matrix operator for Fresnel reflection at angle theta.

    Args:
        m :     complex index of refraction   [-]
        theta : angle from normal to surface  [radians]
        n_i:    real refractive index of incident medium [-]

    Returns:
        2x2 matrix of the Fresnel reflection operator     [-]
    """
    R = np.array(
        [
            [pypolar.fresnel.r_par_amplitude(m, theta, n_i=n_i), 0],
            [0, pypolar.fresnel.r_per_amplitude(m, theta, n_i=n_i)],
        ]
    )
    if alternate_sign_convention:
        return np.conjugate(R)
    return R


def op_fresnel_transmission(m, theta, n_i=1):
    """
    Jones matrix operator for Fresnel transmission at angle theta.

    This operator acts on field amplitudes in the p/s basis and returns the
    transmitted field amplitudes.  It does not include irradiance
    normalization factors.

    Args:
        m :     complex index of refraction       [-]
        theta : angle from normal to surface      [radians]
        n_i:    real refractive index of incident medium [-]

    Returns:
        2x2 Fresnel transmission operator           [-]
    """
    tper = pypolar.fresnel.t_per_amplitude(m, theta, n_i=n_i)
    tpar = pypolar.fresnel.t_par_amplitude(m, theta, n_i=n_i)
    T = np.array([[tpar, 0], [0, tper]], dtype=complex)
    if alternate_sign_convention:
        return np.conjugate(T)
    return T


def field_linear(theta):
    """Jones vector for linear polarized light at angle theta from horizontal plane."""
    return np.array([np.cos(theta), np.sin(theta)]).T


def field_right_circular():
    """Jones Vector for right circular polarized light."""
    J = 1 / np.sqrt(2) * np.array([1, 1j])
    if alternate_sign_convention:
        return np.conjugate(J)
    return J


def field_left_circular():
    """Jones Vector for left circular polarized light."""
    J = 1 / np.sqrt(2) * np.array([1, -1j])
    if alternate_sign_convention:
        return np.conjugate(J)
    return J


def field_horizontal():
    """Jones Vector for horizontal polarized light."""
    return np.array([1, 0])


def field_vertical():
    """Jones Vector for vertical polarized light."""
    return np.array([0, 1])


def field_ellipsometry(tanpsi, Delta):
    """
    Jones vector from ellipsometer parameters.

    This creates a Jones vector for the specific set of ellipsometry
    parameters tanpsi and Delta.  See Fujiwara table 3.1 for example

    Args:
        tanpsi: abs(E_x / E_y)             [-]
        Delta: angle(E_x) - angle(E_y)   [radians]

    Returns:
        Jones vector with specified characteristics
    """
    psi = np.arctan(tanpsi)
    J = np.array([np.sin(psi) * np.exp(1j * Delta), np.cos(psi)]).T
    if alternate_sign_convention:
        return np.conjugate(J)
    return J


def field_elliptical(azimuth, elliptic_angle, phi_x=0, E_0=1):
    """
    Jones vector for elliptically polarized light.

    Uses Azzam's equation 1.75 with the absolute phase chosen so that the x
    component has phase phi_x.  A positive elliptic_angle gives right-handed light.

    Args:
        azimuth: tilt angle of ellipse from x-axis           [radians]
        elliptic_angle: arctan(minor axis / major axis)    [radians]
        phi_x: phase for E field in x-direction              [radians]
        E_0: amplitude of field
    Returns:
        Jones vector with specified characteristics
    """
    ce = np.cos(elliptic_angle)
    se = np.sin(elliptic_angle)
    ca = np.cos(azimuth)
    sa = np.sin(azimuth)

    J = E_0 * np.stack(np.broadcast_arrays(ca * ce - sa * se * 1j, sa * ce + ca * se * 1j), axis=-1)

    J = J * np.exp(1j * (phi_x - np.angle(J[..., 0])))[..., np.newaxis]

    if alternate_sign_convention:
        return np.conjugate(J)
    return J


def field_components(Ex, Ey):
    """
    Build a Jones vector directly from x/y complex field components.

    Args:
        Ex: Complex electric-field component along x.
        Ey: Complex electric-field component along y.

    Returns:
        Jones vector `[Ex, Ey]`, conjugated when the alternate sign convention
        is active.
    """
    J = np.array([Ex, Ey])
    if alternate_sign_convention:
        return np.conjugate(J)
    return J


def interpret(J):
    """
    Interpret a Jones vector.

    Args:
        J: Jones vector with two complex entries.

    Examples:
        >>> print(interpret([1, 1j]))
        Intensity is 2.000
        Phase is 90.0°
        Right circular polarization

        >>> print(interpret([0.5, 0.5]))
        Intensity is 0.500
        Phase is 0.0°
        Linear polarization at 45.0 degrees CCW from x-axis

        >>> print(interpret(np.array([np.exp(-1j * np.pi), np.exp(-1j * np.pi / 3)])))
        Intensity is 2.000
        Phase is 120.0°
        Right elliptical polarization
            rotated -45.0° with respect to the axes
            ellipticity angle = 30.0°
            ellipticity (b/a) = 0.577

    Returns:
        Human-readable interpretation string. Malformed or unphysical inputs are
        reported with diagnostic strings.
    """
    try:
        arr = np.asarray(J, dtype=complex)
    except (TypeError, ValueError):
        message = "Malformed input: Jones vector must contain two numeric elements"
        return message

    if arr.size != 2:
        message = "Malformed input: Jones vector must have exactly two elements"
        return message

    JJ = np.reshape(arr, 2)
    if not np.all(np.isfinite(JJ.real)) or not np.all(np.isfinite(JJ.imag)):
        message = "Malformed input: Jones vector contains NaN or infinite values"
        return message

    inten = intensity(JJ)
    if inten <= 1e-12:
        message = "Unphysical Jones vector: zero intensity (polarization state is undefined)"
        return message

    # The ellipse helpers report the physical state (right-handed has ellipticity
    # angle > 0 in either convention).  JI, the vector in the default convention,
    # is used only to test for a non-rotated ellipse (phase of +/-90 degrees).
    JI = np.conjugate(JJ) if alternate_sign_convention else JJ

    eps = 1e-9
    delta = phase(JI)
    azi = np.degrees(ellipse_azimuth(JJ))
    ell = ellipticity(JJ)
    ell_angle_rad = ellipticity_angle(JJ)
    ell_angle = np.degrees(ell_angle_rad)

    def add_ellipticity_metrics(text):
        """Append ellipticity metrics with correct units."""
        text += f"    ellipticity angle = {ell_angle:.1f}°\n"
        text += f"    ellipticity (b/a) = {ell:.3f}"
        return text

    s = f"Intensity is {inten:.3f}\n"
    s += f"Phase is {np.degrees(phase(JJ)):.1f}°\n"  # phase is given in the user's convention

    # test linearity with S3 / S0: ellipticity_angle() takes a square root, which turns
    # round-off of 1e-16 into 1e-8 and would make some linear states look elliptical
    if abs(np.imag(np.conjugate(JI[0]) * JI[1])) < eps * inten:
        return s + f"Linear polarization at {azi:.1f} degrees CCW from x-axis"

    if abs(abs(ell_angle_rad) - np.pi / 4) < eps:
        if ell_angle_rad > 0:
            return s + "Right circular polarization"
        return s + "Left circular polarization"

    if ell_angle_rad > 0:
        hand = "Right"
        non_rotated = abs(delta - np.pi / 2) < eps
    else:
        hand = "Left"
        non_rotated = abs(delta + np.pi / 2) < eps

    if non_rotated:
        s += f"{hand} elliptical polarization, non-rotated\n"
    else:
        s += f"{hand} elliptical polarization\n"
        s += f"    rotated {azi:.1f}° with respect to the axes\n"

    return add_ellipticity_metrics(s)


def normalize(J, preserve_global_phase=True):
    """
    Normalize a Jones vector by dividing by its Euclidean norm.

    Args:
        J: Jones vector.
        preserve_global_phase: If `True` (default), preserve the global phase.
            If `False`, remove global phase by making the first non-zero
            component real and non-negative.

    Returns:
        Normalized Jones vector. A zero vector is returned unchanged.
    """
    arr = np.asarray(J, dtype=complex)
    if arr.size != 2:
        raise ValueError("Jones vector must have exactly two elements")

    vec = np.reshape(arr, 2)
    norm = np.linalg.norm(vec)
    if norm == 0:
        return vec

    out = vec / norm
    if preserve_global_phase:
        return out

    eps = 1e-15
    if abs(out[0]) > eps:
        phi = np.angle(out[0])
    else:
        phi = np.angle(out[1])

    return out * np.exp(-1j * phi)


def intensity(J):
    """Return the intensity abs(Ex)**2 + abs(Ey)**2 of a Jones vector (or array of them)."""
    J = np.asarray(J)
    inten = abs(J[..., 0]) ** 2 + abs(J[..., 1]) ** 2
    return inten


def phase(J):
    """Return the phase difference angle(Ey) - angle(Ex), between -pi and pi."""
    J = np.asarray(J)
    gamma = np.angle(J[..., 1]) - np.angle(J[..., 0])
    # Keep the phase difference on the principal branch [-pi, pi]
    # so equivalent Jones vectors do not differ by 2*pi multiples.
    return np.angle(np.exp(1j * gamma))


def _ellipticity_handedness(J):
    """Return handedness sign term proportional to the Stokes S3 component (> 0 for right-handed)."""
    J = np.asarray(J)
    h = np.imag(np.conjugate(J[..., 0]) * J[..., 1])
    return -h if alternate_sign_convention else h  # handedness is physical: same in both conventions


def ellipse_azimuth(J):
    """
    Return the angle between the major semi-axis and the x-axis.

    The polarization ellipse is rotated by this angle (called
    the azimuth) relative to the laboratory frame.
    """
    J = np.asarray(J)
    Ex0, Ey0 = np.abs(J[..., 0]), np.abs(J[..., 1])
    delta = phase(J)
    numer = 2 * Ex0 * Ey0 * np.cos(delta)
    denom = Ex0**2 - Ey0**2
    psi = 0.5 * np.arctan2(numer, denom)
    return psi


def ellipse_orientation(J):
    """
    Return the orientation angle of the polarization ellipse.

    This is a naming-parity alias for :func:`ellipse_azimuth`.
    """
    return ellipse_azimuth(J)


def ellipse_axes(J):
    """
    Return the semi-major and semi-minor radii of the ellipse.

    Twice these values will be the semi-major or semi-minor diameters.
    """
    J = np.asarray(J)
    Ex0, Ey0 = np.abs(J[..., 0]), np.abs(J[..., 1])
    alpha = ellipse_azimuth(J)
    delta = phase(J)
    C = np.cos(alpha)
    S = np.sin(alpha)
    asqr = (Ex0 * C) ** 2 + (Ey0 * S) ** 2 + 2 * Ex0 * Ey0 * C * S * np.cos(delta)
    bsqr = (Ex0 * S) ** 2 + (Ey0 * C) ** 2 - 2 * Ex0 * Ey0 * C * S * np.cos(delta)
    a = np.sqrt(abs(asqr))
    b = np.sqrt(abs(bsqr))
    return np.maximum(a, b), np.minimum(a, b)


def ellipticity(J):
    """
    Return the ellipticity of the polarization ellipse.

    This is the ratio of semi-minor to semi-major radii.
    The ellipticity is a measure of the fatness of the ellipse.
    The ellipticity can be defined to always be positive.  However
    negative values can be used to indicate left-handed polarization.
    Thus the ellipticity will range from -1 to 0 to 1 as light moves from
    LCP to Linear Polarization to RCP.
    """
    a, b = ellipse_axes(J)
    ratio = np.divide(b, a, out=np.zeros_like(a), where=a > 0)  # zero field: 0, as ellipticity_angle gives
    ratio = np.where(_ellipticity_handedness(J) < 0, -ratio, ratio)
    return ratio[()]


def ellipticity_angle(J):
    """
    Return the ellipticity angle of the polarization ellipse.

    The tangent of this angle is the ratio of semi-minor:semi-major
    radii.  It is between -pi / 4 ≤ angle ≤ pi / 4.  Positive values
    are for right-handed ellipticity.  Negative values for left-handed
    ellipticity.
    """
    a, b = ellipse_axes(J)  # a >= b >= 0
    epsilon = np.arctan2(b, a)
    return np.where(_ellipticity_handedness(J) < 0, -epsilon, epsilon)[()]


def amplitude_ratio(J):
    """
    Return the ratio of electric fields.

    This is the amplitude of the vibrations along y measured
    relative to the amplitude along x, abs(Ey) / abs(Ex).
    """
    J = np.asarray(J, dtype=complex)
    Ex0, Ey0 = np.abs(J[..., 0]), np.abs(J[..., 1])
    ratio = np.divide(Ey0, Ex0, out=np.full_like(Ex0, np.inf), where=Ex0 != 0)
    return ratio[()]


def amplitude_ratio_angle(J):
    """
    Return the angle whose tangent is the ratio of electric fields.

    The tangent of this angle is the ratio of electric fields in
    the y and x directions.
    """
    J = np.asarray(J)
    psi = np.arctan2(np.abs(J[..., 1]), np.abs(J[..., 0]))
    return psi


def polarization_variable(J):
    """
    Return the complex polarization variable, chi.

    This reduces the Jones vector to a single complex number and is useful
    when the amplitude and absolute phase are of secondary interest.  These
    are eliminated and chi is representative of the polarization state
    in the complex plane.  It is infinite when Ex is zero.
    """
    J = np.asarray(J, dtype=complex)
    Ex, Ey = J[..., 0], J[..., 1]
    chi = np.divide(Ey, Ex, out=np.full_like(Ex, np.inf), where=Ex != 0)
    return chi[()]


def poincare_point(J):
    """Return the point on the Poincaré sphere."""
    longitude = 2 * ellipse_azimuth(J)
    latitude = 2 * ellipticity_angle(J)  # RCP at the north pole, LCP at the south pole
    return latitude, longitude


def jones_op_to_mueller_op(JJ):
    """
    Convert a complex 2x2 Jones matrix to a real 4x4 Mueller matrix.

    Hauge, Muller, and Smith, "Conventions and Formulas for Using the Mueller-
    Stokes Calculus in Ellipsometry," Surface Science, 96, 81 - 107 (1980)

    Args:
        JJ:      Jones matrix
    Returns:
        equivalent 4x4 Mueller matrix
    """
    JJ = np.asarray(JJ)
    if alternate_sign_convention:
        J = np.conjugate(JJ)
    else:
        J = JJ
    M = np.zeros(shape=[4, 4], dtype=complex)
    C = np.conjugate(J)
    M[0, 0] = J[0, 0] * C[0, 0] + J[0, 1] * C[0, 1] + J[1, 0] * C[1, 0] + J[1, 1] * C[1, 1]
    M[0, 1] = J[0, 0] * C[0, 0] + J[1, 0] * C[1, 0] - J[0, 1] * C[0, 1] - J[1, 1] * C[1, 1]
    M[0, 2] = J[0, 1] * C[0, 0] + J[1, 1] * C[1, 0] + J[0, 0] * C[0, 1] + J[1, 0] * C[1, 1]
    M[0, 3] = 1j * (J[0, 1] * C[0, 0] + J[1, 1] * C[1, 0] - J[0, 0] * C[0, 1] - J[1, 0] * C[1, 1])

    M[1, 0] = J[0, 0] * C[0, 0] + J[0, 1] * C[0, 1] - J[1, 0] * C[1, 0] - J[1, 1] * C[1, 1]
    M[1, 1] = J[0, 0] * C[0, 0] - J[1, 0] * C[1, 0] - J[0, 1] * C[0, 1] + J[1, 1] * C[1, 1]
    M[1, 2] = J[0, 0] * C[0, 1] + J[0, 1] * C[0, 0] - J[1, 0] * C[1, 1] - J[1, 1] * C[1, 0]
    M[1, 3] = 1j * (J[0, 1] * C[0, 0] + J[1, 0] * C[1, 1] - J[1, 1] * C[1, 0] - J[0, 0] * C[0, 1])

    M[2, 0] = J[0, 0] * C[1, 0] + J[1, 0] * C[0, 0] + J[0, 1] * C[1, 1] + J[1, 1] * C[0, 1]
    M[2, 1] = J[0, 0] * C[1, 0] + J[1, 0] * C[0, 0] - J[0, 1] * C[1, 1] - J[1, 1] * C[0, 1]
    M[2, 2] = J[0, 0] * C[1, 1] + J[0, 1] * C[1, 0] + J[1, 0] * C[0, 1] + J[1, 1] * C[0, 0]
    M[2, 3] = 1j * (-J[0, 0] * C[1, 1] + J[0, 1] * C[1, 0] - J[1, 0] * C[0, 1] + J[1, 1] * C[0, 0])

    M[3, 0] = 1j * (J[0, 0] * C[1, 0] + J[0, 1] * C[1, 1] - J[1, 0] * C[0, 0] - J[1, 1] * C[0, 1])
    M[3, 1] = 1j * (J[0, 0] * C[1, 0] - J[0, 1] * C[1, 1] - J[1, 0] * C[0, 0] + J[1, 1] * C[0, 1])
    M[3, 2] = 1j * (J[0, 0] * C[1, 1] + J[0, 1] * C[1, 0] - J[1, 0] * C[0, 1] - J[1, 1] * C[0, 0])
    M[3, 3] = J[0, 0] * C[1, 1] - J[0, 1] * C[1, 0] - J[1, 0] * C[0, 1] + J[1, 1] * C[0, 0]
    MM = M.real / 2
    return MM


def _jones_to_stokes(J):
    """
    Convert Jones vector to Stokes vector.

    Args:
        J: Jones vector
    Returns:
        Stokes vector
    """
    if alternate_sign_convention:  # Stokes vectors are physical: the same in both conventions
        J = np.conjugate(J)
    Ex = abs(J[..., 0])
    Ey = abs(J[..., 1])
    phi = phase(J)

    S0 = Ex**2 + Ey**2
    S1 = Ex**2 - Ey**2
    S2 = 2 * Ex * Ey * np.cos(phi)
    S3 = 2 * Ex * Ey * np.sin(phi)
    return np.stack((S0, S1, S2, S3), axis=-1)


def jones_to_stokes(J):
    """
    Convert Jones vector to Stokes vector.

    Args:
        J: Jones vector with shape `(2,)` or `(2, 1)`, or an array of them with shape `(..., 2)`
    Returns:
        Stokes vector with shape `(4,)`, or an array with shape `(..., 4)`
    """
    J = np.asarray(J)
    if J.shape == (2, 1):  # column vector
        J = J[:, 0]
    if J.ndim == 0 or J.shape[-1] != 2:
        raise ValueError(f"Jones vectors must have shape (2,) or (..., 2), not {J.shape}")
    return _jones_to_stokes(J)
