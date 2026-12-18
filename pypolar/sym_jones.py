"""
Useful routines for symbolic manipulation of Jones vectors and matrices.

Creating Jones vectors for specific polarization states::

    * field_linear(angle)
    * field_left_circular()
    * field_right_circular()
    * field_horizontal()
    * field_vertical()
    * field_ellipsometry(tanpsi, Delta)
    * field_elliptical(azimuth, elliptic_angle)
    * field_components(A, B) [raw-component constructor]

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
    * ellipse_orientation(jones_vector)
    * ellipse_azimuth(jones_vector) [alias]
    * ellipse_axes(jones_vector)
    * ellipticity_angle(jones_vector)
    * ellipticity(jones_vector)
    * amplitude_ratio(jones_vector)
    * amplitude_ratio_angle(jones_vector)
    * polarization_variable(jones_vector)

Converting to Mueller formalism::

    * jones_op_to_mueller_op(jones_matrix)
    * jones_to_stokes(jones_vector)
"""

import numpy as np
import sympy
from pypolar import jones
from pypolar import sym_fresnel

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
    "ellipticity_angle",
    "ellipticity",
    "ellipse_axes",
    "amplitude_ratio",
    "amplitude_ratio_angle",
    "polarization_variable",
    "jones_op_to_mueller_op",
    "jones_to_stokes",
)

alternate_sign_convention = jones.alternate_sign_convention  # shared with pypolar.jones


def use_alternate_convention(state):
    """
    Set the sign convention used for Jones calculus.

    The setting is shared with the numeric modules: this calls
    `pypolar.jones.use_alternate_convention()`, which changes both.
    """
    jones.use_alternate_convention(state)


def op_linear_polarizer(theta):
    """
    Jones matrix operator for a rotated linear polarizer.

    The polarizer is rotated around a normal to its surface.

    Args:
        theta: rotation angle measured from the horizontal plane [radians]
    """
    return sympy.Matrix(
        [
            [sympy.cos(theta) ** 2, sympy.sin(theta) * sympy.cos(theta)],
            [sympy.sin(theta) * sympy.cos(theta), sympy.sin(theta) ** 2],
        ]
    )


def op_retarder(theta, delta):
    """
    Jones matrix operator for a rotated optical retarder.

    The retarder is rotated around a normal to its surface.

    Args:
        theta: rotation angle between fast-axis and the horizontal plane [radians]
        delta: phase delay introduced between fast and slow-axes         [radians]
    """
    P = sympy.exp(+delta / 2 * sympy.I)
    Q = sympy.exp(-delta / 2 * sympy.I)
    D = sympy.sin(delta / 2) * 2 * sympy.I
    C = sympy.cos(theta)
    S = sympy.sin(theta)
    retarder = sympy.Matrix([[C * C * P + S * S * Q, C * S * D], [C * S * D, C * C * Q + S * S * P]])
    if alternate_sign_convention:
        return sympy.conjugate(retarder)
    return retarder


def op_attenuator(t):
    """
    Jones matrix operator for an optical attenuator.

    Args:
        t: fraction of intensity passing through attenuator [---]
    """
    f = sympy.sqrt(t)
    return sympy.Matrix([[f, 0], [0, f]])


def op_mirror():
    """Jones matrix operator for a perfect mirror."""
    return sympy.Matrix([[1, 0], [0, -1]])


def op_rotation(theta):
    """
    Jones matrix operator that rotates the coordinate frame by +theta about the optical axis.

    Equivalently it rotates the polarization state by -theta.

    Args:
        theta : angle of rotation about optical axis  [radians]

    Returns:
        2x2 matrix of the rotation operator           [-]
    """
    return sympy.Matrix([[sympy.cos(theta), sympy.sin(theta)], [-sympy.sin(theta), sympy.cos(theta)]])


def op_quarter_wave_plate(theta):
    """
    Jones matrix operator for a rotated quarter-wave plate.

    The QWP is rotated about a normal to its surface.

    Args:
        theta : angle of fast axis measured CCW from horizontal  [radians]

    Returns:
        2x2 matrix of the quarter-wave plate operator     [-]
    """
    return op_retarder(theta, sympy.pi / 2)


def op_half_wave_plate(theta):
    """
    Jones matrix operator for a rotated half-wave plate.

    The HWP is rotated about a normal to its surface.

    Args:
        theta : angle of fast axis measured CCW from horizontal  [radians]

    Returns:
        2x2 matrix of the half-wave plate operator     [-]
    """
    return op_retarder(theta, sympy.pi)


def op_fresnel_reflection(m, theta, n_i=1):
    """
    Jones matrix operator for Fresnel reflection at angle.

    Args:
        m :     complex index of refraction   [-]
        theta : angle from normal to surface  [radians]
        n_i:    real refractive index of incident medium [-]

    Returns:
        2x2 matrix of the Fresnel reflection operator     [-]
    """
    m_rel = m / n_i
    R = sympy.Matrix(
        [[sym_fresnel.r_par_amplitude(m_rel, theta), 0], [0, sym_fresnel.r_per_amplitude(m_rel, theta)]]
    )
    if alternate_sign_convention:
        return sympy.conjugate(R)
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
    m_rel = m / n_i
    tpar = sym_fresnel.t_par_amplitude(m_rel, theta)
    tper = sym_fresnel.t_per_amplitude(m_rel, theta)
    T = sympy.Matrix([[tpar, 0], [0, tper]])
    if alternate_sign_convention:
        return sympy.conjugate(T)
    return T


def field_linear(theta):
    """Jones vector for linear polarized light at angle theta from horizontal plane."""
    return sympy.Matrix([sympy.cos(theta), sympy.sin(theta)])


def field_right_circular():
    """Jones Vector for right circular polarized light."""
    J = 1 / sympy.sqrt(2) * sympy.Matrix([1, sympy.I])
    if alternate_sign_convention:
        return sympy.conjugate(J)
    return J


def field_left_circular():
    """Jones Vector for left circular polarized light."""
    J = 1 / sympy.sqrt(2) * sympy.Matrix([1, -sympy.I])
    if alternate_sign_convention:
        return sympy.conjugate(J)
    return J


def field_horizontal():
    """Jones Vector for horizontal polarized light."""
    return field_linear(0)


def field_vertical():
    """Jones Vector for vertical polarized light."""
    return field_linear(sympy.pi / 2)


def field_ellipsometry(tanpsi, Delta):
    """
    Jones vector for using ellipsometer parameters.

    Args:
        tanpsi: abs(E_x / E_y)             [-]
        Delta: angle(E_x) - angle(E_y)   [radians]
    """
    psi = sympy.atan(tanpsi)
    J = sympy.Matrix([sympy.sin(psi) * sympy.exp(sympy.I * Delta), sympy.cos(psi)])
    if alternate_sign_convention:
        return sympy.conjugate(J)
    return J


def field_elliptical(azimuth, elliptic_angle, phi_x=0, E_0=1):
    """
    Jones vector for elliptically polarized light.

    Uses the same parameterization as the numeric Jones implementation.

    Args:
        azimuth: Tilt angle of ellipse from x-axis             [radians]
        elliptic_angle: arctan(minor-axis / major-axis)       [radians]
        phi_x: Phase for E field in x-direction                [radians]
        E_0: Total field amplitude
    """
    ce = sympy.cos(elliptic_angle)
    se = sympy.sin(elliptic_angle)
    ca = sympy.cos(azimuth)
    sa = sympy.sin(azimuth)

    J = E_0 * sympy.Matrix([ca * ce - sa * se * sympy.I, sa * ce + ca * se * sympy.I])

    phase0 = sympy.Piecewise((0, sympy.Eq(J[0], 0)), (sympy.arg(J[0]), True))
    J = J * sympy.exp(sympy.I * (phi_x - phase0))

    if alternate_sign_convention:
        return sympy.conjugate(J)
    return J


def field_components(A, B):
    """
    Build a Jones vector directly from x/y complex field components.
    """
    J = sympy.Matrix([A, B])
    if alternate_sign_convention:
        return sympy.conjugate(J)
    return J


def _definitely_true(expr):
    """Return True only if SymPy can prove that `expr` is true."""
    simplified = sympy.simplify(expr)
    return simplified is True or simplified == sympy.S.true


def _angle_text(angle):
    """Format an angle: in degrees like the numeric output when it has a value, else in radians."""
    angle = sympy.simplify(angle)
    if not angle.free_symbols:
        return f"{float(sympy.deg(angle)) + 0.0:.1f}°"
    return f"{angle} radians"


def _describe_symbolic_state(V):
    """Describe the polarized part of a symbolic Stokes vector V (4x1); shared with `pypolar.sym_mueller`."""
    S1, S2, S3 = V[1, 0], V[2, 0], V[3, 0]
    azimuth = _angle_text(sympy.atan2(S2, S1) / 2)
    chi = _angle_text(sympy.asin(S3 / sympy.sqrt(sympy.factor(S1**2 + S2**2 + S3**2))) / 2)

    if _definitely_true(sympy.Eq(S3, 0)):
        return [f"Linear polarization at {azimuth} CCW from x-axis"]

    if _definitely_true(S3 > 0):
        hand = "Right"
    elif _definitely_true(S3 < 0):
        hand = "Left"
    else:
        hand = None

    if hand and _definitely_true(sympy.Eq(S1**2 + S2**2, 0)):
        return [f"{hand} circular polarization"]

    first = f"{hand} elliptical polarization" if hand else "Elliptical polarization (handedness follows the sign of V)"
    return [first, f"    azimuth = {azimuth} CCW from x-axis", f"    ellipticity angle = {chi}"]


def interpret(J):
    """
    Interpret a symbolic Jones vector.

    The description matches `pypolar.jones.interpret`, with exact values:

    * Without symbols, the intensity is exact and the rest is the numeric
      description from `pypolar.jones.interpret`.
    * With symbols, the intensity is an expression, the phase difference and
      the azimuth and ellipticity angle are in degrees when they have a value
      (else in radians), and the state (linear, circular, handedness) is reported
      when SymPy can decide it.

    Args:
        J: Jones vector with two entries.

    Examples:
        >>> print(interpret(sympy.Matrix([1, sympy.I])))
        Intensity is 2
        Phase difference phi_y - phi_x is 90.0°
        Right circular polarization

    Returns:
        Human-readable interpretation string. Malformed inputs and a zero field
        are reported with diagnostic strings.
    """
    try:
        JJ = sympy.Matrix(J)
    except (TypeError, ValueError, sympy.SympifyError):
        return "Malformed input: Jones vector must contain two numeric elements"

    if len(JJ) != 2:
        return "Malformed input: Jones vector must have exactly two elements"
    JJ = JJ.reshape(2, 1).applyfunc(sympy.simplify)
    if any(value.has(sympy.nan, sympy.zoo, sympy.oo, -sympy.oo) for value in JJ):
        return "Malformed input: Jones vector contains NaN or infinite values"

    inten = sympy.simplify(sympy.Abs(JJ[0]) ** 2 + sympy.Abs(JJ[1]) ** 2)
    first = f"Intensity is {inten}"

    if not JJ.free_symbols:  # exact intensity, then the numeric description
        text = jones.interpret(np.array(JJ.evalf(), dtype=complex).reshape(2))
        if not text.startswith("Intensity is"):  # a diagnostic
            return text
        return "\n".join([first] + text.splitlines()[1:])

    # a field with symbols whose intensity is provably zero has already simplified to [0, 0]
    lines = [first, f"Phase difference phi_y - phi_x is {_angle_text(phase(JJ))}"]
    lines += _describe_symbolic_state(jones_to_stokes(JJ))
    return "\n".join(lines)


def intensity(J):
    """Return the intensity."""
    return sympy.conjugate(J.T) * J


def phase(J):
    """Return the phase angle(E_y) - angle(E_x), in (-pi, pi] (0 if either component is zero)."""
    product = J[1] * sympy.conjugate(J[0])
    return sympy.Piecewise((0, sympy.Eq(product, 0)), (sympy.arg(product), True))


def ellipse_orientation(J):
    """
    Return the angle between the major semi-axis and the x-axis.

    This angle is sometimes called the azimuth or psi.
    """
    Ex = sympy.Abs(J[0])
    Ey = sympy.Abs(J[1])
    delta = phase(J)
    numer = 2 * Ex * Ey * sympy.cos(delta)
    denom = Ex**2 - Ey**2
    return sympy.Piecewise(
        (0, sympy.Eq(numer, 0) & sympy.Eq(denom, 0)), (sympy.atan2(numer, denom) / 2, True)
    )


def ellipse_azimuth(J):
    """Backward-compatible alias for `ellipse_orientation()`."""
    return ellipse_orientation(J)


def ellipticity_angle(J):
    """Return the ellipticity angle chi, with tan(chi) = +/- b/a (positive for right-handed light)."""
    S = jones_to_stokes(J)
    return sympy.Piecewise((0, sympy.Eq(S[0], 0)), (sympy.asin(S[3] / S[0]) / 2, True))


def _ellipticity_handedness(J):
    """Return handedness sign term proportional to the Stokes S3 component."""
    return jones_to_stokes(J)[3]


def ellipse_axes(J):
    """Return the semi-major and semi-minor axes of the polarization ellipse."""
    Exo = sympy.Abs(J[0])
    Eyo = sympy.Abs(J[1])
    psi = ellipse_orientation(J)
    delta = phase(J)
    C = sympy.cos(psi)
    S = sympy.sin(psi)
    asqr = (Exo * C) ** 2 + (Eyo * S) ** 2 + 2 * Exo * Eyo * C * S * sympy.cos(delta)
    bsqr = (Exo * S) ** 2 + (Eyo * C) ** 2 - 2 * Exo * Eyo * C * S * sympy.cos(delta)
    return sympy.sqrt(abs(asqr)), sympy.sqrt(abs(bsqr))


def ellipticity(J):
    """Return the ellipticity ratio (minor/major), signed by handedness; 0 for a zero field."""
    a, b = ellipse_axes(J)
    if a == 0:  # zero field, matching ellipticity_angle and the numeric version
        return sympy.S.Zero
    ratio = b / a
    h = _ellipticity_handedness(J)
    return sympy.Piecewise((-ratio, h < 0), (ratio, True))


def amplitude_ratio(J):
    """
    Return the ratio of electric field amplitudes.

    This is the amplitude in the y-direction measured relative to x.
    """
    Ex0 = sympy.Abs(J[0])
    Ey0 = sympy.Abs(J[1])
    return sympy.Piecewise((sympy.oo, sympy.Eq(Ex0, 0)), (Ey0 / Ex0, True))


def amplitude_ratio_angle(J):
    """
    Return the angle whose tangent equals the amplitude ratio Ey/Ex.
    """
    Ex0 = sympy.Abs(J[0])
    Ey0 = sympy.Abs(J[1])
    return sympy.atan2(Ey0, Ex0)


def polarization_variable(J):
    """Return the complex polarization variable chi = E_y / E_x."""
    return J[1] / J[0]


def jones_op_to_mueller_op(J):
    """
    Convert a symbolic 2x2 Jones matrix to a symbolic 4x4 Mueller matrix.

    Args:
        J: Jones matrix in the x/y basis
    """
    sigma = (
        sympy.Matrix([[1, 0], [0, 1]]),
        sympy.Matrix([[1, 0], [0, -1]]),
        sympy.Matrix([[0, 1], [1, 0]]),
        sympy.Matrix([[0, -sympy.I], [sympy.I, 0]]),
    )

    if alternate_sign_convention:  # Mueller matrices are physical: the same in both conventions
        J = sympy.conjugate(J)
    J_dagger = sympy.conjugate(J.T)
    M = sympy.Matrix.zeros(4, 4)
    for i in range(4):
        for j in range(4):
            M[i, j] = sympy.trace(sigma[i] * J * sigma[j] * J_dagger) / 2
    return M


def jones_to_stokes(J):
    """
    Convert a symbolic Jones vector to a symbolic Stokes vector.

    Args:
        J: Jones vector in the x/y basis
    """
    E = sympy.Matrix(J)
    if E.shape == (1, 2):
        E = E.T

    sigma = (
        sympy.Matrix([[1, 0], [0, 1]]),
        sympy.Matrix([[1, 0], [0, -1]]),
        sympy.Matrix([[0, 1], [1, 0]]),
        sympy.Matrix([[0, -sympy.I], [sympy.I, 0]]),
    )

    if alternate_sign_convention:  # Stokes vectors are physical: the same in both conventions
        E = sympy.conjugate(E)
    E_dagger = sympy.conjugate(E.T)
    return sympy.Matrix([sympy.simplify((E_dagger * s * E)[0]) for s in sigma])
