"""
Symbolic manipulation of polarization using the Stokes/Mueller calculus.

The routines are broken up into four groups: (1) creating Stokes vectors, (2)
creating Mueller matrix operators, (3) interpretation, and (4) conversion.

Functions to create Stokes vectors::

    * stokes_components(I, Q, U, V)
    * stokes_linear(angle)
    * stokes_left_circular()
    * stokes_right_circular()
    * stokes_horizontal()
    * stokes_vertical()
    * stokes_unpolarized()
    * stokes_elliptical(DOP, azimuth, ellipticity)
    * stokes_ellipsometry(tanpsi, Delta)

Functions to create Mueller matrix operators::

    * op_linear_polarizer(angle)
    * op_retarder(fast_axis_angle, phase_delay)
    * op_attenuator(transmittance)
    * op_mirror()
    * op_rotation(angle)
    * op_quarter_wave_plate(fast_axis_angle)
    * op_half_wave_plate(fast_axis_angle)
    * op_fresnel_reflection(index_of_refraction, incidence_angle, n_i=1)
    * op_fresnel_transmission(index_of_refraction, incidence_angle, n_i=1)

Functions to interpret Stokes vectors::

    * intensity(stokes_vector)
    * degree_of_polarization(stokes_vector)
    * ellipse_orientation(stokes_vector)
    * ellipticity_angle(stokes_vector)
    * ellipse_axes(stokes_vector)
    * interpret(stokes_vector)

Functions to decompose Mueller matrices (numeric values only)::

    * lu_chipman(mueller_matrix)
    * lu_chipman_parameters(mueller_matrix)

Functions to convert::

    * stokes_to_jones(stokes_vector)
    * mueller_to_jones(mueller_matrix)
"""

import numpy as np
import sympy
from pypolar import mueller
from pypolar import sym_fresnel
from pypolar import sym_jones
from pypolar.sym_jones import _definitely_true, _describe_symbolic_state

__all__ = (
    "op_linear_polarizer",
    "op_retarder",
    "op_attenuator",
    "op_mirror",
    "op_rotation",
    "op_quarter_wave_plate",
    "op_half_wave_plate",
    "op_fresnel_reflection",
    "op_fresnel_transmission",
    "stokes_linear",
    "stokes_left_circular",
    "stokes_right_circular",
    "stokes_horizontal",
    "stokes_vertical",
    "stokes_unpolarized",
    "stokes_components",
    "stokes_ellipsometry",
    "stokes_elliptical",
    "intensity",
    "degree_of_polarization",
    "ellipse_orientation",
    "ellipticity_angle",
    "ellipse_axes",
    "interpret",
    "stokes_to_jones",
    "mueller_to_jones",
    "lu_chipman",
    "lu_chipman_parameters",
)


def op_linear_polarizer(theta):
    """
    Mueller matrix operator for a rotated linear polarizer.

    The polarizer is rotated about a normal to its surface.

    Args:
        theta: rotation angle measured from the horizontal plane [radians]
    """
    C2 = sympy.cos(2 * theta)
    S2 = sympy.sin(2 * theta)
    lp = sympy.Matrix([[1, C2, S2, 0], [C2, C2**2, C2 * S2, 0], [S2, C2 * S2, S2 * S2, 0], [0, 0, 0, 0]])
    return sympy.Rational(1, 2) * lp


def op_retarder(theta, delta):
    """
    Mueller matrix operator for a rotated optical retarder.

    The retarder is rotated about a normal to its surface.

    Args:
        theta: rotation angle between fast-axis and the horizontal plane [radians]
        delta: phase delay introduced between fast and slow-axes         [radians]
    """
    C2 = sympy.cos(2 * theta)
    S2 = sympy.sin(2 * theta)
    C = sympy.cos(delta)
    S = sympy.sin(delta)
    ret = sympy.Matrix(
        [
            [1, 0, 0, 0],
            [0, C2**2 + C * S2**2, (1 - C) * S2 * C2, -S * S2],
            [0, (1 - C) * C2 * S2, S2**2 + C * C2**2, S * C2],
            [0, S * S2, -S * C2, C],
        ]
    )
    return ret


def op_attenuator(t):
    """
    Mueller matrix operator for an optical attenuator.

    Args:
        t: fraction of light getting through attenuator  [---]
    """
    att = sympy.Matrix([[t, 0, 0, 0], [0, t, 0, 0], [0, 0, t, 0], [0, 0, 0, t]])
    return att


def op_mirror():
    """Mueller matrix operator for a perfect mirror."""
    mir = sympy.Matrix([[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, -1, 0], [0, 0, 0, -1]])
    return mir


def op_rotation(theta):
    """
    Mueller matrix operator that rotates the coordinate frame by +theta about the optical axis.

    Equivalently it rotates the polarization state by -theta.

    Args:
        theta: rotation angle  [radians]
    """
    C2 = sympy.cos(2 * theta)
    S2 = sympy.sin(2 * theta)
    rot = sympy.Matrix([[1, 0, 0, 0], [0, C2, S2, 0], [0, -S2, C2, 0], [0, 0, 0, 1]])
    return rot


def op_quarter_wave_plate(theta):
    """
    Mueller matrix operator for a rotated quarter-wave plate.

    The QWP is rotated about a normal to its surface.

    Args:
        theta: rotation angle between fast-axis and the horizontal plane [radians]
    """
    C2 = sympy.cos(2 * theta)
    S2 = sympy.sin(2 * theta)
    qwp = sympy.Matrix([[1, 0, 0, 0], [0, C2**2, C2 * S2, -S2], [0, C2 * S2, S2 * S2, C2], [0, S2, -C2, 0]])
    return qwp


def op_half_wave_plate(theta):
    """
    Mueller matrix operator for rotated half-wave plate.

    The HWP is rotated about a normal to its surface.

    Args:
        theta: rotation angle between fast-axis and the horizontal plane [radians]
    """
    C2 = sympy.cos(2 * theta)
    S2 = sympy.sin(2 * theta)
    hwp = sympy.Matrix(
        [[1, 0, 0, 0], [0, C2**2 - S2**2, 2 * C2 * S2, 0], [0, 2 * C2 * S2, S2 * S2 - C2**2, 0], [0, 0, 0, -1]]
    )
    return hwp


def op_fresnel_reflection(m, theta, n_i=1):
    """
    Mueller matrix operator for Fresnel reflection.

    Build the Mueller operator from complex field-amplitude reflection
    coefficients.  This preserves phase-delay effects while ensuring real
    Mueller matrix entries.

    Args:
        m :     complex index of refraction   [-]
        theta : angle from normal to surface  [radians]
        n_i:    real refractive index of incident medium [-]

    Returns:
        4x4 Fresnel reflection operator       [-]
    """
    m_rel = m / n_i
    r_par = sym_fresnel.r_par_amplitude(m_rel, theta)
    r_per = sym_fresnel.r_per_amplitude(m_rel, theta)

    rr_par = sympy.Abs(r_par) ** 2
    rr_per = sympy.Abs(r_per) ** 2
    cross = r_par * sympy.conjugate(r_per)

    a = sympy.Rational(1, 2) * (rr_par + rr_per)
    b = sympy.Rational(1, 2) * (rr_par - rr_per)
    c = sympy.re(cross)
    d = sympy.im(cross)

    return sympy.Matrix([[a, b, 0, 0], [b, a, 0, 0], [0, 0, c, d], [0, 0, -d, c]])


def op_fresnel_transmission(m, theta, n_i=1):
    """
    Mueller matrix operator for Fresnel transmission.

    The matrix acts on transmitted power: M[0, 0] = (T_par + T_per) / 2 and
    M[0, 1] = (T_par - T_per) / 2.  The p and s field amplitudes are each scaled
    by the square root of the Poynting-flux factor (n cos(theta_t) / n_i cos(theta_i)
    for a real index), which preserves their relative phase.

    Args:
        m :     complex index of refraction       [-]
        theta : angle from normal to surface      [radians]
        n_i:    real refractive index of incident medium [-]

    Returns:
        4x4 Fresnel transmission operator         [-]
    """
    m_rel = m / n_i
    t_par = sym_fresnel.t_par_amplitude(m_rel, theta)
    t_per = sym_fresnel.t_per_amplitude(m_rel, theta)

    # Poynting-flux factors, the same as in sym_fresnel.T_par and T_per
    cos_i, mcos_t, m_rel = sym_fresnel._cosines(m, theta, n_i)  # pylint: disable=protected-access
    f_par = sympy.re(mcos_t * sympy.conjugate(m_rel) / m_rel) / cos_i
    f_per = sympy.re(mcos_t) / cos_i

    tt_par = f_par * sympy.Abs(t_par) ** 2
    tt_per = f_per * sympy.Abs(t_per) ** 2
    cross = sympy.sqrt(f_par * f_per) * t_par * sympy.conjugate(t_per)

    a = sympy.Rational(1, 2) * (tt_par + tt_per)
    b = sympy.Rational(1, 2) * (tt_par - tt_per)
    c = sympy.re(cross)
    d = sympy.im(cross)

    return sympy.Matrix([[a, b, 0, 0], [b, a, 0, 0], [0, 0, c, d], [0, 0, -d, c]])


def stokes_linear(theta):
    """
    Stokes vector for linear polarized light at angle.

    Args:
        theta : angle from horizontal plane      [radians]
    """
    return sympy.Matrix([1, sympy.cos(2 * theta), sympy.sin(2 * theta), 0])


def stokes_right_circular():
    """Stokes vector for right circular polarized light."""
    return sympy.Matrix([1, 0, 0, 1])


def stokes_left_circular():
    """Stokes vector for left circular polarized light."""
    return sympy.Matrix([1, 0, 0, -1])


def stokes_horizontal():
    """Stokes vector for horizontal polarized light."""
    return sympy.Matrix([1, 1, 0, 0])


def stokes_vertical():
    """Stokes vector for vertical polarized light."""
    return sympy.Matrix([1, -1, 0, 0])


def stokes_unpolarized():
    """Stokes vector for unpolarized light."""
    return sympy.Matrix([1, 0, 0, 0])


def stokes_components(I, Q, U, V):  # noqa: E741
    """
    Stokes vector from explicit components.

    Args:
        I: Total intensity component.
        Q: Horizontal/vertical linear polarization component.
        U: +/-45 degree linear polarization component.
        V: Circular polarization component.

    Returns:
        Symbolic Stokes column vector.
    """
    return sympy.Matrix([I, Q, U, V])


def stokes_ellipsometry(tanpsi, Delta):
    """
    Stokes vector from ellipsometer parameters.

    Args:
        tanpsi: abs(E_x / E_y)                    [-]
        Delta: angle(E_x) - angle(E_y)        [radians]
    """
    psi = sympy.atan(tanpsi)
    c2p = sympy.cos(2 * psi)
    s2p = sympy.sin(2 * psi)
    return sympy.Matrix([1, -c2p, s2p * sympy.cos(Delta), -s2p * sympy.sin(Delta)])


def stokes_elliptical(DOP, azimuth, ellipticity):
    """
    Stokes vector from polarization ellipse parameters.

    Args:
        DOP: degree of polarization                   [-]
        azimuth: orientation of ellipse major-axis [radians]
        ellipticity: ratio of minor to major axes  [-]  (as in mueller.stokes_elliptical)
    """
    omega = sympy.atan(ellipticity)
    ce = sympy.cos(2 * omega)
    se = sympy.sin(2 * omega)
    ca = sympy.cos(2 * azimuth)
    sa = sympy.sin(2 * azimuth)
    return sympy.Matrix([1, DOP * ce * ca, DOP * ce * sa, DOP * se])


def intensity(S):
    """Return the intensity."""
    return S[0]


def degree_of_polarization(S):
    """Return the degree of polarization."""
    return sympy.Piecewise((0, sympy.Eq(S[0], 0)), (sympy.sqrt(S[1] ** 2 + S[2] ** 2 + S[3] ** 2) / S[0], True))


def ellipse_orientation(S):
    """
    Return orientation of the polarization ellipse.

    The orientation is the angle between the major semi-axis and the x-axis of
    the polarization ellipse (often represented by psi).
    """
    return sympy.Piecewise(
        (0, sympy.Eq(S[1], 0) & sympy.Eq(S[2], 0)), (sympy.atan2(S[2], S[1]) / 2, True)
    )


def ellipticity_angle(S):
    """
    Return ellipticity of the polarization ellipse.

    The ellipticity of the polarization ellipse (often represented by chi)
    of the polarized part of the light: S3 is divided by the polarized
    intensity sqrt(S1**2 + S2**2 + S3**2), not by S0.  It is 0 for
    unpolarized light.
    """
    Ip = sympy.sqrt(S[1] ** 2 + S[2] ** 2 + S[3] ** 2)
    if Ip == 0:
        return sympy.S.Zero
    return sympy.asin(S[3] / Ip) / 2


def ellipse_axes(S):
    """
    Return the semi-major and semi-minor axes.

    These are the axes of the polarization ellipse of the polarized part of
    the light, whose intensity is sqrt(S1**2 + S2**2 + S3**2).
    """
    Ip = sympy.sqrt(S[1] ** 2 + S[2] ** 2 + S[3] ** 2)
    absL = sympy.sqrt(S[1] ** 2 + S[2] ** 2)
    A = sympy.sqrt((Ip + absL) / 2)
    B = sympy.sqrt((Ip - absL) / 2)
    return A, B


def _to_real_sympy_matrix(x):
    """Convert input to a finite real SymPy matrix or return an error string."""
    try:
        M = sympy.Matrix(x)
    except (TypeError, ValueError):
        return None, "Malformed input: elements must be convertible to a matrix of numbers"

    for value in M:
        if value.has(sympy.nan, sympy.zoo, sympy.oo, -sympy.oo):
            return None, "Malformed input: matrix contains NaN or infinite values"
        if value.is_real is False:
            return None, "Malformed input: Stokes and Mueller quantities must be real"

    return M, None


def _interpret_mueller_matrix(M):
    """Describe a 4x4 symbolic Mueller matrix; a matrix without symbols is checked numerically."""
    if not M.free_symbols:  # use the numeric description, with Cloude's test
        return mueller.interpret(np.array(M.evalf(), dtype=float))

    lines = ["Mueller matrix"]
    warnings = []

    M00 = sympy.simplify(M[0, 0])
    lines.append(f"    transmittance for unpolarized light = {M00}")
    if _definitely_true(M00 < 0):
        warnings.append("M[0,0] is negative (negative output intensity for unpolarized input)")

    if _definitely_true(sympy.Eq(M00, 0)):
        warnings.append("M[0,0] is zero while other entries are non-zero")
    else:
        D = sympy.simplify(sympy.sqrt(M[0, 1] ** 2 + M[0, 2] ** 2 + M[0, 3] ** 2) / sympy.Abs(M00))
        P = sympy.simplify(sympy.sqrt(M[1, 0] ** 2 + M[2, 0] ** 2 + M[3, 0] ** 2) / sympy.Abs(M00))
        total = sum(value**2 for value in M)
        index = sympy.simplify(sympy.sqrt(total - M00**2) / (sympy.sqrt(3) * sympy.Abs(M00)))
        lines.append(f"    diattenuation = {D}")
        lines.append(f"    polarizance = {P}")
        lines.append(f"    depolarization index = {index}")
        if _definitely_true(D > 1):
            warnings.append(f"Diattenuation > 1 ({D})")
        if _definitely_true(P > 1):
            warnings.append(f"Polarizance > 1 ({P})")

    if warnings:
        lines.append("WARNING: matrix is not physically realizable:")
        for warning in warnings:
            lines.append(f"  - {warning}")
    else:
        lines.append("No violations found; Cloude's test of realizability needs values for the symbols")
    return "\n".join(lines)


def interpret(S):
    """
    Interpret a symbolic Stokes vector or Mueller matrix.

    The description matches `pypolar.mueller.interpret`, with exact values:

    * A Stokes vector without symbols gets I, Q, U, V and the degree of
      polarization as exact values, followed by the numeric description of the
      polarization from `pypolar.mueller.interpret`.
    * A Stokes vector with symbols gets whatever SymPy can decide: whether it is
      unpolarized, partially or fully polarized, its handedness, and its azimuth
      and ellipticity angle (in degrees when they have a value, else in radians).
    * A Mueller matrix without symbols is described by `pypolar.mueller.interpret`,
      including Cloude's test of physical realizability. With symbols, the
      transmittance, diattenuation, polarizance and depolarization index are
      given as expressions, and impossible values are reported when SymPy can
      prove them.

    Args:
        S: Stokes vector with shape `(4,)`, `(4, 1)` or `(1, 4)`, or Mueller
            matrix with shape `(4, 4)`.

    Examples:
        >>> print(interpret(stokes_linear(sympy.pi / 12)))
        I = 1
        Q = sqrt(3)/2
        U = 1/2
        V = 0
        Degree of polarization = 1
        Fully polarized light
        Linear polarization at 15.0° CCW from x-axis

    Returns:
        Human-readable interpretation string. Malformed inputs and physically
        impossible Stokes vectors are reported with diagnostic strings.
    """
    M, error = _to_real_sympy_matrix(S)
    if error is not None:
        return error

    if M.shape == (4, 4):
        return _interpret_mueller_matrix(M)

    if M.shape == (1, 4):
        V = M.T
    elif M.shape == (4, 1):
        V = M
    else:
        message = (
            "Malformed input: expected Stokes vector shape (4,), (4,1) or (1,4), "
            f"or Mueller matrix shape (4,4), got shape {M.shape}"
        )
        return message

    V = V.applyfunc(sympy.simplify)
    S0, S1, S2, S3 = V
    pnorm2 = sympy.simplify(S1**2 + S2**2 + S3**2)
    exact = [f"I = {S0}", f"Q = {S1}", f"U = {S2}", f"V = {S3}"]

    if not V.free_symbols:  # exact values, then the numeric description
        text = mueller.interpret(np.array(V.evalf(), dtype=float).reshape(4))
        numeric = text.splitlines()
        if not numeric[0].startswith("I = "):  # a diagnostic
            return text
        if len(numeric) == 5:  # no light
            return "\n".join(exact + numeric[4:])
        dop = sympy.simplify(sympy.sqrt(pnorm2) / S0)
        return "\n".join(exact + [f"Degree of polarization = {dop}"] + numeric[5:])

    if _definitely_true(S0 < 0):
        return f"Physically impossible Stokes vector: intensity I must be >= 0, got I = {S0}"

    if _definitely_true(sympy.Eq(S0, 0)) and _definitely_true(pnorm2 > 0):
        return "Physically impossible Stokes vector: non-zero polarization components with zero intensity"

    if _definitely_true(pnorm2 > S0**2):
        return (
            "Physically impossible Stokes vector: sqrt(Q^2+U^2+V^2) exceeds I "
            f"(sqrt(Q^2+U^2+V^2)^2 = {pnorm2}, I^2 = {sympy.simplify(S0**2)})"
        )

    Ip = sympy.simplify(sympy.sqrt(sympy.factor(pnorm2)))
    lines = exact + [f"Degree of polarization = {sympy.simplify(Ip / S0)}"]
    if _definitely_true(sympy.Eq(pnorm2, 0)):
        lines.append("Unpolarized light")
        return "\n".join(lines)

    if _definitely_true(sympy.Eq(pnorm2, S0**2)):
        lines.append("Fully polarized light")
    elif _definitely_true(pnorm2 < S0**2):
        unpolarized = sympy.simplify(S0 - Ip)
        lines.append(f"Partially polarized: polarized intensity = {Ip}, unpolarized intensity = {unpolarized}")
    else:
        lines.append("Degree of polarization is undetermined for these symbols")

    lines += _describe_symbolic_state(V)
    return "\n".join(lines)


def stokes_to_jones(S):
    """
    Convert a Stokes vector to a Jones vector.

    This conversion loses some of the information in the Stokes
    vector because the unpolarized fraction is lost.  Furthermore,
    since the Jones vector can differ by an arbitrary phase,
    the phase is chosen to make the horizontal component real.

    Args:
        S : a Stokes vector

    Returns:
         a corresponding Jones vector
    """
    if _definitely_true(sympy.Eq(S[0], 0)):
        return sympy.Matrix([0, 0])

    # Calculate the degree of polarization
    p = sympy.sqrt(S[1] ** 2 + S[2] ** 2 + S[3] ** 2) / S[0]

    # Normalize the Stokes parameters (first one will be 1, of course)
    Q = S[1] / (S[0] * p)
    U = S[2] / (S[0] * p)
    V = S[3] / (S[0] * p)

    # the Jones components
    A = sympy.sqrt((1 + Q) / 2)
    B = sympy.Piecewise((1, sympy.Eq(A, 0)), ((U + sympy.I * V) / (2 * A), True))

    # put them together in a vector with the amplitude of the polarized part
    J = sympy.sqrt(S[0] * p) * sympy.Matrix([A, B])
    if sym_jones.alternate_sign_convention:
        return sympy.conjugate(J)
    return J


def mueller_to_jones(M):
    """
    Convert a Mueller matrix to a Jones matrix.

    Theocaris, Matrix Theory of Photoelasticity, eqns 4.70-4.76, 1979.  The
    result is unique up to a global phase, chosen so that J[0, 0] is real; it
    needs J[0, 0] != 0 to fix the other phases.

    Only a non-depolarizing Mueller matrix has an equivalent Jones matrix.
    The test is tr(M^T M) = 4 M00^2 (Gil and Bernabeu, Optica Acta 32, 259,
    1985); it is applied when M contains no symbols.

    Args:
        M : a 4x4 Mueller matrix

    Returns:
         the corresponding 2x2 Jones matrix

    Raises:
        ValueError: if a numeric M is depolarizing
    """
    M = sympy.Matrix(M)
    if not M.free_symbols:
        excess = sympy.nsimplify((M.T * M).trace() - 4 * M[0, 0] ** 2)
        if abs(float(excess)) > 1e-9 * max(1.0, 4 * float(M[0, 0]) ** 2):
            raise ValueError(
                "Mueller matrix is depolarizing (tr(M^T M) != 4 M00^2), so it has no equivalent Jones matrix"
            )
    A = sympy.Matrix.zeros(2, 2)
    A[0, 0] = sympy.sqrt((M[0, 0] + M[0, 1] + M[1, 0] + M[1, 1]) / 2)
    # |J01|^2 = (M00 - M01 + M10 - M11) / 2 and |J10|^2 = (M00 + M01 - M10 - M11) / 2 for the
    # Mueller matrices of jones_op_to_mueller_op (Theocaris indexes the Jones matrix transposed)
    A[0, 1] = sympy.sqrt((M[0, 0] - M[0, 1] + M[1, 0] - M[1, 1]) / 2)
    A[1, 0] = sympy.sqrt((M[0, 0] + M[0, 1] - M[1, 0] - M[1, 1]) / 2)
    A[1, 1] = sympy.sqrt((M[0, 0] - M[0, 1] - M[1, 0] + M[1, 1]) / 2)

    theta = sympy.Matrix.zeros(2, 2)
    theta[0, 0] = 0
    theta[0, 1] = -sympy.atan2(M[0, 3] + M[1, 3], M[0, 2] + M[1, 2])
    theta[1, 0] = sympy.atan2(M[3, 0] + M[3, 1], M[2, 0] + M[2, 1])
    theta[1, 1] = sympy.atan2(M[3, 2] - M[2, 3], M[2, 2] + M[3, 3])

    phase = theta.applyfunc(lambda x: sympy.exp(sympy.I * x))
    J = A.multiply_elementwise(phase)
    if sym_jones.alternate_sign_convention:
        return sympy.conjugate(J)
    return J


def _numeric_mueller(M):
    """Return a SymPy Mueller matrix as a float array, or raise ValueError if it has symbols."""
    M = sympy.Matrix(M)
    if M.free_symbols:
        names = ", ".join(sorted(str(x) for x in M.free_symbols))
        raise ValueError(
            f"the Lu-Chipman decomposition needs numeric values; substitute values for {names} with M.subs()"
        )
    return np.array(M.evalf(), dtype=float)


def lu_chipman(M):
    """
    Decompose a Mueller matrix into a depolarizer, a retarder and a diattenuator.

    This is `pypolar.mueller.lu_chipman` for a SymPy matrix. The decomposition
    needs matrix square roots and inverses, so the matrix must not contain
    symbols, and the parts are returned with floating-point entries.

    Args:
        M: 4x4 Mueller matrix with M00 > 0 and no free symbols.

    Returns:
        Tuple (M_Delta, M_R, M_D) of 4x4 SymPy matrices with M = M_Delta * M_R * M_D.

    Raises:
        ValueError: if M contains symbols, is not 4x4 or has M00 <= 0.
    """
    return tuple(sympy.Matrix(part) for part in mueller.lu_chipman(_numeric_mueller(M)))


def lu_chipman_parameters(M):
    """
    Return the properties of the three parts of the Lu-Chipman decomposition.

    This is `pypolar.mueller.lu_chipman_parameters` for a SymPy matrix without
    symbols. Scalars are SymPy Floats and vectors are 3x1 SymPy matrices.

    Args:
        M: 4x4 Mueller matrix with M00 > 0 and no free symbols.

    Returns:
        Dict with the entries described in `pypolar.mueller.lu_chipman_parameters`.

    Raises:
        ValueError: if M contains symbols, is not 4x4 or has M00 <= 0.
    """
    params = mueller.lu_chipman_parameters(_numeric_mueller(M))
    return {
        key: sympy.Matrix(value) if np.ndim(value) else sympy.Float(float(value)) for key, value in params.items()
    }
