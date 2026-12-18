"""
Useful basic routines for managing polarization with the Stokes / Mueller calculus.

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

Functions to decompose Mueller matrices::

    * lu_chipman(mueller_matrix)
    * lu_chipman_parameters(mueller_matrix)

Functions to convert::

    * stokes_to_jones(stokes_vector)
    * mueller_to_jones(mueller_matrix)
"""

import numpy as np
import pypolar.jones
import pypolar.fresnel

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
    "stokes_components",
    "stokes_linear",
    "stokes_left_circular",
    "stokes_right_circular",
    "stokes_horizontal",
    "stokes_vertical",
    "stokes_unpolarized",
    "stokes_ellipsometry",
    "stokes_elliptical",
    "intensity",
    "degree_of_polarization",
    "ellipse_orientation",
    "ellipticity_angle",
    "ellipse_axes",
    "stokes_to_jones",
    "mueller_to_jones",
    "interpret",
    "lu_chipman",
    "lu_chipman_parameters",
)


def op_linear_polarizer(theta):
    """
    Mueller matrix operator for a rotated linear polarizer.

    The polarizer is rotated around a normal to its surface.

    Args:
        theta: rotation angle measured from the horizontal plane [radians]
    """
    C2 = np.cos(2 * theta)
    S2 = np.sin(2 * theta)
    lp = np.array([[1, C2, S2, 0], [C2, C2**2, C2 * S2, 0], [S2, C2 * S2, S2 * S2, 0], [0, 0, 0, 0]])
    return 0.5 * lp


def op_retarder(theta, delta):
    """
    Mueller matrix operator for a rotated optical retarder.

    The retarder is rotated around a normal to its surface.

    Args:
        theta: rotation angle between fast-axis and the horizontal plane [radians]
        delta: phase delay introduced between fast and slow-axes         [radians]
    """
    C2 = np.cos(2 * theta)
    S2 = np.sin(2 * theta)
    C = np.cos(delta)
    S = np.sin(delta)
    ret = np.array(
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
        t : fraction of light getting through attenuator [---]
    """
    att = np.array([[t, 0, 0, 0], [0, t, 0, 0], [0, 0, t, 0], [0, 0, 0, t]])
    return att


def op_mirror():
    """Mueller matrix operator for a perfect mirror."""
    mir = np.array([[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, -1, 0], [0, 0, 0, -1]])
    return mir


def op_rotation(theta):
    """
    Mueller matrix operator that rotates the coordinate frame by +theta about the optical axis.

    Equivalently it rotates the polarization state by -theta.

    Args:
        theta: rotation angle  [radians]
    """
    C2 = np.cos(2 * theta)
    S2 = np.sin(2 * theta)
    rot = np.array([[1, 0, 0, 0], [0, C2, S2, 0], [0, -S2, C2, 0], [0, 0, 0, 1]])
    return rot


def op_quarter_wave_plate(theta):
    """
    Mueller matrix operator for a quarter-wave plate.

    Args:
        theta: rotation angle between fast-axis and the horizontal plane [radians]

    Returns:
        a Mueller matrix operator for the rotated quarter-wave plate.
    """
    C2 = np.cos(2 * theta)
    S2 = np.sin(2 * theta)
    qwp = np.array([[1, 0, 0, 0], [0, C2**2, C2 * S2, -S2], [0, C2 * S2, S2 * S2, C2], [0, S2, -C2, 0]])
    return qwp


def op_half_wave_plate(theta):
    """
    Mueller matrix for a rotated half-wave plate.

    Args:
        theta: rotation angle between fast-axis and the horizontal plane [radians]

    Returns:
        a Mueller matrix operator for the rotated half-wave plate.
    """
    C2 = np.cos(2 * theta)
    S2 = np.sin(2 * theta)
    hwp = np.array(
        [[1, 0, 0, 0], [0, C2**2 - S2**2, 2 * C2 * S2, 0], [0, 2 * C2 * S2, S2 * S2 - C2**2, 0], [0, 0, 0, -1]]
    )
    return hwp


def op_fresnel_reflection(m, theta, n_i=1):
    """
    Mueller matrix operator for Fresnel reflection at angle theta.

    Convert from the Jones operator to ensure that phase changes are handled
    correctly and that results remain consistent with the field-amplitude
    Fresnel model.

    Args:
        m :     complex index of refraction   [-]
        theta : angle from normal to surface  [radians]
        n_i:    real refractive index of incident medium [-]

    Returns:
        4x4 Fresnel reflection Mueller matrix       [-]
    """
    J = pypolar.jones.op_fresnel_reflection(m, theta, n_i=n_i)
    R = pypolar.jones.jones_op_to_mueller_op(J)
    return R


def op_fresnel_transmission(m, theta, n_i=1):
    """
    Mueller matrix operator for Fresnel transmission at angle theta.

    The matrix acts on transmitted power: for incident Stokes vector S the
    transmitted Stokes vector carries the irradiance into the second medium, so
    M[0, 0] = (T_par + T_per) / 2 and M[0, 1] = (T_par - T_per) / 2.  The p and s
    field amplitudes t_par, t_per are each scaled by the square root of the
    Poynting-flux factor (n cos(theta_t) / n_i cos(theta_i) for a real index)
    before conversion, which preserves their relative phase.  Beyond the
    critical angle the matrix is zero.

    Args:
        m :     complex index of refraction       [-]
        theta : angle from normal to surface      [radians]
        n_i:    real refractive index of incident medium [-]

    Returns:
        4x4 Fresnel transmission operator         [-]
    """
    c, d, m_rel = pypolar.fresnel._cosines(m, theta, n_i)  # pylint: disable=protected-access
    f_par = np.real(d * np.conjugate(m_rel) / m_rel) / c  # same flux factors as fresnel.T_par and T_per
    f_per = np.real(d) / c
    J = pypolar.jones.op_fresnel_transmission(m, theta, n_i=n_i)
    J = np.diag([np.sqrt(f_par), np.sqrt(f_per)]) @ J
    return pypolar.jones.jones_op_to_mueller_op(J)


def stokes_linear(theta):
    """Stokes vector for light polarized at angle theta from the horizontal plane."""
    if np.isscalar(theta):
        return np.array([1, np.cos(2 * theta), np.sin(2 * theta), 0])
    theta = np.asarray(theta)
    return np.stack((np.ones_like(theta), np.cos(2 * theta), np.sin(2 * theta), np.zeros_like(theta)), axis=-1)


def stokes_right_circular():
    """Stokes vector for right circular polarized light."""
    return np.array([1, 0, 0, 1])


def stokes_left_circular():
    """Stokes vector for left circular polarized light."""
    return np.array([1, 0, 0, -1])


def stokes_horizontal():
    """Stokes vector for horizontal polarized light."""
    return np.array([1, 1, 0, 0])


def stokes_vertical():
    """Stokes vector for vertical polarized light."""
    return np.array([1, -1, 0, 0])


def stokes_unpolarized():
    """Stokes vector for unpolarized light."""
    return np.array([1, 0, 0, 0])


def stokes_components(I, Q, U, V):  # noqa: E741
    """
    Stokes vector from explicit components.

    Args:
        I: Total intensity component.
        Q: Horizontal/vertical linear polarization component.
        U: ±45 degree linear polarization component.
        V: Circular polarization component.

    Returns:
        Stokes vector with shape `(4,)` for scalar inputs, or stacked array with
        shape `(..., 4)` for broadcast-compatible array inputs.
    """
    if np.isscalar(I) and np.isscalar(Q) and np.isscalar(U) and np.isscalar(V):
        return np.array([I, Q, U, V])
    i, q, u, v = np.broadcast_arrays(I, Q, U, V)
    return np.stack((i, q, u, v), axis=-1)


def stokes_ellipsometry(tanpsi, Delta):
    """
    Stokes vector using ellipsometer parameters.

    This creates a Stokes vector for the specific set of ellipsometry
    parameters tanpsi and Delta.  See Fujiwara table 3.1 for example.

    Args:
        tanpsi: abs(E_x / E_y)             [-]
        Delta: angle(E_x) - angle(E_y)   [radians]

    Returns:
        normalized Stokes vector with specified properties
    """
    psi = np.arctan(tanpsi)
    cp = np.cos(2 * psi)
    sp = np.sin(2 * psi)
    cd = np.cos(Delta)
    sd = np.sin(Delta)
    if np.isscalar(tanpsi) and np.isscalar(Delta):
        return np.array([1, -cp, sp * cd, -sp * sd])

    cp, sp, cd, sd = np.broadcast_arrays(cp, sp, cd, sd)
    return np.stack((np.ones_like(cp), -cp, sp * cd, -sp * sd), axis=-1)


def stokes_elliptical(DOP, azimuth, ellipticity):
    """
    Stokes vector for partially polarized elliptically polarized light.

    Args:
        DOP: degree of polarization                     [-]
        azimuth: tilt of ellipse relative to horizontal [radians]
        ellipticity: ratio of minor to major axes       [-]

    Returns:
        normalized Stokes vector with specified properties
    """
    omega = np.arctan(ellipticity)
    cw = np.cos(2 * omega)
    sw = np.sin(2 * omega)
    ca = np.cos(2 * azimuth)
    sa = np.sin(2 * azimuth)
    if np.isscalar(DOP) and np.isscalar(azimuth) and np.isscalar(ellipticity):
        unpolarized = np.array([1 - DOP, 0, 0, 0])
        polarized = DOP * np.array([1, cw * ca, cw * sa, sw])
        return unpolarized + polarized

    dop, cw, sw, ca, sa = np.broadcast_arrays(np.asarray(DOP, dtype=float), cw, sw, ca, sa)
    return np.stack((np.ones_like(dop), dop * cw * ca, dop * cw * sa, dop * sw), axis=-1)


def intensity(S):
    """Return the intensity S0 of a Stokes vector (or array of them)."""
    return np.asarray(S)[..., 0]


def _polarized_intensity(S):
    """Return sqrt(S1**2 + S2**2 + S3**2), the intensity of the polarized part."""
    S = np.asarray(S, dtype=float)
    return np.sqrt(S[..., 1] ** 2 + S[..., 2] ** 2 + S[..., 3] ** 2)


def degree_of_polarization(S):
    """Return the degree of polarization (0 when the intensity is zero)."""
    S = np.asarray(S, dtype=float)
    Ip = _polarized_intensity(S)
    dop = np.divide(Ip, S[..., 0], out=np.zeros_like(Ip), where=S[..., 0] != 0)
    return dop[()]


def ellipse_orientation(S):
    """
    Return the angle between the major semi-axis and the x-axis.

    The polarization ellipse is rotated by an angle from the
    laboratory frame.  This is that angle: often represented by psi.
    """
    S = np.asarray(S)
    return 1 / 2 * np.arctan2(S[..., 2], S[..., 1])


def ellipticity_angle(S):
    """
    Return the ellipticity angle of the polarization ellipse.

    This parameter is often represented by Chi.  It describes the polarized
    part of the light, so it is S3 divided by the polarized intensity
    sqrt(S1**2 + S2**2 + S3**2), not by S0.  It is 0 for unpolarized light.
    """
    S = np.asarray(S, dtype=float)
    Ip = _polarized_intensity(S)
    ratio = np.divide(S[..., 3], Ip, out=np.zeros_like(Ip), where=Ip != 0)
    return (1 / 2 * np.arcsin(np.clip(ratio, -1, 1)))[()]


def ellipse_axes(S):
    """
    Return the semi-major and semi-minor axes of the polarization ellipse.

    The ellipse is that of the polarized part of the light, whose intensity
    is sqrt(S1**2 + S2**2 + S3**2).
    """
    S = np.asarray(S, dtype=float)
    Ip = _polarized_intensity(S)
    absL = np.sqrt(S[..., 1] ** 2 + S[..., 2] ** 2)
    A = np.sqrt((Ip + absL) / 2)
    B = np.sqrt(np.maximum(Ip - absL, 0) / 2)
    return A[()], B[()]


def _stokes_to_jones(S):
    """
    Convert a Stokes vector to a Jones vector.

    The Jones vector can only represent the part of the Stokes vector that is
    polarized.  This fraction is calculated and represented as a Jones vector
    with its horizontal component represented as a real number.

    The sign convention for the Jones vector can be set by calling
    `pypolar.jones.use_alternate_convention(True)`.  The default is to assume that
    the field is represented by exp(j * (omega * t - k * z)).

    Args:
        S: Stokes vector.

    Returns:
        Jones vector representing the polarized component of `S`.
    """
    # Fraction of intensity that is polarized
    Ip = np.sqrt(S[1] ** 2 + S[2] ** 2 + S[3] ** 2)

    if S[0] == 0 or Ip == 0:  # no light, or unpolarized light: no polarized part
        return np.array([0, 0], dtype=complex)

    # Normalize the remaining Stokes parameters to this fraction
    Q = S[1] / Ip
    U = S[2] / Ip
    V = S[3] / Ip

    # Amplitude of the polarized field
    E_0 = np.sqrt(Ip)

    # vertically polarized light has no E_x field
    if Q == -1:
        return np.array([0, E_0])

    # Assemble the Jones vector
    A = np.sqrt((1 + Q) / 2)
    J = E_0 * np.array([A, complex(U, V) / (2 * A)])

    if pypolar.jones.alternate_sign_convention:
        return np.conjugate(J)

    return J


def stokes_to_jones(S):
    """
    Convert a (list of) Stokes vector(s) to a (list of) Jones vector(s).

    The sign convention for the Jones vector can be set by calling
    `pypolar.jones.use_alternate_convention(True)`.  The default is to assume that
    the field is represented by exp(j * (omega * t - k * z)).

    Args:
        S: Single Stokes vector with shape `(4,)` or array with shape `(n, 4)`.

    Returns:
        Jones vector with shape `(2,)`, or an array of Jones vectors with shape `(..., 2)`.
    """
    S = np.asarray(S, dtype=float)
    if S.ndim == 0 or S.shape[-1] != 4:
        raise ValueError(f"Stokes vectors must have shape (4,) or (..., 4), not {S.shape}")
    if S.ndim == 1:
        return _stokes_to_jones(S)

    flat = S.reshape(-1, 4)
    J = np.array([_stokes_to_jones(SS) for SS in flat], dtype=complex)
    return J.reshape(S.shape[:-1] + (2,))


def mueller_to_jones(M):
    """
    Convert a Mueller matrix to a Jones matrix.

    Theocaris, Matrix Theory of Photoelasticity, eqns 4.70-4.76, 1979.  The
    result is unique up to a global phase, chosen so that J[0, 0] is real; it
    needs J[0, 0] != 0 to fix the other phases.

    Only a non-depolarizing Mueller matrix has an equivalent Jones matrix.
    The test is tr(M^T M) = 4 M00^2 (Gil and Bernabeu, Optica Acta 32, 259, 1985).

    Args:
        M: 4x4 Mueller matrix.

    Returns:
        Corresponding 2x2 Jones matrix.

    Raises:
        ValueError: if M is not 4x4 or is depolarizing
    """
    M = np.asarray(M, dtype=float)
    if M.shape != (4, 4):
        raise ValueError(f"Mueller matrix must have shape (4, 4), not {M.shape}")
    excess = np.trace(M.T @ M) - 4 * M[0, 0] ** 2
    if abs(excess) > 1e-9 * max(1.0, 4 * M[0, 0] ** 2):
        raise ValueError(
            "Mueller matrix is depolarizing (tr(M^T M) != 4 M00^2), so it has no equivalent Jones matrix"
        )
    A = np.empty((2, 2))
    A[0, 0] = np.sqrt((M[0, 0] + M[0, 1] + M[1, 0] + M[1, 1]) / 2)
    # |J01|^2 = (M00 - M01 + M10 - M11) / 2 and |J10|^2 = (M00 + M01 - M10 - M11) / 2 for the
    # Mueller matrices of jones_op_to_mueller_op (Theocaris indexes the Jones matrix transposed)
    A[0, 1] = np.sqrt((M[0, 0] - M[0, 1] + M[1, 0] - M[1, 1]) / 2)
    A[1, 0] = np.sqrt((M[0, 0] + M[0, 1] - M[1, 0] - M[1, 1]) / 2)
    A[1, 1] = np.sqrt((M[0, 0] - M[0, 1] - M[1, 0] + M[1, 1]) / 2)

    theta = np.empty((2, 2))
    theta[0, 0] = 0
    theta[0, 1] = -np.arctan2(M[0, 3] + M[1, 3], M[0, 2] + M[1, 2])
    theta[1, 0] = np.arctan2(M[3, 0] + M[3, 1], M[2, 0] + M[2, 1])
    theta[1, 1] = np.arctan2(M[3, 2] - M[2, 3], M[2, 2] + M[3, 3])

    JJ = A * np.exp(1j * theta)
    if pypolar.jones.alternate_sign_convention:
        return np.conjugate(JJ)
    return JJ


def _rotation_axis(m):
    """
    Return the retardance and fast-axis Stokes direction of a 3x3 retarder block.

    The block of `op_retarder(theta, delta)` gives delta and
    (cos(2 theta), sin(2 theta), 0). A retardance near pi, where the
    antisymmetric part vanishes, is handled with (m + I) / 2 = a a^T.
    """
    R = np.arccos(np.clip((np.trace(m) - 1) / 2, -1, 1))
    v = np.array([m[1, 2] - m[2, 1], m[2, 0] - m[0, 2], m[0, 1] - m[1, 0]])
    if R < 1e-12:
        return 0.0, np.zeros(3)
    if np.sin(R) > 1e-6:
        return R, v / (2 * np.sin(R))
    B = (m + np.eye(3)) / 2
    k = np.argmax(np.diag(B))
    axis = B[:, k] / np.sqrt(B[k, k])
    if np.linalg.norm(v) > 1e-9:  # just short of pi: the antisymmetric part still gives the sign
        sign = np.sign(np.dot(axis, v))
    else:  # exactly pi: a and -a are the same retarder; make the first non-zero component positive
        sign = np.sign(axis[np.argmax(np.abs(axis) > 1e-9)])
    return R, sign * axis / np.linalg.norm(axis)


def _rotation_between(u, w):
    """Return the smallest 3x3 rotation taking unit vector u to unit vector w."""
    c = np.dot(u, w)
    if c < -1 + 1e-12:  # opposite: turn by pi about any axis perpendicular to u
        n = np.cross(u, [1.0, 0, 0] if abs(u[0]) < 0.9 else [0, 1.0, 0])
        n /= np.linalg.norm(n)
        return 2 * np.outer(n, n) - np.eye(3)
    v = np.cross(u, w)
    K = np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]])
    return np.eye(3) + K + K @ K / (1 + c)


def lu_chipman(M):
    """
    Decompose a Mueller matrix into a depolarizer, a retarder and a diattenuator.

    Lu and Chipman, "Interpretation of Mueller matrices based on polar
    decomposition," J. Opt. Soc. Am. A 13, 1106-1113 (1996). The matrix is
    written as M = M_Delta @ M_R @ M_D: light passes through the diattenuator
    M_D first, then the retarder M_R, then the depolarizer M_Delta. The
    transmittance M00 is kept in M_D.

    When M is an ideal polarizer followed by other elements (diattenuation 1),
    the decomposition is not unique. The retarder is then the smallest rotation
    of the Poincare sphere that takes the transmitted state to the output state,
    and the depolarizer reduces the degree of polarization to that of the output.

    Args:
        M: 4x4 Mueller matrix with M00 > 0.

    Returns:
        Tuple (M_Delta, M_R, M_D) of 4x4 arrays.

    Raises:
        ValueError: if M is not a 4x4 real matrix with M00 > 0.
    """
    MM = np.asarray(M, dtype=float)
    if MM.shape != (4, 4):
        raise ValueError(f"Mueller matrix must have shape (4, 4), got {MM.shape}")
    Tu = MM[0, 0]
    if not Tu > 0:
        raise ValueError("Mueller matrix must have M00 > 0")
    Mn = MM / Tu

    # diattenuator
    Dv = Mn[0, 1:]
    D = np.linalg.norm(Dv)
    Dhat = Dv / D if D > 0 else np.zeros(3)
    root = np.sqrt(max(1 - D**2, 0))
    mD = root * np.eye(3) + (1 - root) * np.outer(Dhat, Dhat)
    MD = np.eye(4)
    MD[0, 1:] = Dv
    MD[1:, 0] = Dv
    MD[1:, 1:] = mD

    if root > 1e-6:
        Mp = Mn @ np.linalg.inv(MD)
        P_delta = Mp[1:, 0]
        m_prime = Mp[1:, 1:]
        # polar decomposition m' = m_Delta m_R with m_R a proper rotation (Lu-Chipman's sign rule)
        U, sigma, Vt = np.linalg.svd(m_prime)
        if np.linalg.det(m_prime) < -1e-9:
            mR = -(U @ Vt)
            m_delta = -(U @ np.diag(sigma) @ U.T)
        else:
            d = np.sign(np.linalg.det(U @ Vt))
            mR = U @ np.diag([1, 1, d]) @ Vt
            m_delta = U @ np.diag(sigma * [1, 1, d]) @ U.T
    else:  # ideal polarizer first: only the output state for Dhat is defined
        Pv = Mn[1:, 0]
        P = np.linalg.norm(Pv)
        mR = _rotation_between(Dhat, Pv / P) if P > 1e-12 else np.eye(3)
        m_delta = P * np.eye(3)
        P_delta = np.zeros(3)

    M_R = np.eye(4)
    M_R[1:, 1:] = mR
    M_Delta = np.eye(4)
    M_Delta[1:, 0] = P_delta
    M_Delta[1:, 1:] = (m_delta + m_delta.T) / 2
    return M_Delta, M_R, Tu * MD


def lu_chipman_parameters(M):
    """
    Return the properties of the three parts of the Lu-Chipman decomposition.

    See `lu_chipman`. Angles are in radians. Stokes directions are unit
    3-vectors (S1, S2, S3); linear states lie in the S1-S2 plane.

    Args:
        M: 4x4 Mueller matrix with M00 > 0.

    Returns:
        Dict with these entries:

        * ``transmittance``: M00, the transmittance for unpolarized light.
        * ``diattenuation``: D, between 0 and 1.
        * ``diattenuation_vector``: D times the Stokes direction of the state
          with the highest transmittance.
        * ``retardance``: total retardance R, between 0 and pi.
        * ``retardance_vector``: R times the Stokes direction of the fast
          eigenpolarization; `op_retarder(theta, delta)` gives
          delta * (cos(2 theta), sin(2 theta), 0).
        * ``linear_retardance``: delta of the linear retarder when the
          retarder is written as a rotator after a linear retarder.
        * ``fast_axis``: azimuth of that linear retarder's fast axis, in (-pi/2, pi/2].
          At a retardance of exactly pi the fast and slow axes give the same
          Mueller matrix; the one in (-pi/4, pi/4] is reported.
        * ``optical_rotation``: angle the rotator turns the polarization,
          counterclockwise positive (`op_rotation(theta)` gives -theta).
        * ``depolarization_power``: 1 - abs(tr(m_Delta)) / 3, 0 for no depolarization.
        * ``depolarizer_polarizance``: polarizance vector of the depolarizer.

    Raises:
        ValueError: if M is not a 4x4 real matrix with M00 > 0.
    """
    M_Delta, M_R, M_D = lu_chipman(M)
    Tu = M_D[0, 0]
    Dv = M_D[0, 1:] / Tu
    mR = M_R[1:, 1:]

    R, axis = _rotation_axis(mR)

    # retarder = rotator (rotates the polarization by psi) after a linear retarder
    # mR = op_rotation(phi / 2) m_delta; phi is undefined (taken as 0) when the linear retardance is pi
    y, x = mR[0, 1] - mR[1, 0], mR[0, 0] + mR[1, 1]
    phi = np.arctan2(y, x) if np.hypot(x, y) > 1e-9 else 0.0
    rot = np.array([[np.cos(phi), np.sin(phi), 0], [-np.sin(phi), np.cos(phi), 0], [0, 0, 1]])
    delta, lin_axis = _rotation_axis(rot.T @ mR)
    fast = 0.5 * np.arctan2(lin_axis[1], lin_axis[0])
    fast = np.pi / 2 - (np.pi / 2 - fast) % np.pi + 0.0  # into (-pi/2, pi/2]

    return {
        "transmittance": Tu,
        "diattenuation": np.linalg.norm(Dv),
        "diattenuation_vector": Dv,
        "retardance": R,
        "retardance_vector": R * axis,
        "linear_retardance": delta,
        "fast_axis": fast,
        "optical_rotation": -phi / 2 + 0.0,
        "depolarization_power": float(np.clip(1 - abs(np.trace(M_Delta[1:, 1:])) / 3, 0, 1)),
        "depolarizer_polarizance": M_Delta[1:, 0],
    }


def _to_real_array(x, eps=1e-12):
    """Convert input to a finite real numpy array or return an error message."""
    arr = np.asarray(x)

    if np.iscomplexobj(arr):
        imag_max = np.max(np.abs(arr.imag), initial=0)
        if imag_max > eps * np.max(np.abs(arr), initial=0):  # relative, so any units work
            return None, "input has non-zero imaginary parts; Mueller/Stokes quantities must be real"
        arr = arr.real

    try:
        arr = np.asarray(arr, dtype=float)
    except (TypeError, ValueError):
        return None, "input elements must be numeric"

    if not np.all(np.isfinite(arr)):
        return None, "input contains NaN or infinite values"

    return arr, None


# Pauli matrices in the order of the Stokes parameters (S0, S1, S2, S3)
_PAULI = (
    np.eye(2),
    np.array([[1, 0], [0, -1]]),
    np.array([[0, 1], [1, 0]]),
    np.array([[0, -1j], [1j, 0]]),
)


def _coherency_matrix(M):
    """
    Return Cloude's 4x4 Hermitian coherency matrix of a Mueller matrix.

    A Mueller matrix is physically realizable (a sum of non-depolarizing
    Mueller matrices) only if all eigenvalues of this matrix are non-negative.
    A non-depolarizing matrix has exactly one non-zero eigenvalue.
    """
    return sum(M[a, b] * np.kron(_PAULI[a], np.conjugate(_PAULI[b])) for a in range(4) for b in range(4)) / 4


def _interpret_mueller_matrix(M):
    """Describe a 4x4 Mueller matrix and check that it is physically realizable."""
    MM = np.asarray(M, dtype=float)  # interpret() has already validated shape and values
    lines = ["Mueller matrix"]

    scale = np.max(np.abs(MM))
    if scale == 0:
        lines.append("Zero matrix: blocks all light")
        return "\n".join(lines)
    eps = 1e-9 * scale  # round-off, relative to the size of the matrix

    warnings = []
    M00 = MM[0, 0]
    if M00 < -eps:
        warnings.append("M[0,0] is negative (negative output intensity for unpolarized input)")

    if abs(M00) <= eps:
        warnings.append("M[0,0] is zero while other entries are non-zero")
    else:
        D = np.linalg.norm(MM[0, 1:]) / abs(M00)
        P = np.linalg.norm(MM[1:, 0]) / abs(M00)
        index = np.sqrt(max(np.sum(MM**2) - M00**2, 0)) / (np.sqrt(3) * abs(M00))
        lines.append(f"    transmittance for unpolarized light = {M00:.4g}")
        lines.append(f"    diattenuation = {D:.4f}")
        lines.append(f"    polarizance = {P:.4f}")
        lines.append(f"    depolarization index = {index:.4f}")
        if D > 1 + 1e-9:
            warnings.append(f"Diattenuation > 1 (||row0[1:]|| / |M00| = {D:.3f})")
        if P > 1 + 1e-9:
            warnings.append(f"Polarizance > 1 (||col0[1:]|| / |M00| = {P:.3f})")

    test_states = {
        "unpolarized": np.array([1.0, 0.0, 0.0, 0.0]),
        "+Q": np.array([1.0, 1.0, 0.0, 0.0]),
        "-Q": np.array([1.0, -1.0, 0.0, 0.0]),
        "+U": np.array([1.0, 0.0, 1.0, 0.0]),
        "-U": np.array([1.0, 0.0, -1.0, 0.0]),
        "+V": np.array([1.0, 0.0, 0.0, 1.0]),
        "-V": np.array([1.0, 0.0, 0.0, -1.0]),
    }
    violating_states = []
    for name, Sin in test_states.items():
        Sout = MM @ Sin
        if Sout[0] < -eps or np.linalg.norm(Sout[1:]) > Sout[0] + eps:
            violating_states.append(name)
    if violating_states:
        warnings.append(f"maps valid test states to unphysical outputs ({', '.join(violating_states)})")

    eigenvalues = np.linalg.eigvalsh(_coherency_matrix(MM))
    if eigenvalues[0] < -eps:
        warnings.append(f"coherency matrix has a negative eigenvalue {eigenvalues[0]:.4g} (Cloude's test)")

    if warnings:
        lines.append("WARNING: matrix is not physically realizable:")
        for warning in warnings:
            lines.append(f"  - {warning}")
        return "\n".join(lines)

    lines.append("Physically realizable: its coherency matrix has no negative eigenvalues (Cloude's test)")
    if round(index, 4) == 1:
        lines.append("Non-depolarizing: equivalent to a Jones matrix")
    else:
        lines.append("Depolarizing")
    lines += _describe_lu_chipman(MM)
    return "\n".join(lines)


def _describe_lu_chipman(M):
    """Describe the diattenuator, retarder and depolarizer of the Lu-Chipman decomposition."""
    p = lu_chipman_parameters(M)
    lines = ["Lu-Chipman decomposition (diattenuator, then retarder, then depolarizer):"]

    D = p["diattenuation"]
    if round(D, 4) == 0:
        lines.append("    diattenuator: none")
    else:
        lines.append(f"    diattenuator (D = {D:.4f}) transmits best:")
        state = pypolar.jones._describe_state(*(p["diattenuation_vector"] / D))  # pylint: disable=protected-access
        lines += ["        " + line for line in state]

    R = np.degrees(p["retardance"])
    if round(R, 1) == 0:
        lines.append("    retarder: none")
    else:
        lines.append(f"    retarder: retardance = {R:.1f}°")
        delta = np.degrees(p["linear_retardance"])
        rotation = np.degrees(p["optical_rotation"])
        if round(delta, 1) != 0:
            fast = round(float(np.degrees(p["fast_axis"])), 1) + 0.0
            lines.append(f"        linear retardance = {delta:.1f}°, fast axis at {fast:.1f}° CCW from x-axis")
        if round(rotation, 1) != 0:
            lines.append(f"        optical rotation = {rotation:.1f}°")
        if round(D, 4) == 1:
            lines.append("        (after an ideal polarizer the retarder is not unique; the smallest is shown)")

    power = p["depolarization_power"]
    if round(power, 4) == 0:
        lines.append("    depolarizer: none")
    else:
        lines.append(f"    depolarizer: depolarization power = {power:.4f}")
    return lines


def interpret(S):
    """
    Interpret a Stokes vector or a Mueller matrix.

    For a Stokes vector (shape `(4,)`, `(4, 1)` or `(1, 4)`) the description has
    the four Stokes parameters, the degree of polarization, whether the light is
    unpolarized, partially polarized (with the polarized and unpolarized
    intensities) or fully polarized, and the state of the polarized part as in
    `pypolar.jones.interpret`: linear, right or left circular, or right or left
    elliptical with its azimuth (counterclockwise from the x-axis, in
    (-90°, 90°]), ellipticity angle (positive for right-handed light) and signed
    axis ratio b/a. A state within 1e-4 of linear or circular is reported as such,
    and "unpolarized" and "fully polarized" agree with the degree of polarization
    printed to four decimals.

    For a Mueller matrix (shape `(4, 4)`) the description has the transmittance
    for unpolarized light (M00), the diattenuation, the polarizance and the
    Gil-Bernabeu depolarization index (1 for a matrix without depolarization),
    and whether the matrix is physically realizable: its Cloude coherency matrix
    must have no negative eigenvalues, its diattenuation and polarizance must
    not exceed 1, and it must map valid test states to valid states. A
    realizable matrix is then described by its Lu-Chipman decomposition (see
    `lu_chipman_parameters`): the state the diattenuator transmits best, the
    retardance (split into a linear retarder with its fast axis and an optical
    rotation) and the depolarization power.

    Round-off tolerances are relative to the largest entry, so any units work.

    Args:
        S: Stokes vector or Mueller matrix.

    Examples:
        >>> print(interpret([1, 0, 0, 0]))
        I = 1
        Q = 0
        U = 0
        V = 0
        Degree of polarization = 0.0000
        Unpolarized light

        >>> print(interpret([2, 0.6, 0, 0.8]))
        I = 2
        Q = 0.6
        U = 0
        V = 0.8
        Degree of polarization = 0.5000
        Partially polarized: polarized intensity = 1, unpolarized intensity = 1
        Right elliptical polarization
            azimuth = 0.0° CCW from x-axis
            ellipticity angle = 26.6°
            ellipticity (b/a) = 0.500

        >>> print(interpret(op_linear_polarizer(0)))
        Mueller matrix
            transmittance for unpolarized light = 0.5
            diattenuation = 1.0000
            polarizance = 1.0000
            depolarization index = 1.0000
        Physically realizable: its coherency matrix has no negative eigenvalues (Cloude's test)
        Non-depolarizing: equivalent to a Jones matrix
        Lu-Chipman decomposition (diattenuator, then retarder, then depolarizer):
            diattenuator (D = 1.0000) transmits best:
                Linear polarization at 0.0° CCW from x-axis
            retarder: none
            depolarizer: none

        >>> print(interpret(op_quarter_wave_plate(np.pi / 6)))
        Mueller matrix
            transmittance for unpolarized light = 1
            diattenuation = 0.0000
            polarizance = 0.0000
            depolarization index = 1.0000
        Physically realizable: its coherency matrix has no negative eigenvalues (Cloude's test)
        Non-depolarizing: equivalent to a Jones matrix
        Lu-Chipman decomposition (diattenuator, then retarder, then depolarizer):
            diattenuator: none
            retarder: retardance = 90.0°
                linear retardance = 90.0°, fast axis at 30.0° CCW from x-axis
            depolarizer: none

    Returns:
        Human-readable interpretation string. Malformed inputs and physically
        impossible Stokes vectors are reported with diagnostic strings.
    """
    arr, error = _to_real_array(S)
    if error is not None:
        message = f"Malformed input: {error}"
        return message

    if arr.shape == (4, 4):
        return _interpret_mueller_matrix(arr)

    if arr.shape not in ((4,), (4, 1), (1, 4)):
        message = (
            "Malformed input: expected a Stokes vector with shape (4,) "
            f"or a Mueller matrix with shape (4, 4), got shape {arr.shape}"
        )
        return message

    S0, S1, S2, S3 = arr.reshape(4) + 0.0  # + 0.0 turns -0.0 into 0.0
    pnorm = np.sqrt(S1**2 + S2**2 + S3**2)
    eps = 1e-9 * max(abs(S0), pnorm)  # round-off, relative to the size of the vector
    if S0 < -eps:
        message = f"Physically impossible Stokes vector: intensity I must be >= 0, got I = {S0:.6g}"
        return message
    if abs(S0) <= eps < pnorm:
        message = "Physically impossible Stokes vector: non-zero polarization components with zero intensity"
        return message
    if pnorm > S0 + eps:
        message = f"Physically impossible Stokes vector: sqrt(Q^2+U^2+V^2) = {pnorm:.6g} exceeds I = {S0:.6g}"
        return message

    lines = [f"I = {S0:.4g}", f"Q = {S1:.4g}", f"U = {S2:.4g}", f"V = {S3:.4g}"]
    if S0 <= 0:  # only an all-zero vector gets here
        lines.append("No light (zero intensity)")
        return "\n".join(lines)

    dop = min(pnorm / S0, 1.0)
    lines.append(f"Degree of polarization = {dop:.4f}")
    if round(dop, 4) == 0:
        lines.append("Unpolarized light")
        return "\n".join(lines)

    if round(dop, 4) == 1:
        lines.append("Fully polarized light")
    else:
        lines.append(
            f"Partially polarized: polarized intensity = {S0 * dop:.4g}, "
            f"unpolarized intensity = {S0 * (1 - dop):.4g}"
        )

    # describe the polarized part from its normalized Stokes parameters
    lines += pypolar.jones._describe_state(S1 / pnorm, S2 / pnorm, S3 / pnorm)  # pylint: disable=protected-access
    return "\n".join(lines)
