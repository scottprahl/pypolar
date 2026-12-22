Changelog
=========

1.3.1 (unreleased)
------------------
* add ``make black`` and ``make lint``.
* write the changelog as valid GitHub Markdown, so that it can be pasted into a release.
* add ``make update-notebooks``, which re-executes the notebooks and saves their outputs.
* add ``make release-check``, which checks that the version is newer than every release.
* run physverify tests with ``make physverify``, only locally.
* move the Makefile targets shared with other packages to ``common.mk``.
* test the built wheel before publishing to PyPI.
* ``make citation`` also dates the changelog.
* replace the notebook test with a simpler MIT-licensed one, and test the notebooks in parallel.
* format with black.
* test on Linux for each push, and on Linux, macOS, and Windows before a release, with the same workflow files as other packages.

1.3.0 (2026-12-18)
------------------
This release is about correctness. pypolar now uses one sign convention throughout: the numeric and symbolic Jones, Mueller and Fresnel functions agree with each other, and every function also respects ``use_alternate_convention()``. Handedness, ellipticity, Stokes S3 and the Poincaré sphere all report the physical handedness. Several results change as a result:

* ``tanpsi_Delta_from_rho()`` no longer returns Delta off by pi when Re(rho) < 0.
* ``null_angles()`` and the rotating-analyzer quarter-wave-plate model are corrected.
* ``mueller.stokes_ellipsometry()`` uses Delta, not ``2*Delta``.
* Fresnel transmission now conserves energy, so R + T = 1, including for total internal reflection and absorbing media.
* ``jones.interpret()`` reports the right signs and states.
* ``mueller_to_jones()`` swapped abs(J01) and abs(J10), so it returned the wrong Jones matrix whenever the two differ.

New in this release:

* ``mueller.lu_chipman()`` and ``mueller.lu_chipman_parameters()`` split a Mueller matrix into a diattenuator, a retarder and a depolarizer (Lu-Chipman decomposition) and report the diattenuation, retardance, fast axis, optical rotation and depolarization power.
* The ``interpret()`` functions in all four Jones and Mueller modules have new, consistent output. ``mueller.interpret()`` checks that a Mueller matrix is physically realizable (Cloude's test) and describes it with the Lu-Chipman decomposition.
* The ellipsometry functions take ``n_i``, the index of the incident medium, like the Fresnel functions.

The conventions have been checked against thirteen standard texts. The *Jones Conventions* notebook explains where each book differs from pypolar and lists the errata found. If your results depend on any of the fixed functions above, check them after upgrading.

Use the functions through their submodules (``from pypolar import jones, mueller``). The top-level names such as ``pypolar.intensity`` are deprecated: they now issue a ``FutureWarning`` and will be removed in the next release. Each was the version from the last submodule that defined it, usually a symbolic one, so ``pypolar.intensity`` of a Jones vector quietly returned the wrong answer.

Detailed changes:

* fix ``tanpsi_Delta_from_rho()`` returning Delta off by pi when Re(rho) < 0; now also accepts arrays.
* fix ``null_angles()``: the fourth zone-1 pair had analyzer angle pi instead of A + pi.
* fix ``null_angles_report()`` ignoring ``deg`` and labelling radians as degrees.
* fix rotating-analyzer QWP model (signal and inversion) to match Azzam & Bashara eqn 3.297.
* fix ``rotating_analyzer_signal_from_rho()`` and ``rho_from_rotating_analyzer_data()`` with ``deg=True``.
* fix swapped polarizer/analyzer values in zone 2/4 null-angle error messages.
* remove unused ``rotating_analyzer_signal_from_rho_old()`` and ``rho_from_rotating_analyzer_data_old()``.
* require matplotlib >= 3.3.
* fix ``mueller.stokes_ellipsometry()`` using ``2*Delta`` instead of Delta.
* fix ``T_par()``/``T_per()`` (numeric and symbolic) exceeding 1 for total internal reflection and absorbing media; R + T = 1 now holds everywhere.
* fix alternate sign convention: ``jones.op_retarder()`` no longer also negates the angle (or mutates array input), and ``jones_to_stokes()`` returns the same physical Stokes vector in both conventions.
* fix psi in the Ex/Ey ellipse panel (showed 90° - psi), label the ellipticity angle as chi, and remove the repeated last frame of ``draw_jones_animated()``.
* fix ``sym_jones`` circular handedness: ``field_right_circular()``, ``jones_to_stokes()``, ``jones_op_to_mueller_op()`` and ``sym_mueller.stokes_to_jones()`` disagreed with ``jones.py`` and with ``sym_jones``'s own operators.
* fix ``jones.interpret()``: printed ellipticity angle, b/a and phase had the wrong sign, linear light at -45° was reported as +45°, and some linear states were called elliptical.
* ``jones.ellipticity_angle()``, ``ellipticity()`` and ``poincare_point()`` now report the physical handedness (> 0 for right-handed) in both conventions; ``poincare_point()`` put left circular light at the north pole.
* Fresnel Jones operators and ``mueller_to_jones()`` (numeric and symbolic) now follow the alternate convention, so Fresnel Mueller matrices no longer change sign with it.
* ``mueller.op_fresnel_transmission()`` and ``sym_mueller.op_fresnel_transmission()`` now return power-normalized matrices (M00 = (``T_par`` + ``T_per``)/2, zero beyond the critical angle), so reflected plus transmitted intensity equals the incident intensity; previously they used ``|t|^2`` without the m cos(``theta_t``)/cos(``theta_i``) factor.
* ``jones_to_stokes()``, ``stokes_to_jones()``, ``jones_op_to_mueller_op()`` and ``mueller_to_jones()`` accept plain lists.
* fix docstrings: ``op_rotation()`` rotates the frame by +theta (the light by -theta), wave-plate ``theta`` is the fast-axis angle from horizontal, ``amplitude_ratio()`` is Ey/Ex.
* fix sign and labelling errors in the notebooks: circular Jones vectors and retardance in 05a, shifted Jones vectors in 02, Fresnel Mueller matrices at 45° and Brewster in 06, swapped phase plots and tan psi in 07, Delta in 10b.
* verify sign conventions against Archer (1968), Azzam & Bashara (1977), Born & Wolf (1999), Clarke & Grainger (1971), Collett (2005), Fowles (1975), Goldstein (2003), Hecht (2002), Kliger et al. (1990), Shurcliff (1962), Tompkins (1993), Tompkins & Irene (2005) and Woollam (2001); regression tests for each book's tables and examples are in ``tests/test_mueller.py`` and ``tests/test_ellipsometry.py``.
* document each book's convention and its errata in ``02-Jones-Conventions.ipynb``: misprinted elliptical-retarder Mueller matrices (Shurcliff p. 170, Kliger p. 289), swapped ±45° quarter-wave plates (Fowles Table 2.1), the wrong sign of S3 (Hecht eqn 8.46d), the transposed wave-plate Mueller matrix (Collett p. 20), the inconsistent circular states (Goldstein Appendices A and B) and the ``r_p`` sign (Archer eqn 28), the total-internal-reflection Mueller matrix and principal-azimuth formula (Clarke p. 64, eqn 2.40) and the mixed time conventions in Humlíček's chapter of Tompkins & Irene; add a full reference list.
* gaertner: ``get_reflectance()`` raises ``EllipsometerError`` on a short read instead of returning zeros; ``connect_to_ellipsometer()`` raises ``ConnectionError`` instead of returning None; ``read_data_with_name()`` raises ``FileNotFoundError`` and warns if the file does not hold 72 values.
* gaertner: ``avg_reflectance()`` returns the float mean (it truncated to integers) and warns when it averaged fewer revolutions than requested.
* gaertner: saved files are never overwritten, have plain ASCII names, record the settings in a header and take a ``directory`` argument; ``save_data_with_time_stamp()`` takes a ``prefix``; old data files still read. Add ``list_serial_ports()``; use warnings rather than print; the module is now included in coverage.
* Arduino sketch (version 5, moved to ``firmware/gaertner-controller/``): records a fresh revolution after each request instead of sending one that may predate it; checks for exactly 72 readings between 0° markers; times out instead of hanging when the analyzer stops; replies with a framed packet (start byte, sequence number, status, checksum) that ``gaertner.py`` verifies. The new protocol is not compatible with earlier sketches. ``make firmware-test`` compiles the sketch on the host and simulates the ellipsometer.
* ``sym_jones`` and ``sym_mueller`` now follow ``use_alternate_convention()`` in operators and conversions, like the numeric modules.
* fix ``sym_jones.ellipticity_angle()`` (wrong formula), NaN orientation for circular light, and unwrapped ``sym_jones.phase()``.
* ``sym_mueller.stokes_elliptical()`` third argument is now the axis ratio b/a, matching ``mueller.stokes_elliptical()``.
* ``sym_fresnel`` conjugates indices with positive imaginary part and handles real symbolic indices like numbers.
* fix gaertner: data files lost their last value on read-back, ``avg_reflectance()`` averaged failed reads in as zeros, stale serial bytes are now flushed, and Windows COM ports are accepted.
* fix garbled degree signs ("Â°") in ellipse and field plot annotations.
* use f-strings for all printed and reported text, including notebooks; enforced by pylint C0209 and ruff UP031/UP032.
* lint all Python in the repository: ruff now covers ``docs/`` and the notebooks, pylint covers ``docs/*.py``.
* seed the simulated noise in the ellipsometry notebooks so their output is reproducible.
* fix "Wrong shape" messages in ``jones_to_stokes()``/``stokes_to_jones()`` that showed swapped dimensions.
* add ``tests/test_ellipsometry.py``; unit-test coverage is now 100%.
* fix ``rho_from_PSA()`` returning pi - Delta for polarizer angles outside 0-90°, and NaN for noisy data near Delta = 0 or 180°.
* fix ``rotating_analyzer_signal_from_m()``: an extra cos(P)^2 factor meant the signal's mean was not ``average``; it now equals ``rotating_analyzer_signal_from_rho()`` for the same sample.
* ``fresnel.ellipsometry_index()`` now picks the absorbing branch (Im m <= 0) like ``m_from_rho()``; ``m_from_rho()`` accepts lists and 0-d arrays.
* ``fresnel.brewster()`` returns the pseudo-Brewster angle (minimum of ``R_par``) for complex m instead of raising TypeError.
* the rotating-analyzer signal generators accept a single analyzer angle.
* ``use_alternate_convention()`` in ``jones``, ``sym_jones`` and the top-level ``pypolar`` namespace now changes one shared setting; ``pypolar.use_alternate_convention()`` previously left the numeric modules and plots unchanged.
* deprecate the top-level function names (``pypolar.intensity``, ``pypolar.op_linear_polarizer`` and so on): they issue a ``FutureWarning`` naming the submodules to use instead and will be removed in the next release. The submodules (``pypolar.jones``, ``pypolar.mueller``, ...) are now the top-level interface, and ``from pypolar import *`` imports only them.
* ``mueller.ellipticity_angle()`` and ``ellipse_axes()`` (numeric and symbolic) describe the polarized part of partially polarized light (S3 / sqrt(S1^2+S2^2+S3^2), not S3 / S0) and return 0 for unpolarized light.
* ``mueller.stokes_to_jones()`` returns [0, 0] for unpolarized light instead of NaN.
* Jones and Stokes interpretation functions accept plain lists and arrays of vectors (shape (..., 2) or (..., 4)); ``jones_to_stokes()`` and ``stokes_to_jones()`` return float/complex arrays instead of object arrays and raise ValueError for a wrong shape instead of printing and returning None; ``jones.field_elliptical()`` returns shape (N, 2) for array angles like the other field constructors; the Stokes constructors keep the Stokes index last for N-d input.
* ``jones.ellipticity()`` is 0 for a zero field, and ``polarization_variable()`` is infinite when Ex = 0, instead of NaN or ZeroDivisionError.
* fix the chi label in ``draw_jones_ellipse()`` under the alternate convention (it had the wrong sign); the phase labels now use the user's convention. Unpolarized light and zero fields plot without errors.
* remove the duplicate ``rho_from_rotating_analyzer_data`` from ``ellipsometry.__all__``.
* fix ``mueller_to_jones()`` (numeric and symbolic) swapping abs(J01) and abs(J10): it returned the wrong Jones matrix whenever they differ (any matrix that is not symmetric in magnitude); it now also raises ValueError for a depolarizing Mueller matrix (tr(M^T M) != 4 M00^2) or a wrong shape.
* ``rho_from_m()``, ``m_from_rho()``, ``m_from_tanpsi_and_Delta()``, ``null_angles()``, ``null_angles_report()``, ``rotating_analyzer_signal_from_m()`` and ``m_from_rotating_analyzer_data()`` take ``n_i``, the index of the incident medium, like the fresnel functions.
* ``rho_from_zone_2_null_angles()`` and ``rho_from_zone_4_null_angles()`` raise ValueError for angles outside the zone instead of printing and returning 0.
* ``sym_fresnel`` gives the numeric values for symbols without assumptions too, including beyond the critical angle (it picked the growing root); ``sym_jones.ellipticity()`` of a zero field is 0, not NaN.
* plotting: ``color=``, ``c=``, ``ls=`` and ``marker=`` replace the default styles without "redundantly defined" warnings; ``draw_jones_ellipse()`` takes ``ax=`` (one axis with ``simple=True``, otherwise a pair); the Stokes plots note the degree of polarization when only the polarized part of the light is drawn.
* ``jones.interpret()``: an ellipse with its axes along x and y now reports its azimuth (0° or 90°) instead of "non-rotated", which described both; every ellipse reports "azimuth = X° CCW from x-axis"; states within 1e-4 of linear or circular are reported as such (the Fresnel rhomb output in notebook 08 was "left elliptical" with b/a = -1.000); weak fields are no longer rejected as zero intensity and their intensity is printed with 4 significant digits; azimuths are rounded into (-90°, 90°] and never print as -0.0; the phase line is labelled "Phase difference ``phi_y`` - ``phi_x``"; linear azimuths are given to 0.1° and in degree signs ("Linear polarization at 45.0° CCW from x-axis"); the docstring describes the output and its examples are doctests. Docstring fixes throughout.
* ``mueller.interpret()`` of a Mueller matrix applies Cloude's test (the coherency matrix must have no negative eigenvalues), so it now rejects impossible matrices such as diag(1, 1, 1, -1) that passed the old checks; it also reports the transmittance for unpolarized light, the diattenuation, the polarizance and the depolarization index, and says whether the matrix depolarizes.
* ``mueller.interpret()`` of a Stokes vector describes the polarized part with the same rules and wording as ``jones.interpret()`` (within 1e-4 of linear or circular, azimuth in (-90°, 90°], no -0.0, "°"); tolerances are relative, so weak or strong light is no longer reported as "No light" or printed as 0.000 or 1000000.000; values are printed with 4 significant digits and the degree of polarization to 4 decimals, and "unpolarized" and "fully polarized" agree with it; (4, 1) and (1, 4) Stokes vectors are accepted; the check on imaginary parts is relative; the docstring describes the output and its examples are doctests.
* ``sym_mueller.interpret()`` matches ``mueller.interpret()``: it no longer prints its result as well as returning it; without symbols it gives the exact Stokes parameters and degree of polarization followed by the numeric description, and a Mueller matrix gets the numeric description with Cloude's test; with symbols it reports handedness, circular light and the degree of polarization when SymPy can decide them, angles in degrees when they have a value (else in radians), and the matrix transmittance, diattenuation, polarizance and depolarization index as expressions.
* ``sym_jones.interpret()`` matches ``jones.interpret()``: it no longer prints error messages as well as returning them; without symbols it gives the exact intensity followed by the numeric description; with symbols it gives the phase difference, the state (linear, circular, handedness) when SymPy can decide it, and angles in degrees when they have a value (else in radians), instead of the old raw expressions for phase, amplitude ratio, ellipticity angle and orientation.
* add ``mueller.lu_chipman()`` and ``mueller.lu_chipman_parameters()`` (and ``sym_mueller`` versions for matrices without symbols): the Lu-Chipman polar decomposition M = ``M_Delta`` ``M_R`` ``M_D`` into a depolarizer, a retarder and a diattenuator, with the transmittance, diattenuation, retardance, fast axis, optical rotation and depolarization power. Notebook 06 has an example. ``mueller.interpret()`` (and ``sym_mueller.interpret()`` without symbols) describes a physically realizable Mueller matrix with it: the state the diattenuator transmits best, the retardance with its fast axis and optical rotation, and the depolarization power.
* release workflow: the PyPI workflow refuses to publish unless the tag, ``__version__`` and the citation agree, runs the tests before building, checks the built file names and runs only from a tag. ``make citation`` updates ``CITATION.cff`` and ``README.rst`` before tagging (replacing the workflow that pushed them after the release, so releases carried the previous citation); ``make citation-check`` (also checks that the top CHANGELOG entry is a dated entry for ``__version__``, so an unbumped version is caught) is part of ``make rcheck``; the BibTeX key year is now updated. ``make rcheck`` no longer deletes the venv, uv.lock or local data, makes lint failures fatal, builds dist/ once and reuses it for JupyterLite, and checks the sdist and wheel with twine, the Sphinx docs with warnings as errors and the JupyterLite site's wheel and notebooks.
* drop Python 3.10, add Python 3.15.
* add physverify physics checks (``make physverify``, local only).

1.2.0 (2026-02-13)
------------------
* add robust ``interpret()`` diagnostics across Jones/Mueller for malformed and unphysical inputs.
* expand symbolic Mueller interpretation parity with 4x4 checks and zero-intensity guards.
* align numeric/symbolic Fresnel utility APIs and add Mueller Fresnel ``n_i`` support.
* delete neutral-density routines. use ``op_attenuator()``.
* add ``field_components()`` and ``stokes_components()`` constructors with symbolic variants.
* add canonical Jones alias ``ellipse_orientation()``.
* harden numeric Fresnel inputs with angle checks, index conjugation, and broadcast tests.
* normalize core function/module docstrings for API consistency and discoverability.
* broaden Jones/Mueller numeric and symbolic tests for edge cases and branch behavior.
* improve ``visualization`` Poincare robustness for unpolarized states and stable arcs.
* add Poincare normalization modes: ``normalize="s0"`` radius and ``normalize="unit"`` projection.
* return visualization plot handles from public APIs to improve composability and tests.
* make visualization styling Matplotlib-native via kwargs passthrough and label compatibility.
* expand ``tests/test_visualization.py`` for unpolarized, stability, modes, handles, and kwargs.
* fix broken animation rendering in polarization docs notebooks.
* make ``jones.interpret()`` honor the alternate sign convention.
* fix ``jones.interpret()`` phase-wrap handling for large phase differences.
* add regression tests for non-unity amplitude Jones states.
* unify ``jones.normalize()`` with optional global phase preservation.
* complete docs and polarization helper updates across notebooks/modules.
* rename ellipse helpers to ``ellipticity_angle`` across Jones/Mueller APIs.
* improve static and animated Jones field plot framing/layout for better readability.
* refactor Poincare plotting implementation into new ``pypolar.poincare`` module.
* clarify visualization ``offset`` as a phase parameter in field-drawing docstrings.
* refresh README with a quickstart and symbolic ``sym_jones`` example; add generated circular-animation asset workflow.

1.1.0 (2026-02-09)
------------------
* fix Jones ellipticity handedness branch-cut behavior for edge cases (including signed-zero sensitivity)
* extend Fresnel Jones operators to support non-unity incident refractive index ``n_i``
* make Fresnel Jones transmission consistently a pure field-amplitude operator (including total internal reflection behavior)
* fix ``mueller.stokes_elliptical()`` broadcasting for mixed scalar/array inputs
* make numerical Fresnel Mueller reflection/transmission operators consistent with Jones-to-Mueller conversion
* fix ``sym_jones`` ellipse orientation/axes handling
* fix ``sym_mueller.degree_of_polarization()`` implementation
* make symbolic Fresnel Mueller transmission and reflection physically consistent with real-valued Mueller entries
* make ``sym_mueller.op_fresnel_reflection()`` support symbolic ``m`` and ``theta`` inputs
* add missing symbolic Stokes constructors in ``sym_mueller`` (``stokes_ellipsometry``, ``stokes_elliptical``)
* align ``sym_jones`` symbolic API/docs and add symbolic conversion helpers (``jones_to_stokes``, ``jones_op_to_mueller_op``)
* expand test coverage across ``jones``, ``sym_jones``, ``mueller``, and ``sym_mueller``, including a dedicated branch-focused test file for ``jones.interpret()``
* broaden default CI/local test execution to run the full non-notebook test suite
* fix release metadata links for the PyPI workflow and project changelog URL
* update citation metadata release dates

1.0.2 (2026-01-14)
------------------
* support for jupyterlite
* remove ``requirements*.txt``, all deps in ``pyproject.toml``
* version info only in ``__init__.py``
* update readthedocs configuration
* update ``docs/conf.py``
* update github action to publish to pypi
* fix pylint warnings in ``update_citation.py``
* move ``jupyter_lite_config.json`` to pypolar folder
* normalizing code formatting with black
* update to pypi-repository

1.0.1 (2025-11-23)
------------------
* fix bug in calculation of ``t_s``
* add tests for fresnel calculations
* fix ``__version__`` so github actions work correctly

1.0.0 (2025-11-23)
------------------
* support for jupyterlite
* use ``pyproject.toml`` and ``requirements-dev.txt``
* better citation
* normalizing code formatting with black
* use venv for development consistency

0.9.3 (2023-09-18)
------------------
* fixing zenodo

0.9.2 (2023-09-18)
------------------
* automatic updating of pypi using github workflow

0.9.1 (2023-09-18)
------------------
* include test files in tarball

0.9.0 (2023-09-18)
------------------
* add citation with zenodo DOI
* add copyright to docs
* add conda support
* improve badges
* add automated github testing
* remove deprecated np.complex
* fix doc build
* add github auto testing
* lint files
* update refractive index urls in notebooks

v0.8.2 (2021-08-06)
-------------------
* do not import ``gaertner.py`` so pyserial is not a dependency

v0.8.1 (2021-08-06)
-------------------
* create pure python packages
* include wheel file
* package as python3 only
* allow degrees to be used
* add pypi badge
* remove unneeded shell commands
* remove unneeded pyserial dependency

v0.8.0 (2021-04-18)
-------------------
* documentation improvements
* automated notebook testing
* use sympy.I and sympy.pi

v0.7.0 (2020-08-09)
-------------------
* add Poincaré sphere support
* allow lists of Jones/Stokes vector to be processed
* add some basic tox tests

v0.6.0 (never released)
-----------------------
* use sphinx for documentation
* host docs on https://pypolar.readthedocs.io
* remove unneeded files from pip installation
* start using tox for testing

v0.5.1 (2019-04-03)
-------------------
* fix ``jones.intensity()`` and ``sym_jones.intensity()``

v0.5.0 (2019-04-03)
-------------------
* add symbolic routines
* add more mueller functions
* rename some stuff
* modify names for polarization ellipse
* improve readme
* split visualization into separate document

v0.3.1 (2018-04-16)
-------------------
* hopefully fix packaging
* fix phase for TIR of dielectrics

v0.3.0 (2018-04-15)
-------------------
* add basic routines for Mueller and Stokes vectors
* rename a bunch of routines
* repackage with the intent that modules will be used separately
* add Jupyter notebooks to provide basic documentation
* add basic ellipsometry support

v0.2.0 (2018-04-12)
-------------------
* add Fresnel transmission
* handle total internal reflection better

v0.1.1 (2018-04-11)
-------------------
* fix packaging error

v0.1.0 (2018-04-11)
-------------------
* initial checkin
