"""pypolar: polarization analysis with Jones and Mueller calculus.

`pypolar` provides numerical and symbolic optics tools for:
- Jones vector/matrix modeling of coherent polarization states
- Mueller/Stokes modeling of partially polarized light
- Fresnel reflection/transmission operators and utility functions
- Ellipsometry calculations
- Visualization of fields, polarization ellipses, and Poincare states

The functions live in submodules, and many share names (``intensity`` exists
in `jones`, `mueller`, `sym_jones` and `sym_mueller`), so use them through
their submodule:

- numeric: `pypolar.fresnel`, `pypolar.jones`, `pypolar.mueller`, `pypolar.ellipsometry`
- symbolic: `pypolar.sym_fresnel`, `pypolar.sym_jones`, `pypolar.sym_mueller`
- plotting: `pypolar.visualization`, `pypolar.poincare`

Common usage::

    from pypolar import jones, mueller

    J = jones.field_linear(0.0)
    P = jones.op_linear_polarizer(0.0)
    S = jones.jones_to_stokes(P @ J)
    M = mueller.op_linear_polarizer(0.0)

Functions used to be re-exported at the top level as well (``pypolar.intensity``).
Those names still work in this release but issue a `FutureWarning`, and they
will be removed in the next release: each one was the version from the last
submodule that defined it, usually a symbolic one.
"""

import warnings as _warnings

from . import fresnel
from . import jones
from . import mueller
from . import ellipsometry
from . import sym_fresnel
from . import sym_jones
from . import sym_mueller
from . import visualization
from . import poincare

__version__ = "1.3.1"
__author__ = "Scott Prahl"
__email__ = "scott.prahl@oit.edu"
__copyright__ = "2020-2026, Scott Prahl"
__license__ = "MIT"
__url__ = "https://github.com/scottprahl/pypolar"

__all__ = (
    "fresnel",
    "jones",
    "mueller",
    "ellipsometry",
    "sym_fresnel",
    "sym_jones",
    "sym_mueller",
    "visualization",
    "poincare",
)

# The names that `from .X import *` used to put in this namespace, in the old import
# order: when several modules define a name the last one won, and still does until removal.
_OLD_STAR_IMPORT_ORDER = (fresnel, jones, mueller, ellipsometry, sym_fresnel, sym_jones, sym_mueller, visualization)
_DEPRECATED = {}  # name -> list of submodules that define it, in import order
for _module in _OLD_STAR_IMPORT_ORDER:
    for _name in _module.__all__:
        _DEPRECATED.setdefault(_name, []).append(_module)
del _module, _name


def __getattr__(name):
    """Return a deprecated top-level function with a FutureWarning."""
    modules = _DEPRECATED.get(name)
    if modules is None:
        raise AttributeError(f"module 'pypolar' has no attribute '{name}'")
    obj = getattr(modules[-1], name)
    if len(modules) == 1:
        use = f"pypolar.{modules[0].__name__.split('.')[-1]}.{name}"
    else:
        use = " or ".join(f"pypolar.{m.__name__.split('.')[-1]}.{name}" for m in modules)
    _warnings.warn(
        f"pypolar.{name} is deprecated and will be removed in the next release; "
        f"it is {obj.__module__}.{name}. Use {use} instead.",
        FutureWarning,
        stacklevel=2,
    )
    return obj


def __dir__():
    """List the submodules and metadata, not the deprecated names."""
    return sorted(set(globals()) - set(_DEPRECATED))
