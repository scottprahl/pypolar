"""Pytest configuration for the pypolar test suite.

The physverify checks in ``verify_*.py`` are for local runs only.  They are
collected by the physverify pytest plugin (installed with the ``dev`` extra);
on CI (GitHub Actions sets ``CI=true``) they are never collected, even if
physverify happens to be installed there.
"""

import os

collect_ignore_glob = ["verify_*.py"] if os.environ.get("CI") else []
