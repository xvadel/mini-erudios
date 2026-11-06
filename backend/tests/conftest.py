"""
backend/tests/conftest.py

Shared fixtures and environment setup for all tests.

FAST_HASHER=1 is set here to replace the production Argon2id parameters
(time_cost=3, memory_cost=65536, parallelism=4) with fast test parameters
(time_cost=1, memory_cost=8, parallelism=1).

PRODUCTION PARAMETERS ARE NEVER CHANGED. The env switch only affects
test execution so test suite runs in seconds instead of minutes.
The test `test_production_hasher_parameters` in test_web.py verifies
that FAST_HASHER unset produces the strong parameters.
"""

import os

SEED = 42

# ---------------------------------------------------------------------------
# Fast hasher for tests: inject BEFORE any module imports that touch auth.py
# ---------------------------------------------------------------------------


def pytest_configure(config):  # noqa: ARG001
    """Set FAST_HASHER before any test module is imported."""
    os.environ["FAST_HASHER"] = "1"
