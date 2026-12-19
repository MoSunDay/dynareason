"""Deterministic M2 test suite runner; run with ``python tests_versioned.py``."""

from tests_versioned_core import CORE_TESTS
from tests_versioned_runtime import RUNTIME_TESTS


def main():
    tests = CORE_TESTS + RUNTIME_TESTS
    for test in tests:
        test()
        print("PASS", test.__name__)
    print("All %d versioned fact-system tests passed." % len(tests))


if __name__ == "__main__":
    main()
