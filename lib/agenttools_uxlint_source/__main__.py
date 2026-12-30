"""``python -m agenttools_uxlint_source``: run the ``uxlint`` command line."""

import sys

from .cli import main

if __name__ == "__main__":
    sys.exit(main())
