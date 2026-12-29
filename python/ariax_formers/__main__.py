# Copyright (c) 2026 Ariax Bio, LLC. All rights reserved.
# SPDX-License-Identifier: LicenseRef-AriaxBio-SAL-1.1
"""Allow ``python -m ariax_formers`` diagnostic execution."""
from __future__ import annotations

from ariax_formers.cli import main_info

if __name__ == "__main__":
    raise SystemExit(main_info())
