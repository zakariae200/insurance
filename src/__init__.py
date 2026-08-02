"""Package initialisation - loads .env before anything reads its configuration.

This has to happen here rather than in api.py. Several modules resolve settings at
import time - REVIEW_THRESHOLD and WEAK_AUC in pipeline, LLM_MODEL in explain - so a
load that ran after those imports would be too late: the defaults would already be
baked in, and the file would appear to do nothing.

Deliberately hand-rolled rather than pulling in python-dotenv. It is a dozen lines, it
keeps the container image smaller, and the container never uses a .env anyway: ECS and
Lambda inject real environment variables, so this becomes a no-op there.

Real environment variables always win (`setdefault`), which is what makes
`REVIEW_THRESHOLD=0.1 python -m uvicorn ...` behave the way anyone would expect.
"""

from __future__ import annotations

import os
from pathlib import Path


def load_env_file(path: Path) -> None:
    """Read KEY=value lines into the environment, without overwriting what is set."""
    if not path.exists():
        return

    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        os.environ.setdefault(key.strip(), value.strip().strip('"').strip("'"))


load_env_file(Path(__file__).resolve().parent.parent / ".env")
