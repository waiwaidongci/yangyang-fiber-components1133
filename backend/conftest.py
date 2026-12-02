"""Pytest bootstrap for the backend package.

Running ``pytest`` from ``backend/`` with the console script does not put the
current directory on ``sys.path``; this conftest (the top-level one) does.

The defaults point at the loopback ports used by the local verification stack
and by the compose port mappings; real environments override them via the
environment.  Integration tests skip themselves when the services are absent.
"""
import os
import sys
from pathlib import Path

BACKEND_DIR = Path(__file__).resolve().parent
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

os.environ.setdefault(
    "DATABASE_URL", "postgresql://lab:local-lab-only@127.0.0.1:17735/lab",
)
os.environ.setdefault("REDIS_URL", "redis://127.0.0.1:6379/0")
os.environ.setdefault("JWT_SECRET", "test-secret-" + "a" * 48)
