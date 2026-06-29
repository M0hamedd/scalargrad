"""pytest configuration.

Placing this file at the project root puts the root on ``sys.path`` so the flat
modules (``engine``, ``nn``, ``optim``) import cleanly from ``tests/`` regardless
of the directory pytest is invoked from.
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
