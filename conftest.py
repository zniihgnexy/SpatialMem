"""pytest configuration: keep test runs free of side effects.

Importing ``spatialmem.paths`` normally creates the output folders under the
work directory and reads a developer's ``.env``; neither belongs in a test run.
"""
import os

os.environ.setdefault("SPATIALMEM_NO_MKDIR", "1")
os.environ.setdefault("SPATIALMEM_NO_DOTENV", "1")
