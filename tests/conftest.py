"""Shared by the tests: the fake nvidia-smi they point gpuqd at."""
from pathlib import Path

FAKE_NVSMI = Path(__file__).resolve().parent / "fake_nvidia_smi.py"
