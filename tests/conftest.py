"""Shared pytest setup: cap this process's GPU memory (the server GPU is shared with other services).

The cap defaults to 8 GB and can be changed with STATETRACE_TEST_GPU_GB.
"""
import os

import pytest
import torch


@pytest.fixture(scope="session", autouse=True)
def _gpu_memory_cap():
    if torch.cuda.is_available():
        gb = float(os.environ.get("STATETRACE_TEST_GPU_GB", "8"))
        total_gb = torch.cuda.get_device_properties(0).total_memory / 2**30
        torch.cuda.set_per_process_memory_fraction(min(1.0, gb / total_gb))
    yield
