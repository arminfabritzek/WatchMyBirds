"""Freed picture and model memory must go back to the system."""

import subprocess
import sys
from pathlib import Path

import pytest

from utils import process_memory

# In its own process: the setting holds for the whole process and cannot be undone.
FREED = """
import resource
import numpy as np
from utils import process_memory

def resident_mb():
    with open("/proc/self/statm") as f:
        return int(f.read().split()[1]) * resource.getpagesize() / 1024 / 1024

if {fixed}:
    assert process_memory.return_large_buffers()
np.ones(24 * 1024 * 1024, np.uint8)  # one large picture raises glibc's own limit
start = resident_mb()
weights = [np.ones(4 * 1024 * 1024, np.uint8) for _ in range(50)]
last = np.ones(8 * 1024 * 1024 // 10, np.uint8)  # stays, and holds the heap open
del weights
print(resident_mb() - start)
"""


def _left_after_freeing(*, fixed: bool = False) -> float:
    run = subprocess.run(
        [sys.executable, "-c", FREED.format(fixed=fixed)],
        cwd=Path(__file__).parents[1],
        capture_output=True,
        text=True,
        check=True,
    )
    return float(run.stdout)


@pytest.mark.skipif(process_memory._glibc() is None, reason="needs glibc")
def test_freed_buffers_leave_the_process() -> None:
    assert _left_after_freeing() > 150, "glibc no longer keeps them: drop the module"
    assert _left_after_freeing(fixed=True) < 20


def test_other_systems_are_left_alone(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(process_memory.sys, "platform", "darwin")
    assert process_memory.return_large_buffers() is False


def test_app_sets_it_before_anything_else(monkeypatch: pytest.MonkeyPatch) -> None:
    import main

    class Reached(Exception):
        pass

    def reached() -> None:
        raise Reached

    monkeypatch.setattr(main, "return_large_buffers", reached)
    monkeypatch.setattr(main, "get_config", lambda: pytest.fail("too late"))
    with pytest.raises(Reached):
        main._create_runtime()
