from pathlib import Path
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

# Tests of the 2026-12-10 distillation from the private Union 512 teacher (phase 1, not
# used by any reported result): its model code is not part of this repository.
NEEDS_UNION_TEACHER = {"test_teacher_refuses_other_checkpoints"}


def pytest_collection_modifyitems(items):
    for item in items:
        if item.name in NEEDS_UNION_TEACHER:
            item.add_marker(pytest.mark.skip(reason="needs the private Union 512 teacher (phase-1 distillation)"))
