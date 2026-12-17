"""Executable contracts for overlapping boxes in the shared bird editor."""

from __future__ import annotations

import json
import shutil
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
MODULE = ROOT / "assets/js/bird_editor.js"


def _run(expression: str) -> object:
    node = shutil.which("node")
    if node is None:
        pytest.skip("Node.js is unavailable")
    script = (
        f"const editor = require({json.dumps(str(MODULE))});"
        f"console.log(JSON.stringify({expression}));"
    )
    result = subprocess.run(
        [node, "-e", script], check=True, capture_output=True, text=True
    )
    return json.loads(result.stdout)


def _item(key: str, w: float, h: float) -> dict:
    return {"objectKey": key, "bbox": {"x": 0.1, "y": 0.1, "w": w, "h": h}}


def test_a_box_inside_another_stacks_above_it() -> None:
    items = [_item("inner", 0.1, 0.1), _item("outer", 0.4, 0.5)]

    ranks = _run(f"editor.bodyStackRanks({json.dumps(items)})")

    assert ranks == {"outer": 1, "inner": 2}


def test_equal_boxes_keep_their_listed_order() -> None:
    items = [_item("first", 0.2, 0.2), _item("second", 0.2, 0.2)]

    ranks = _run(f"editor.bodyStackRanks({json.dumps(items)})")

    assert ranks == {"first": 1, "second": 2}


def _rect(left: float, top: float, right: float, bottom: float) -> dict:
    return {"left": left, "top": top, "right": right, "bottom": bottom}


def test_verdict_sits_in_the_bottom_right_corner_by_default() -> None:
    spot = _run(
        "editor.verdictPlacement("
        + json.dumps(_rect(100, 100, 300, 250))
        + ","
        + json.dumps(_rect(0, 0, 800, 600))
        + ", 28, [])"
    )

    assert spot == _rect(272, 222, 300, 250)


def test_verdict_stays_inside_the_viewer_when_zoom_cuts_the_box() -> None:
    """Focus zoom can push a box corner below the visible image."""
    spot = _run(
        "editor.verdictPlacement("
        + json.dumps(_rect(100, 400, 300, 900))
        + ","
        + json.dumps(_rect(0, 0, 800, 600))
        + ", 28, [])"
    )

    assert spot == _rect(272, 572, 300, 600)


def test_verdict_moves_to_a_free_corner_when_another_covers_it() -> None:
    """Nested boxes sharing a corner must not stack their buttons."""
    taken = _rect(272, 222, 300, 250)
    spot = _run(
        "editor.verdictPlacement("
        + json.dumps(_rect(100, 100, 300, 250))
        + ","
        + json.dumps(_rect(0, 0, 800, 600))
        + ", 28, "
        + json.dumps([taken])
        + ")"
    )

    assert spot == _rect(272, 100, 300, 128)


def test_a_box_outside_the_viewer_gets_no_verdict_position() -> None:
    spot = _run(
        "editor.verdictPlacement("
        + json.dumps(_rect(900, 100, 1000, 200))
        + ","
        + json.dumps(_rect(0, 0, 800, 600))
        + ", 28, [])"
    )

    assert spot is None


def test_selection_no_longer_lifts_a_whole_box_over_others() -> None:
    """A selected box used to cover the controls of every box inside it."""
    css = (ROOT / "assets/design-system.css").read_text(encoding="utf-8")
    selected = css.split(".wm-bird-editor__box.is-selected {", 1)[1].split("}", 1)[0]

    assert "z-index" not in selected


def test_a_crowded_small_box_puts_its_verdict_just_outside() -> None:
    """On a phone a tiny box can have every inner corner taken."""
    box = _rect(100, 100, 140, 140)
    taken = [_rect(100, 100, 140, 140)]  # e.g. another bird's label over the box
    spot = _run(
        "editor.verdictPlacement("
        + json.dumps(box)
        + ","
        + json.dumps(_rect(0, 0, 375, 600))
        + ", 28, "
        + json.dumps(taken)
        + ")"
    )

    assert spot == _rect(143, 112, 171, 140)


def test_with_no_free_spot_the_verdict_takes_the_least_covered_one() -> None:
    box = _rect(100, 100, 140, 140)
    # Everything around the box is taken except a thin sliver at its top.
    taken = [_rect(60, 112, 200, 200), _rect(60, 60, 200, 99)]
    spot = _run(
        "editor.verdictPlacement("
        + json.dumps(box)
        + ","
        + json.dumps(_rect(0, 0, 375, 600))
        + ", 28, "
        + json.dumps(taken)
        + ")"
    )

    assert spot == _rect(112, 100, 140, 128)
