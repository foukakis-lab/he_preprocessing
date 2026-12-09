"""Self-tests for tests/reftools on hand-built .npz files, plus smoke-loads of
the local references (skipped when they are absent)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from PIL import Image
from reftools import compare, measure, npz
from reftools.compare import EXACT, Policy, assert_same

REFERENCE = Path(__file__).parent / "reference"


def write(path: Path, structure: dict[str, Any], **arrays: Any) -> Path:
    """Tiny writer: a structure node plus its arrays, laid out like capture."""
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, **arrays, __structure__=np.array(json.dumps(structure)))
    return path


# --------------------------------------------------------------------------
# reader


def test_load_nested_structure(tmp_path: Path) -> None:
    structure = {
        "t": "tuple",
        "items": [
            {"t": "nd", "k": "0"},
            {"t": "npscalar", "k": "1"},
            {"t": "py", "type": "bool", "k": "2"},
            {"t": "py", "type": "int", "k": "3"},
            {"t": "py", "type": "float", "k": "4"},
            {"t": "py", "type": "complex", "k": "5"},
            {"t": "str", "v": "hello"},
            {"t": "none"},
            {"t": "masked"},
            {"t": "list", "items": [{"t": "nd", "k": "9.0"}]},
            {
                "t": "dict",
                "items": [
                    {"key": "a", "v": {"t": "str", "v": "x"}},
                    {"key": 7, "v": {"t": "nd", "k": "10.7"}},
                ],
            },
        ],
    }
    arrays = {
        "0": np.arange(6, dtype=np.int16).reshape(2, 3),
        "1": np.float32(1.5),
        "2": np.array(True),
        "3": np.array(42),
        "4": np.array(0.25),
        "5": np.array(1 + 2j),
        "9.0": np.zeros(3, np.uint8),
        "10.7": np.ones(2, bool),
    }
    obj = npz.load(write(tmp_path / "x.npz", structure, **arrays))
    assert type(obj) is tuple and len(obj) == 11
    assert obj[0].dtype == np.int16 and obj[0].shape == (2, 3)
    assert type(obj[1]) is np.float32 and obj[1] == 1.5
    assert obj[2] is True
    assert type(obj[3]) is int and obj[3] == 42
    assert type(obj[4]) is float and obj[4] == 0.25
    assert type(obj[5]) is complex and obj[5] == 1 + 2j
    assert obj[6] == "hello" and obj[7] is None and obj[8] is np.ma.masked
    assert type(obj[9]) is list and obj[9][0].dtype == np.uint8
    assert list(obj[10]) == ["a", 7] and obj[10]["a"] == "x"
    assert obj[10][7].dtype == bool


def test_load_bare_array(tmp_path: Path) -> None:
    obj = npz.load(
        write(tmp_path / "x.npz", {"t": "nd", "k": "value"}, value=np.eye(2))
    )
    np.testing.assert_array_equal(obj, np.eye(2))


def test_load_pil_with_palette(tmp_path: Path) -> None:
    palette = np.arange(768, dtype=np.int64) % 256
    structure = {"t": "pil", "mode": "P", "k": "value", "palette": "__palette__"}
    obj = npz.load(
        write(
            tmp_path / "x.npz",
            structure,
            value=np.array([[0, 1], [2, 3]], np.uint8),
            __palette__=palette.astype(np.uint8),
        )
    )
    assert isinstance(obj, Image.Image) and obj.mode == "P" and obj.size == (2, 2)
    assert obj.getpalette() == palette.tolist()
    rgb = npz.load(
        write(
            tmp_path / "y.npz",
            {"t": "pil", "mode": "RGB", "k": "value"},
            value=np.zeros((2, 3, 3), np.uint8),
        )
    )
    assert rgb.mode == "RGB" and rgb.size == (3, 2)


def test_load_masked_array_ignores_fill(tmp_path: Path) -> None:
    structure = {
        "t": "ma",
        "k": "value",
        "mask": "value.__mask__",
        "fill": "value.__fill__",
    }
    data = np.array([1, 2, 3], np.uint8)
    mask = np.array([False, True, False])
    obj = npz.load(
        write(
            tmp_path / "x.npz",
            structure,
            value=data,
            **{"value.__mask__": mask, "value.__fill__": np.array(63)},
        )
    )
    assert isinstance(obj, np.ma.MaskedArray)
    np.testing.assert_array_equal(obj.data, data)
    np.testing.assert_array_equal(np.ma.getmaskarray(obj), mask)
    assert obj.fill_value != 63  # the stored fill value is not restored


def test_load_refuses_pickles(tmp_path: Path) -> None:
    path = tmp_path / "x.npz"
    np.savez(
        path,
        value=np.array([{"a": 1}], dtype=object),
        __structure__=np.array('{"t": "nd", "k": "value"}'),
    )
    with pytest.raises(ValueError, match="allow_pickle"):
        npz.load(path)


def test_load_unknown_node(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="unknown node type"):
        npz.load(write(tmp_path / "x.npz", {"t": "weird"}))


# --------------------------------------------------------------------------
# comparison


def test_identical_objects_pass() -> None:
    obj = (
        np.arange(4.0),
        np.float32(2),
        [1, True, 0.5, 1j, "s", None],
        {"a": np.ma.MaskedArray([1, 2], mask=[False, True]), 3: np.ma.masked},
        Image.new("RGB", (2, 2)),
    )
    assert_same(obj, obj, EXACT)


@pytest.mark.parametrize(
    "new,ref,text",
    [
        ((1, 2), [1, 2], "type tuple != list"),
        ([1], [1, 2], "length 1 != 2"),
        ({"a": 1}, {"a": 1, 2: 1}, "missing ['2'], extra []"),
        (np.zeros(2, np.float32), np.zeros(2), "dtype float32 != float64"),
        (np.zeros(3), np.zeros(2), "shape (3,) != (2,)"),
        (np.float64(1), 1.0, "type float64 != float"),
        (1, True, "type int != bool"),
        ("a", "b", "'a' != 'b'"),
        (0, None, "0 != None"),
        (np.zeros(2), np.ma.MaskedArray(np.zeros(2)), "type ndarray != MaskedArray"),
        (np.ma.MaskedArray(np.zeros(2)), np.zeros(2), "type MaskedArray != ndarray"),
        (Image.new("L", (2, 2)), Image.new("RGB", (2, 2)), "PIL mode L != RGB"),
    ],
)
def test_structure_is_exact(new: Any, ref: Any, text: str) -> None:
    with pytest.raises(AssertionError) as err:
        assert_same(new, ref)
    assert text in str(err.value)


def test_masked_array_compares_mask_and_data_not_fill() -> None:
    a = np.ma.MaskedArray([1, 2, 3], mask=[False, True, False], fill_value=5)
    assert_same(
        a, np.ma.MaskedArray([1, 2, 3], mask=[False, True, False], fill_value=7)
    )
    with pytest.raises(AssertionError, match=r"root\.mask"):
        assert_same(a, np.ma.MaskedArray([1, 2, 3], mask=[False, False, False]))
    with pytest.raises(AssertionError, match=r"root\.data"):
        assert_same(a, np.ma.MaskedArray([1, 9, 3], mask=[False, True, False]))


def test_integers_are_exact_and_report_numbers() -> None:
    ref = np.zeros(1000, np.int64)
    new = ref.copy()
    new[:3] = [-4, 1, 2]
    with pytest.raises(AssertionError) as err:
        assert_same({"x": [new]}, {"x": [ref]})
    assert "root['x'][0]: max abs diff 4, 0.3 % differing (3/1000)" in str(err.value)


def test_float_tolerances() -> None:
    ref64 = np.array([1.0, 0.0, np.nan, np.inf])
    assert_same(ref64 * (1 + 5e-8), ref64)
    assert_same(ref64 + np.array([0, 5e-11, 0, 0]), ref64)
    with pytest.raises(AssertionError, match="max abs diff 2e-07"):
        assert_same(ref64 + np.array([2e-7, 0, 0, 0]), ref64)
    with pytest.raises(AssertionError):
        assert_same(ref64 * (1 + 5e-8), ref64, EXACT)
    with pytest.raises(AssertionError, match="max abs diff inf"):
        assert_same(np.array([1.0, 0.0, 1.0, np.inf]), ref64)
    ref32 = np.array([1.0, 0.0], np.float32)
    assert_same(ref32 * np.float32(1 + 5e-6), ref32)
    assert_same(np.float32(5e-7), np.float32(0))
    with pytest.raises(AssertionError):
        assert_same(np.float32(5e-6), np.float32(0))
    assert_same(1.0 + 5e-8, 1.0)
    with pytest.raises(AssertionError):
        assert_same(1.0 + 5e-6, 1.0)


def test_uint8_off_by_one_rule() -> None:
    ref = np.full((100, 100), 10, np.uint8)
    new = ref.copy()
    new.flat[:10] = 11  # 0.1 %
    with pytest.raises(
        AssertionError, match=r"max abs diff 1, 0\.1 % differing \(10/10000\)"
    ):
        assert_same(new, ref)
    rule = Policy(uint8_off_by_one=compare.Q3_UINT8_SHARE)
    assert_same(new, ref, rule)
    assert_same(Image.fromarray(new), Image.fromarray(ref), rule)
    new.flat[10] = 9  # 11 elements: over the share
    with pytest.raises(AssertionError):
        assert_same(new, ref, rule)
    new = ref.copy()
    new.flat[0] = 12  # off by 2
    with pytest.raises(AssertionError, match="max abs diff 2"):
        assert_same(new, ref, rule)
    with pytest.raises(AssertionError):  # the rule is for uint8 only
        assert_same(
            ref.astype(np.int64) + 1, ref.astype(np.int64), Policy(uint8_off_by_one=1.0)
        )
    with pytest.raises(ValueError):
        Policy(uint8_off_by_one=2)


def test_failure_lists_every_bad_leaf() -> None:
    with pytest.raises(AssertionError) as err:
        assert_same([1, 2, "a"], [1, 3, "b"])
    assert "2 mismatch(es)" in str(err.value)
    assert "root[1]" in str(err.value) and "root[2]" in str(err.value)


# --------------------------------------------------------------------------
# measure


def test_measure_prints_numbers_without_failing(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    node = {"t": "nd", "k": "value"}
    ref = np.zeros(4)
    for variant, new in [("default", ref), ("x", ref + [0, 0, 0, 1]), ("y", ref)]:
        write(tmp_path / "ref" / "case" / f"in__{variant}.npz", node, value=ref)
        write(tmp_path / "new" / "case" / f"in__{variant}.npz", node, value=new)
    write(tmp_path / "new" / "case" / "in__z.npz", node, value=ref)  # no reference
    write(tmp_path / "new" / "case" / "in__w.npz", node, value=np.zeros(3, np.int64))
    write(tmp_path / "ref" / "case" / "in__w.npz", node, value=ref)

    assert measure.main([str(tmp_path / "new"), "--ref", str(tmp_path / "ref")]) == 0
    out = capsys.readouterr().out
    assert "case/in__default: max abs diff 0, 0 % differing (0/4), within policy" in out
    assert "case/in__x: max abs diff 1, 25 % differing (1/4), OUTSIDE policy" in out
    assert "case/in__z: no reference file" in out
    assert (
        "case/in__w: max abs diff 0, 0 % differing (0/0), OUTSIDE policy; "
        "root: dtype int64 != float64" in out
    )
    assert "5 file(s) measured" in out

    assert (
        measure.main(
            [str(tmp_path / "new" / "case"), "x", "--ref", str(tmp_path / "ref")]
        )
        == 0
    )
    out = capsys.readouterr().out
    assert "case/in__x: max abs diff 1" in out and "1 file(s) measured" in out


# --------------------------------------------------------------------------
# smoke-load the local references


@pytest.mark.parametrize("run", ["synthetic", "slide"])
def test_smoke_load_references(run: str) -> None:
    outputs = REFERENCE / run / "outputs"
    if not outputs.is_dir():
        pytest.skip(
            f"{run} reference missing: regenerate with "
            "docs/rewrite/reference/capture.py, see its README"
        )
    files = sorted(outputs.rglob("*.npz"))
    for path in files:
        obj = npz.load(path)
        assert_same(obj, obj, EXACT)
    report = json.loads((outputs / "report.json").read_text())
    n_ok = sum(r["status"] == "ok" for r in report["results"].values())
    print(
        f"{run}: smoke-loaded {len(files)} .npz files "
        f"({n_ok} ok entries in report.json)"
    )
    assert len(files) == n_ok > 0
