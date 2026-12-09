"""Self-tests of the case harness (reftools.cases/report/inputs, tests/cases)
on a fake report and fake references in tmp_path."""

from __future__ import annotations

import json
import os
import types
from pathlib import Path
from typing import Any

import cases
import numpy as np
import pandas as pd
import pytest
from reftools import inputs
from reftools.cases import (
    RefCase,
    check_keys,
    check_pair,
    check_slide_case,
    images_for,
    read_only,
    uncovered,
)
from reftools.compare import Policy, Tol
from reftools.report import MISSING, Report, split_key

DIR = "pkg.mod.func"
IMAGES = read_only(
    {
        "a": np.arange(12, dtype=np.uint8).reshape(2, 2, 3),
        "b": np.full((2, 2, 3), 200, np.uint8),
    }
)


def fake_report(
    tmp_path: Path, results: dict[str, Any], outputs: dict[str, Any]
) -> Report:
    """report.json with the given statuses; outputs maps key -> array (.npz)."""
    entries = {
        k: {"case": "x", "status": s, "error": "Boom: bad" if s == "error" else None,
            "reason": "why" if s == "excluded" else None}
        for k, s in results.items()
    }  # fmt: skip
    (tmp_path / "report.json").write_text(json.dumps({"meta": {}, "results": entries}))
    for key, arr in outputs.items():
        path = tmp_path / f"{key}.npz"
        path.parent.mkdir(parents=True, exist_ok=True)
        structure = json.dumps({"t": "nd", "k": "value"})
        np.savez_compressed(path, value=arr, __structure__=np.array(structure))
    return Report.load(tmp_path / "report.json")


def plus_one(images: Any, name: str | None) -> Any:
    assert name is not None
    return images[name].astype(np.float64) + 1


def ok_report(tmp_path: Path) -> Report:
    return fake_report(
        tmp_path,
        {f"{DIR}/a__v": "ok", f"{DIR}/b__v": "ok"},
        {f"{DIR}/{n}__v": plus_one(IMAGES, n) for n in ("a", "b")},
    )


# --------------------------------------------------------------------------
# RefCase


@pytest.mark.parametrize(
    ("kwargs", "text"),
    [
        ({"inputs": "all"}, "non-empty list or None"),
        ({"inputs": []}, "non-empty list or None"),
        ({"inputs": ["a", "a"]}, "duplicate"),
        ({"no_reference": {"zzz": "r"}}, "unknown inputs"),
        ({"no_reference": {"a": " "}}, "needs a reason"),
        ({"variant": "x__y"}, "bad variant"),
        ({"dir": "a/b"}, "bad reference dir"),
    ],
)
def test_refcase_validation(kwargs: dict[str, Any], text: str) -> None:
    args: dict[str, Any] = {
        "dir": DIR,
        "variant": "v",
        "inputs": ["a"],
        "call": plus_one,
    }
    with pytest.raises(ValueError, match=text):
        RefCase(**(args | kwargs))


def test_refcase_names_and_keys() -> None:
    c = RefCase(DIR, "v", ["a", "b"], plus_one)
    assert (
        c.inputs == ("a", "b") and c.names == ("a", "b") and c.key("a") == f"{DIR}/a__v"
    )
    assert RefCase(DIR, "v", None, plus_one).names == ("noinput",)
    assert c.policy == Policy()


# --------------------------------------------------------------------------
# report


def test_split_key() -> None:
    assert split_key("a.b/he_01__thr0.5_pad") == ("a.b", "he_01", "thr0.5_pad")
    with pytest.raises(ValueError, match="malformed"):
        split_key("a.b/he_01")


def test_report_dirs_and_inputs(tmp_path: Path) -> None:
    r = fake_report(
        tmp_path, {"d1/a__v": "ok", "d1/b__w": "error", "d2/noinput__v": "ok"}, {}
    )
    assert r.dirs() == {"d1", "d2"} and r.inputs_of("d1", "v") == {"a"}
    assert r.results["d1/b__w"].describe() == "error: Boom: bad"


def test_missing_message() -> None:
    assert MISSING.format(run="synthetic") == (
        "synthetic reference missing: regenerate with docs/rewrite/reference/"
        "capture.py, see its README"
    )


# --------------------------------------------------------------------------
# key sets


def test_check_keys(tmp_path: Path) -> None:
    r = ok_report(tmp_path)
    check_keys(RefCase(DIR, "v", ["a", "b"], plus_one), r)
    with pytest.raises(AssertionError, match=r"missing from report \['c'\]"):
        check_keys(RefCase(DIR, "v", ["a", "b", "c"], plus_one), r)
    with pytest.raises(AssertionError, match=r"not in case \['b'\]"):
        check_keys(RefCase(DIR, "v", ["a"], plus_one), r)


# --------------------------------------------------------------------------
# per-pair status handling


def test_ok_is_compared(tmp_path: Path) -> None:
    r = ok_report(tmp_path)
    assert (
        check_pair(RefCase(DIR, "v", ["a", "b"], plus_one), "a", r, IMAGES)
        == "compared"
    )
    wrong = RefCase(DIR, "v", ["a"], lambda im, n: plus_one(im, n) + 1e-6)
    with pytest.raises(AssertionError, match="mismatch"):
        check_pair(wrong, "a", r, IMAGES)
    loose = Policy(float64=Tol(rtol=0, atol=1e-5))
    tolerant = RefCase(DIR, "v", ["a"], wrong.call, tolerance=loose)
    assert check_pair(tolerant, "a", r, IMAGES) == "compared"


@pytest.mark.parametrize(
    "status", ["error", "excluded", "nondeterministic", "unserialisable"]
)
def test_non_ok_must_be_listed(tmp_path: Path, status: str) -> None:
    r = fake_report(tmp_path, {f"{DIR}/a__v": status}, {})

    def never(images: Any, name: str | None) -> Any:
        raise AssertionError("not called for a non-ok entry")

    with pytest.raises(AssertionError, match=f"status is '{status}.*D5"):
        check_pair(RefCase(DIR, "v", ["a"], never), "a", r, IMAGES)
    listed = RefCase(DIR, "v", ["a"], never, no_reference={"a": "old code raises"})
    assert check_pair(listed, "a", r, IMAGES).startswith(f"no reference ({status})")


def test_no_slide_cannot_be_waived(tmp_path: Path) -> None:
    r = fake_report(tmp_path, {f"{DIR}/noinput__v": "no-slide"}, {})
    c = RefCase(DIR, "v", None, plus_one, no_reference={"noinput": "no-slide"})
    with pytest.raises(AssertionError, match="register this case in SLIDE"):
        check_pair(c, "noinput", r, IMAGES)


def test_slide_case_must_be_slide_only(tmp_path: Path) -> None:
    r = fake_report(
        tmp_path,
        {
            f"{DIR}/noinput__s": "no-slide",
            f"{DIR}/noinput__n": "ok",
            f"{DIR}/a__v": "ok",
        },
        {},
    )
    check_slide_case(RefCase(DIR, "s", None, plus_one), r)
    with pytest.raises(AssertionError, match="'ok', not no-slide"):
        check_slide_case(RefCase(DIR, "n", None, plus_one), r)
    with pytest.raises(AssertionError, match="'missing', not no-slide"):
        check_slide_case(RefCase(DIR, "zz", None, plus_one), r)
    with pytest.raises(AssertionError, match="inputs=None"):
        check_slide_case(RefCase(DIR, "v", ["a"], plus_one), r)


def test_ok_listed_in_no_reference_fails(tmp_path: Path) -> None:
    r = ok_report(tmp_path)
    c = RefCase(DIR, "v", ["a"], plus_one, no_reference={"a": "stale"})
    with pytest.raises(AssertionError, match="remove it"):
        check_pair(c, "a", r, IMAGES)


def test_key_missing_from_report(tmp_path: Path) -> None:
    with pytest.raises(AssertionError, match="not in"):
        check_pair(RefCase(DIR, "v", ["c"], plus_one), "c", ok_report(tmp_path), IMAGES)


def test_noinput_gets_name_none(tmp_path: Path) -> None:
    r = fake_report(
        tmp_path, {f"{DIR}/noinput__v": "ok"}, {f"{DIR}/noinput__v": np.ones(2)}
    )
    seen = []

    def call(images: Any, name: str | None) -> Any:
        seen.append((name, sorted(images)))
        return np.ones(2)

    assert check_pair(RefCase(DIR, "v", None, call), "noinput", r, IMAGES) == "compared"
    assert seen == [(None, ["a", "b"])]


# --------------------------------------------------------------------------
# read-only inputs (D4)


def writes_input(images: Any, name: str | None) -> Any:
    assert name is not None
    img = images[name]
    img[0, 0] = 0
    return img


def test_inputs_are_read_only(tmp_path: Path) -> None:
    r = fake_report(tmp_path, {f"{DIR}/a__v": "ok"}, {})
    with pytest.raises(ValueError, match="read-only"):
        check_pair(RefCase(DIR, "v", ["a"], writes_input), "a", r, IMAGES)
    with pytest.raises(TypeError):
        IMAGES["a"] = np.zeros(1)  # type: ignore[index]


def test_writable_input_gets_fresh_copies() -> None:
    c = RefCase(DIR, "v", ["a"], writes_input, writable_input=True)
    given = images_for(c, IMAGES)
    out = c.call(given, "a")
    assert out[0, 0].tolist() == [0, 0, 0] and IMAGES["a"][0, 0].tolist() == [0, 1, 2]


def test_read_only_cannot_be_undone(tmp_path: Path) -> None:
    """A call cannot re-enable writing, so the shared inputs never change."""

    def unlock(images: Any, name: str | None) -> Any:
        assert name is not None
        images[name].setflags(write=True)
        return None

    def unlock_base(images: Any, name: str | None) -> Any:
        assert name is not None
        arr = images[name]
        target = arr.base if arr.base is not None else arr
        target.setflags(write=True)  # only ever this call's own copy
        target[...] = 7
        return None

    r = fake_report(tmp_path, {f"{DIR}/a__v": "ok"}, {f"{DIR}/a__v": np.zeros(1)})
    before = np.array(IMAGES["a"], copy=True)
    with pytest.raises(AssertionError, match="mismatch"):  # ran, then compared
        check_pair(RefCase(DIR, "v", ["a"], unlock), "a", r, IMAGES)
    with pytest.raises(AssertionError, match="mismatch"):
        check_pair(RefCase(DIR, "v", ["a"], unlock_base), "a", r, IMAGES)
    np.testing.assert_array_equal(IMAGES["a"], before)
    c = RefCase(DIR, "v", ["a"], plus_one)
    first, second = images_for(c, IMAGES), images_for(c, IMAGES)
    assert first["a"].base is None and not first["a"].flags.writeable
    assert not np.shares_memory(first["a"], second["a"])
    assert not np.shares_memory(first["a"], IMAGES["a"])


def test_read_only_copies_writable_arrays() -> None:
    src = {"x": np.zeros(3)}
    view = read_only(src)
    assert not view["x"].flags.writeable and src["x"].flags.writeable


# --------------------------------------------------------------------------
# registry and coverage


def test_registry_is_consistent() -> None:
    cases.validate(cases.SYNTHETIC + cases.SLIDE, cases.NOT_COMPARED)
    assert isinstance(cases.COVERAGE_ENFORCED, bool)


def module(**names: Any) -> types.ModuleType:
    m = types.ModuleType("cases.topic")
    vars(m).update(names)
    return m


@pytest.mark.parametrize(
    ("names", "text"),
    [
        ({}, "defines none of"),
        ({"SYNTHETIC_CASES": [RefCase(DIR, "v", ["a"], plus_one)]}, "SYNTHETIC_CASES"),
        ({"SYNTHETIC": [], "NOT_COMPARE": {"d": "infrastructure: x"}}, "NOT_COMPARE"),
        ({"SLIDE": [], "EXTRA": (RefCase(DIR, "v", None, plus_one),)}, "EXTRA"),
    ],
)
def test_misspelled_tables_fail(names: dict[str, Any], text: str) -> None:
    with pytest.raises(ValueError, match=text):
        cases.check_module(module(**names))


def test_module_helpers_allowed() -> None:
    case = RefCase(DIR, "v", ["a"], plus_one)
    cases.check_module(
        module(SYNTHETIC=[case], _HELPER=[case], F="pkg.", compare=pytest)
    )


@pytest.mark.parametrize(
    ("tables", "not_compared", "text"),
    [
        (2, {}, "registered twice"),
        (1, {DIR: "infrastructure: x"}, "and in NOT_COMPARED"),
        (0, {"d": "unused"}, "must start with"),
    ],
)
def test_registry_validation(
    tables: int, not_compared: dict[str, str], text: str
) -> None:
    table = [RefCase(DIR, "v", ["a"], plus_one)] * tables
    with pytest.raises(ValueError, match=text):
        cases.validate(table, not_compared)


def test_registry_accepts_reason_kinds() -> None:
    cases.validate(
        [RefCase(DIR, "v", ["a"], plus_one), RefCase(DIR, "w", ["a"], plus_one)],
        {f"d{i}": f"{k}: why" for i, k in enumerate(cases.REASON_KINDS)},
    )


def test_uncovered_is_per_variant(tmp_path: Path) -> None:
    keys = ["d1/a__v", "d1/b__v", "d1/a__w", "d2/a__v", "d2/a__w", "d3/noinput__v"]
    r = fake_report(tmp_path, dict.fromkeys(keys, "ok"), {})
    table = [RefCase("d1", "v", ["a", "b"], plus_one)]
    assert uncovered(r, table, {"d2"}) == ["d1 [w]", "d3 [v]"]
    table.append(RefCase("d1", "w", ["a"], plus_one))
    assert uncovered(r, table, {"d2", "d3"}) == []


# --------------------------------------------------------------------------
# recipe helpers (manifest_util / manifest_filter / manifest_norm)


def test_masks_and_gray() -> None:
    img = np.array([[[199, 199, 202], [201, 200, 200]]], np.uint8)  # means 200, 200.33
    assert gray_mask_eq(img, [[False, False]])
    assert inputs.gray_mask(np.array([[199, 200]], np.uint8)).tolist() == [
        [True, False]
    ]
    img2 = np.array([[[0, 0, 1], [0, 1, 1]]], np.uint8)  # means 0.33, 0.67
    assert (
        inputs.gray_u8(img2).tolist() == [[0, 1]]
        and inputs.gray_u8(img2).dtype == np.uint8
    )
    roi = inputs.roi_left_half(np.zeros((2, 5, 3), np.uint8))
    assert roi.dtype == np.uint8 and roi.tolist() == [[255, 255, 0, 0, 0]] * 2
    assert np.allclose(np.linalg.norm(inputs.RUIFROK_HE, axis=1), 1)


def gray_mask_eq(img: np.ndarray, expected: list[list[bool]]) -> bool:
    m = inputs.gray_mask(img)
    return m.dtype == bool and m.tolist() == expected


def test_restrict() -> None:
    assert inputs.restrict(inputs.VAHADANE_EXCLUDED, inputs.NORM) == {
        "white": inputs.VAHADANE_EXCLUDED["white"]
    }
    reasons = inputs.restrict(inputs.VAHADANE_EXCLUDED, inputs.NORM)
    RefCase(DIR, "v", inputs.NORM, plus_one, no_reference=reasons)


def test_input_lists() -> None:
    assert list(inputs.ALL) == sorted(inputs.ALL) and len(inputs.ALL) == 16
    assert list(inputs.HEAVY) == sorted(inputs.HEAVY) and len(inputs.HEAVY) == 10
    assert set(inputs.HEAVY) | set(inputs.NORM) | set(inputs.HE) <= set(inputs.ALL)
    assert inputs.FIT_IMAGE not in inputs.NORM


def test_load_images_read_only(tmp_path: Path) -> None:
    from PIL import Image

    Image.fromarray(np.zeros((3, 4, 3), np.uint8)).save(tmp_path / "x.png")
    images = inputs.load_images(tmp_path)
    assert list(images) == ["x"] and images["x"].shape == (3, 4, 3)
    assert not images["x"].flags.writeable


def test_slide_path(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv(inputs.SLIDE_ENV, raising=False)
    with pytest.raises(RuntimeError, match="not set"):
        inputs.slide_path()
    monkeypatch.setenv(inputs.SLIDE_ENV, "s.svs")
    assert inputs.slide_path() == "s.svs"


def test_file_fixtures() -> None:
    cwd = os.getcwd()
    with inputs.tempdir() as d:
        assert d == "." and os.getcwd() != cwd
        tile = inputs.tile_fixture(d)
        core = inputs.core_fixture("c")
        stain = inputs.write_stain_csv(d, "macenko", "slide")
        cell = inputs.write_cell_json(d, 150.5, 250)
        png = inputs.write_png(d, np.zeros((2, 2), np.uint8))
        assert inputs.listing("c") == [
            "core/cells_info.csv",
            "core/ds_4.0/a/b/img.png",
            "core/tissue_coordinates.csv",
        ]
        assert tile == "./core/ds_4.0/a/tiles/tile_3 (x=100,y=200,w=400,h=400,).png"
        assert core == "c/core/ds_4.0/a/b/img.png" and png == "./image.png"
        cells = pd.read_csv("core/ds_4.0/a/tile_cells_csv/cells_info_tile_3.csv")
        assert list(cells.columns) == inputs.CELL_COLS and len(cells) == 5
        assert (
            cells["nucleus_roi_x"][0]
            == "[172.0,168.5,160.0,151.5,148.0,151.5,160.0,168.5]"
        )
        s = pd.read_csv(stain)
        assert (
            list(s["slide"]) == ["other", "slide_1"] and list(s.columns)[-1] == "slide"
        )
        assert s["saturation_vector_0"].tolist() == [0.6, 1.2]
        assert json.loads(Path(cell).read_text())["nucleusCentroid"] == {
            "x": 150.5,
            "y": 250,
        }
    assert os.getcwd() == cwd
