"""Self-tests of the real-slide comparison on a fake folder built in tmp_path
from synthetic arrays (never a real folder)."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from PIL import Image
from reftools import inputs, npz, real
from reftools.cases import RefCase, images_for

HERE = Path(__file__).resolve().parent
DIR = "pkg.mod.func"
SECRET = "secret_slide_name"
TILES = ("t0001", "t0002", "t0003")


def tile_array(i: int) -> np.ndarray:
    return np.full((4, 4, 3), 10 * (i + 1), np.uint8)


def add(x: np.ndarray) -> np.ndarray:
    return x + np.uint8(1)


def build(
    tmp_path: Path, statuses: dict[str, str] | None = None, off: tuple[str, ...] = ()
) -> Path:
    """Two batches; output of ``add`` on each tile; tiles in ``off`` stored wrong."""
    root = tmp_path / SECRET
    (root / "tiles").mkdir(parents=True)
    (root / "provenance.csv").mkdir()  # opening it as a file would raise
    for i, t in enumerate(TILES):
        Image.fromarray(tile_array(i)).save(root / "tiles" / f"{t}.png")
    for batch, group in (("batch_001", TILES[:2]), ("batch_002", TILES[2:])):
        results = {}
        for t in group:
            status = (statuses or {}).get(t, "ok")
            for variant in ("default", "other"):
                key = f"{DIR}/{t}__{variant}"
                results[key] = {
                    "case": DIR,
                    "status": status,
                    "error": f"{SECRET} boom",
                }
                if status == "ok":
                    out = add(tile_array(TILES.index(t))) + (t in off)
                    npz.save(
                        out.astype(np.uint8), root / "outputs" / batch / f"{key}.npz"
                    )
        (root / "outputs" / batch).mkdir(parents=True, exist_ok=True)
        (root / "outputs" / batch / "report.json").write_text(
            json.dumps({"meta": {}, "results": results})
        )
    return root


def zero(im: Any, name: str | None) -> Any:
    return 0


def case(
    call: Any = None, names: Any = inputs.HEAVY, variant: str = "default"
) -> RefCase:
    return RefCase(DIR, variant, names, call or (lambda im, name: add(im[name])))


def test_every_tile_pass_and_failing_ids(tmp_path: Path) -> None:
    folder = real.Folder(build(tmp_path, off=("t0003",)))
    row = real.run_case(case(), folder)
    assert (row.n_pass, row.failing, row.max_abs) == (2, ["t0003"], 1.0)


@pytest.mark.parametrize(
    ("directory", "variant", "max_accepted"),
    [
        ("get_concentrations", "ruifrok", True),
        ("get_concentrations", "ruifrok_lamda0.1", True),
        ("get_concentrations", "other", False),
        (DIR, "ruifrok", False),
    ],
)
def test_s35_tolerance_is_scoped_to_two_real_rows(
    tmp_path: Path, directory: str, variant: str, max_accepted: bool
) -> None:
    tiles = tmp_path / "tiles"
    tiles.mkdir()
    Image.fromarray(tile_array(0)).save(tiles / "t0001.png")
    batch = tmp_path / "outputs" / "batch_001"
    key = f"{directory}/t0001__{variant}"
    npz.save(np.zeros((16, 2)), batch / f"{key}.npz")
    (batch / "report.json").write_text(
        json.dumps({"meta": {}, "results": {key: {"case": directory, "status": "ok"}}})
    )
    folder = real.Folder(tmp_path)
    ref_case = RefCase(
        directory, variant, inputs.HEAVY, lambda im, n: np.full((16, 2), 6.4e-10)
    )

    row = real.run_case(ref_case, folder)
    assert row.ok is max_accepted
    assert row.max_abs == 6.4e-10
    larger = replace(ref_case, call=lambda im, n: np.full((16, 2), 6.5e-10))
    row = real.run_case(larger, folder)
    assert row.failing == ["t0001"]
    assert row.max_abs == 6.5e-10


def test_compares_projected_capture_records(tmp_path: Path) -> None:
    root = build(tmp_path, off=("t0003",))
    for path in (root / "outputs").glob("batch_*/*/*__default.npz"):
        npz.save((npz.load(path), {"retired": True}), path)
    projected_case = replace(case(), project_expected=lambda captured: captured[0])

    row = real.run_case(projected_case, real.Folder(root))

    assert (row.n_pass, row.failing, row.max_abs) == (2, ["t0003"], 1.0)


def test_non_ok_status_is_not_counted(tmp_path: Path) -> None:
    folder = real.Folder(build(tmp_path, statuses={"t0002": "error"}))
    row = real.run_case(case(), folder)
    assert (row.n_pass, row.n_fail, row.notes) == (2, 0, ["1 no ref (error)"])
    assert row.ok


def test_fit_case_runs_on_first_tile_only(tmp_path: Path) -> None:
    folder = real.Folder(build(tmp_path))
    seen = []

    def call(im: Any, name: str) -> Any:
        seen.append(name)
        return add(im["he_01"])

    row = real.run_case(case(call, names=("he_01",)), folder)
    assert (row.n_pass, row.n_fail, seen) == (1, 0, ["he_01"])


def test_every_case_sees_fit_tile_as_he_01(tmp_path: Path) -> None:
    folder = real.Folder(build(tmp_path))

    # output = tile + fit tile value: only fits if he_01 is t0001, name is the tile id
    def call(im: Any, name: str) -> Any:
        return add(im[name]) + 0 * im["he_01"]

    row = real.run_case(case(call, names=inputs.NORM), folder)
    assert row.n_pass == 3
    assert real.run_case(case(lambda im, n: add(im["he_01"])), folder).n_fail == 2


@pytest.mark.parametrize(
    ("c", "reason"),
    [
        (RefCase(DIR, "default", None, lambda im, n: 0), "noinput case"),
        (RefCase(DIR, "default", ("white",), lambda im, n: 0), "other fixed"),
        (RefCase(DIR, "default", ("he_01", "white"), lambda im, n: 0), "other fixed"),
        (RefCase("build_stack", "default", inputs.HEAVY, zero), "hard-coded"),
        (
            RefCase("singleprocess_apply_function", "filters", inputs.HEAVY, zero),
            "hard-coded",
        ),
    ],
)  # fmt: skip
def test_not_compared(c: RefCase, reason: str, tmp_path: Path) -> None:
    assert real.tile_mode(c) is None
    row = real.run_case(c, real.Folder(build(tmp_path)))
    assert row.skipped and row.ok and row.n_pass == row.n_fail == 0
    assert row.notes[0].startswith("not compared: ") and reason in row.notes[0]


def test_slide_case_gets_a_row_with_reason(tmp_path: Path) -> None:
    c = RefCase(DIR, "default", None, lambda im, n: 0)
    row = real.run_case(c, real.Folder(build(tmp_path)), "slide case")
    assert row.notes == ["not compared: slide case"]


def test_missing_from_reports_fails(tmp_path: Path) -> None:
    folder = real.Folder(build(tmp_path))
    row = real.run_case(case(variant="absent"), folder)
    assert (row.n_pass, row.failing) == (0, ["t0001", "t0002", "t0003"])
    assert not row.ok and "3 missing from reports" in row.notes


def test_all_non_ok_is_neutral(tmp_path: Path) -> None:
    statuses = {t: "nondeterministic" for t in TILES}
    row = real.run_case(case(), real.Folder(build(tmp_path, statuses=statuses)))
    assert row.neutral and row.ok and (row.n_pass, row.n_fail) == (0, 0)
    assert row.notes == ["0 compared: all old refs nondeterministic"]
    assert "0 compared" in real.table([row])[1]


def test_mixed_non_ok_is_neutral_with_counts(tmp_path: Path) -> None:
    statuses = {"t0001": "error", "t0002": "error", "t0003": "excluded"}
    row = real.run_case(case(), real.Folder(build(tmp_path, statuses=statuses)))
    assert row.neutral and row.notes == ["0 compared: old refs error 2, excluded 1"]


def test_non_ok_plus_missing_fails(tmp_path: Path) -> None:
    root = build(tmp_path, statuses={"t0001": "error", "t0002": "error"})
    # t0003's key vanishes from the reports (crashed batch)
    rp = root / "outputs" / "batch_002" / "report.json"
    rp.write_text(json.dumps({"meta": {}, "results": {}}))
    row = real.run_case(case(), real.Folder(root))
    assert not row.neutral and not row.ok and row.failing == ["t0003"]
    assert "1 missing from reports" in row.notes


REG = {(DIR, "default"): ["S13b"]}


def test_registered_difference_is_changed_on_purpose(tmp_path: Path) -> None:
    folder = real.Folder(build(tmp_path, off=TILES))
    row = real.run_case(case(), folder, changed=REG)
    assert (row.n_pass, row.n_fail, row.n_changed, row.max_abs) == (0, 0, 3, 1.0)
    assert row.neutral and row.ok
    assert row.notes == ["changed on purpose (S13b): 3 tiles"]
    assert "changed on purpose (S13b)" in real.table([row])[1]


def test_unregistered_difference_still_fails(tmp_path: Path) -> None:
    folder = real.Folder(build(tmp_path, off=TILES))
    row = real.run_case(case(variant="other"), folder, changed=REG)
    assert row.n_fail == 3 and row.n_changed == 0 and not row.ok
    assert not any("on purpose" in n for n in row.notes)


def test_registered_but_identical_passes(tmp_path: Path) -> None:
    row = real.run_case(case(), real.Folder(build(tmp_path)), changed=REG)
    assert (row.n_pass, row.n_changed, row.neutral, row.notes) == (3, 0, False, [])


def test_registered_some_tiles_differ_is_ok_with_note(tmp_path: Path) -> None:
    folder = real.Folder(build(tmp_path, off=("t0002",)))
    row = real.run_case(case(), folder, changed={(DIR, "default"): ["S46", "S13b"]})
    assert (row.n_pass, row.n_changed, row.n_fail) == (2, 1, 0)
    assert row.ok and not row.neutral
    assert row.notes == ["changed on purpose (S13b, S46): 1 tiles"]


def raiser(im: Any, name: str) -> Any:
    raise ValueError(f"{SECRET} boom")


def test_registered_expect_error_and_raises_is_changed(tmp_path: Path) -> None:
    folder = real.Folder(build(tmp_path))
    row = real.run_case(
        case(raiser), folder, changed=REG, changed_errors={(DIR, "default")}
    )
    assert (row.n_changed, row.n_fail, row.neutral) == (3, 0, True)
    assert row.notes == ["changed on purpose (S13b): 3 tiles"]


def test_registered_without_error_status_and_raises_fails(tmp_path: Path) -> None:
    folder = real.Folder(build(tmp_path))
    row = real.run_case(case(raiser), folder, changed=REG)
    assert row.n_fail == 3 and row.n_changed == 0 and not row.ok
    assert row.notes == ["3 raised: ValueError"]


def test_registered_missing_tile_fails(tmp_path: Path) -> None:
    folder = real.Folder(build(tmp_path))
    row = real.run_case(
        case(variant="absent"), folder, changed={(DIR, "absent"): ["S1"]}
    )
    assert row.n_fail == 3 and not row.ok and "3 missing from reports" in row.notes


def test_committed_registry_maps_updates_only() -> None:
    changed = real.load_changed()
    assert changed[("he_preprocessing.filter.filter.mask_percent", "default")] == [
        "S13b"
    ]
    assert changed[("he_preprocessing.utils.image.rgb2hsd", "uint8_hwc")] == ["S12b"]
    # S12 and S14 only ``add``ed: neutral already, so not "changed on purpose"
    assert not any(
        d.startswith("he_preprocessing.utils.image.rgb2hsd") and v != "uint8_hwc"
        for d, v in changed
    )
    assert not any("mask_rgb" in d for d, _ in changed)
    assert all(isinstance(v, list) and v for v in changed.values())


def test_registered_structural_change_fails(tmp_path: Path) -> None:
    folder = real.Folder(build(tmp_path))
    # stored refs are uint8 arrays; the new output has another dtype
    row = real.run_case(
        case(lambda im, n: add(im[n]).astype(np.float32)), folder, changed=REG
    )
    assert row.n_fail == 3 and row.n_changed == 0 and not row.ok
    assert not any("on purpose" in n for n in row.notes)


DTYPE_PROBLEM = "root: dtype float64 != uint8"


def as_float64(im: Any, name: str) -> Any:
    return add(im[name]).astype(np.float64)


def test_recorded_dtype_change_is_changed_on_purpose(tmp_path: Path) -> None:
    folder = real.Folder(build(tmp_path))
    row = real.run_case(
        case(as_float64),
        folder,
        changed=REG,
        changed_problems={(DIR, "default"): {DTYPE_PROBLEM}},
    )
    assert (row.n_pass, row.n_fail, row.n_changed) == (0, 0, 3)
    assert row.neutral and row.ok
    assert row.notes == ["changed on purpose (S13b): 3 tiles"]


def test_recorded_dtype_change_is_positional_and_list_friendly(tmp_path: Path) -> None:
    folder = real.Folder(build(tmp_path))
    row = real.run_case(
        case(as_float64),
        folder,
        None,
        REG,
        (),
        {(DIR, "default"): [DTYPE_PROBLEM]},
    )
    assert row.n_changed == 3 and row.ok


def test_other_dtype_than_recorded_fails(tmp_path: Path) -> None:
    folder = real.Folder(build(tmp_path))
    row = real.run_case(
        case(lambda im, n: add(im[n]).astype(np.float32)),
        folder,
        changed=REG,
        changed_problems={(DIR, "default"): {DTYPE_PROBLEM}},
    )
    assert row.n_fail == 3 and row.n_changed == 0 and not row.ok
    assert not any("on purpose" in n for n in row.notes)


def test_shape_change_with_only_dtype_recorded_fails(tmp_path: Path) -> None:
    folder = real.Folder(build(tmp_path))
    row = real.run_case(
        case(lambda im, n: add(im[n])[:2]),
        folder,
        changed=REG,
        changed_problems={(DIR, "default"): {DTYPE_PROBLEM}},
    )
    assert row.n_fail == 3 and row.n_changed == 0 and not row.ok


def test_recorded_problem_alone_does_not_make_a_tile_changed(tmp_path: Path) -> None:
    folder = real.Folder(build(tmp_path))
    row = real.run_case(
        case(as_float64),
        folder,
        changed={},
        changed_problems={(DIR, "default"): {DTYPE_PROBLEM}},
    )
    assert row.n_fail == 3 and row.n_changed == 0 and not row.ok
    row = real.run_case(
        case(as_float64),
        folder,
        changed={(DIR, "other"): ["S1"]},
        changed_problems={(DIR, "default"): {DTYPE_PROBLEM}},
    )
    assert row.n_fail == 3 and row.n_changed == 0 and not row.ok


def test_recorded_problem_of_another_variant_does_not_count(tmp_path: Path) -> None:
    folder = real.Folder(build(tmp_path))
    row = real.run_case(
        case(as_float64),
        folder,
        changed=REG,
        changed_problems={(DIR, "other"): {DTYPE_PROBLEM}},
    )
    assert row.n_fail == 3 and row.n_changed == 0 and not row.ok


def test_registered_broken_reference_fails_even_with_error_status(
    tmp_path: Path,
) -> None:
    root = build(tmp_path)
    for f in (root / "outputs").glob("batch_*/" + DIR + "/*__default.npz"):
        f.write_bytes(b"not an npz")
    row = real.run_case(
        case(), real.Folder(root), changed=REG, changed_errors={(DIR, "default")}
    )
    assert row.n_fail == 3 and row.n_changed == 0 and not row.ok


def write_registry(path: Path) -> Path:
    def key(k: str, status: str) -> dict[str, Any]:
        return {"key": k, "status": status}

    updates = [
        {"step": "S1", "action": "update", "keys": [
            key("d.a/x__v", "error"), key("d.b/x__v", "ok"), key("d.c/x__v", "error")]},
        {"step": "S2", "action": "update", "keys": [key("d.c/x__v", "ok")]},
        {"step": "S3", "action": "add", "keys": [key("d.e/x__v", "error")]},
    ]  # fmt: skip
    path.write_text(f"UPDATES = {updates!r}\n")
    return path


def test_load_changed_errors(tmp_path: Path) -> None:
    reg = write_registry(tmp_path / "r.py")
    # d.c: error first, later ok -> latest wins; d.e is an add -> ignored
    assert real.load_changed_errors(reg) == {("d.a", "v")}
    # committed registry: only S51's unfitted transform (now raises RuntimeError)
    assert real.load_changed_errors() == {
        ("he_preprocessing.filter.filter.apply_image_filters", "stain_norm_unfitted")
    }


def test_load_changed_on_small_registry(tmp_path: Path) -> None:
    reg = write_registry(tmp_path / "r.py")
    assert real.load_changed(reg) == {
        ("d.a", "v"): ["S1"],
        ("d.b", "v"): ["S1"],
        ("d.c", "v"): ["S1", "S2"],
    }  # the add entry (d.e) is not counted


def test_load_changed_problems_on_small_registry(tmp_path: Path) -> None:
    def key(k: str, *problems: str) -> dict[str, Any]:
        return {"key": k, "status": "ok", "problems": list(problems)}

    dtype, shape = "root: dtype float64 != uint8", "root: shape (1,) != (2,)"
    updates = [
        {"step": "S1", "action": "update", "keys": [
            key("d.a/x__v", dtype), key("d.b/x__v", dtype), key("d.b/y__v", shape),
            key("d.c/x__v", dtype), key("d.d/x__v")]},
        {"step": "S2", "action": "update", "keys": [
            key("d.a/x__v"), key("d.c/x__v", shape)]},
        {"step": "S3", "action": "add", "keys": [key("d.e/x__v", dtype)]},
    ]  # fmt: skip
    reg = tmp_path / "r.py"
    reg.write_text(f"UPDATES = {updates!r}\n")
    got = real.load_changed_problems(reg)
    # d.a: older problem dropped by the later update that recorded none
    assert not got.get(("d.a", "v"))
    # d.b: union over the keys of one pair
    assert got[("d.b", "v")] == frozenset({dtype, shape})
    # d.c: the latest record replaces the older one
    assert got[("d.c", "v")] == frozenset({shape})
    assert not got.get(("d.d", "v"))
    assert ("d.e", "v") not in got  # add entries are ignored
    assert all(isinstance(v, frozenset) for v in got.values())


def test_committed_registry_accepts_only_the_s19b_dtype_change() -> None:
    got = real.load_changed_problems()
    float_pair = (
        "he_preprocessing.filter.filter.filter_histogram_equalization",
        "float",
    )
    assert got[float_pair] == frozenset({"root: dtype float64 != uint8"})
    assert {k: v for k, v in got.items() if v} == {float_pair: got[float_pair]}


def test_other_variant_of_function_is_compared(tmp_path: Path) -> None:
    c = RefCase("singleprocess_apply_function", "other", inputs.ALL, lambda im, n: 0)
    assert real.tile_mode(c) == "every"


def test_raising_call_fails_without_message(tmp_path: Path) -> None:
    folder = real.Folder(build(tmp_path))

    def call(im: Any, name: str) -> Any:
        raise RuntimeError(f"cannot read {tmp_path}/{SECRET}")

    row = real.run_case(case(call), folder)
    assert row.n_fail == 3
    assert row.notes == ["3 raised: RuntimeError"]
    text = "\n".join(real.table([row]))
    assert str(tmp_path) not in text and SECRET not in text
    assert "raised: RuntimeError" in text  # the notes column, type name only
    assert "t0001,t0002,t0003" in text


def test_nan_and_inf_differences_show(tmp_path: Path) -> None:
    root = build(tmp_path)
    for b in ("batch_001", "batch_002"):
        for f in (root / "outputs" / b / DIR).glob("*__default.npz"):
            npz.save(np.full((4, 4, 3), 1.0), f)
    new = real.run_case(
        case(lambda im, n: np.full((4, 4, 3), np.nan)), real.Folder(root)
    )
    assert new.n_fail == 3 and new.max_abs == float("inf")  # NaN vs number
    for b in ("batch_001", "batch_002"):
        for f in (root / "outputs" / b / DIR).glob("*__default.npz"):
            npz.save(np.array(["a"]), f)
    # string arrays have no numeric distance (nan): it must not be lost by max()
    row = real.run_case(case(lambda im, n: np.array(["b"])), real.Folder(root))
    assert row.n_fail == 3 and np.isnan(row.max_abs)
    assert "nan" in real.table([row])[1]


def test_table_columns(tmp_path: Path) -> None:
    row = real.run_case(case(), real.Folder(build(tmp_path, off=("t0002",))))
    head, line = real.table([row])
    assert [c.strip() for c in head.split("|")] == list(real.COLUMNS)
    assert [c.strip() for c in line.split("|")] == [
        DIR,
        "default",
        "2",
        "1",
        "1",
        "t0002",
        "",
    ]


def test_folder_errors_have_no_path(tmp_path: Path) -> None:
    root = tmp_path / SECRET
    root.mkdir()
    with pytest.raises(real.FolderError) as e:
        real.Folder(root)
    assert SECRET not in str(e.value)
    root = build(tmp_path)
    (root / "outputs" / "batch_001" / "report.json").write_text(f"{{{SECRET}")
    with pytest.raises(real.FolderError) as e:
        real.Folder(root)
    assert SECRET not in str(e.value) and str(tmp_path) not in str(e.value)


def run_pytest(env: dict[str, str], *extra: str) -> subprocess.CompletedProcess[str]:
    e = {k: v for k, v in os.environ.items() if k != real.REAL_ENV} | env
    return subprocess.run(
        [sys.executable, "-m", "pytest", "-m", "reference_real", "-q", "--tb=no",
         "-p", "no:cacheprovider", str(HERE / "test_reference_real.py")],
        capture_output=True, text=True, env=e, cwd=HERE.parent,
    )  # fmt: skip


def test_real_tests_skip_without_env() -> None:
    r = run_pytest({})
    assert r.returncode == 0 and "skipped" in r.stdout and "passed" not in r.stdout


def add_registered_cases(root: Path) -> None:
    """Fake references for every registered case the real harness compares.

    Each expected output is the case's own ``call`` on the fake tiles, mapped
    like the real run (every tile, or the fit tile only); a call that raises is
    stored as status ``error`` (no reference). No per-case lists: it follows
    whatever ``tests/cases`` registers.
    """
    import cases

    tiles = {t: np.array(Image.open(root / "tiles" / f"{t}.png")) for t in TILES}
    for batch, group in (("batch_001", TILES[:2]), ("batch_002", TILES[2:])):
        report = root / "outputs" / batch / "report.json"
        data = json.loads(report.read_text())
        for c in [*cases.SYNTHETIC]:
            mode = real.tile_mode(c)
            if mode is None:
                continue
            wanted = TILES[:1] if mode == "fit" else TILES
            for t in (t for t in group if t in wanted):
                key = f"{c.dir}/{t}__{c.variant}"
                imgs = {real.FIT_NAME: tiles[TILES[0]], t: tiles[t]}
                name = real.FIT_NAME if mode == "fit" else t
                try:
                    out = c.call(images_for(c, imgs), name)
                    npz.save(out, root / "outputs" / batch / f"{key}.npz")
                    status = "ok"
                except Exception:
                    status = "error"
                data["results"][key] = {"case": c.dir, "status": status, "error": ""}
        report.write_text(json.dumps(data))


def test_real_run_on_fake_folder_prints_no_path(tmp_path: Path) -> None:
    root = build(tmp_path)
    add_registered_cases(root)
    r = run_pytest({real.REAL_ENV: str(root)})
    out = r.stdout + r.stderr
    assert r.returncode == 0, r.stdout
    assert "real-slide comparison" in out
    compared = [
        line for line in out.splitlines()
        if "|" in line and "not compared" not in line and "case " not in line[:5]
        and line.split("|")[2].strip().isdigit() and int(line.split("|")[2]) > 0
    ]  # fmt: skip
    assert compared, out  # at least one case really compared
    assert str(tmp_path) not in out and SECRET not in out


def test_real_run_shows_changed_on_purpose_row_without_path(tmp_path: Path) -> None:
    root = build(tmp_path)
    add_registered_cases(root)
    target = "he_preprocessing.filter.filter.mask_percent"
    n = 0
    for f in (root / "outputs").glob(f"batch_*/{target}/*__default.npz"):
        npz.save(float(npz.load(f)) + 1.0, f)  # same type, other value
        n += 1
    assert n  # the registered case is in the fake folder
    r = run_pytest({real.REAL_ENV: str(root)})
    out = r.stdout + r.stderr
    assert r.returncode == 0, r.stdout
    assert "changed on purpose (S13b)" in out
    assert str(tmp_path) not in out and SECRET not in out


def test_real_run_shows_recorded_structural_change_without_path(
    tmp_path: Path,
) -> None:
    root = build(tmp_path)
    add_registered_cases(root)
    target = "he_preprocessing.filter.filter.filter_histogram_equalization"
    n = 0
    for f in (root / "outputs").glob(f"batch_*/{target}/*__float.npz"):
        npz.save(np.asarray(npz.load(f)).astype(np.uint8), f)  # S19b: was uint8
        n += 1
    assert n  # the registered case is in the fake folder
    r = run_pytest({real.REAL_ENV: str(root)})
    out = r.stdout + r.stderr
    assert r.returncode == 0, r.stdout
    assert "changed on purpose (S19b)" in out
    assert str(tmp_path) not in out and SECRET not in out


def test_real_run_with_unusable_folder_fails(tmp_path: Path) -> None:
    r = run_pytest({real.REAL_ENV: str(tmp_path / SECRET)})
    assert r.returncode != 0 and "error" in r.stdout
    assert (
        str(tmp_path) not in r.stdout + r.stderr and SECRET not in r.stdout + r.stderr
    )
