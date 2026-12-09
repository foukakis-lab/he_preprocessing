"""Self-tests for the reference writer (npz.save, report.write_raw), the hash,
and tools/refs.py (update / add / replay) on fake reference folders in
tmp_path. The real tests/reference is only read (round-trip smoke test)."""

from __future__ import annotations

import importlib.util
import json
import math
import shutil
import subprocess
import sys
from collections.abc import Callable
from pathlib import Path
from types import ModuleType
from typing import Any

import numpy as np
import pytest
from PIL import Image
from reftools import npz, report
from reftools.cases import RefCase
from reftools.compare import EXACT, assert_same

ROOT = Path(__file__).resolve().parent.parent
REFERENCE = ROOT / "tests" / "reference"
REGISTRY = ROOT / "tests" / "reference_updates.py"


def _load_refs() -> ModuleType:
    spec = importlib.util.spec_from_file_location("refs", ROOT / "tools" / "refs.py")
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules["refs"] = module
    spec.loader.exec_module(module)
    return module


refs = _load_refs()


# --------------------------------------------------------------------------
# writer: round trip for every node type


def palette_image() -> Image.Image:
    img = Image.fromarray(np.arange(12, dtype=np.uint8).reshape(3, 4), mode="L")
    img = img.convert("P")
    img.putpalette([i % 256 for i in range(768)])
    return img


def masked() -> np.ma.MaskedArray:
    return np.ma.MaskedArray(
        np.arange(6, dtype=np.uint8), mask=[0, 1, 0, 0, 1, 0], fill_value=7
    )


OBJECTS: dict[str, Any] = {
    "none": None,
    "str": "hello",
    "nd_f32": np.linspace(0, 1, 12, dtype=np.float32).reshape(3, 4),
    "nd_bool": np.array([[True, False]]),
    "nd_0d": np.array(3.5),
    "nd_unicode": np.array(["ab", "c"]),
    "nd_nan": np.array([np.nan, np.inf, -0.0]),
    "npscalar": np.float64(2.5),
    "npscalar_int": np.int16(-3),
    "py_bool": True,
    "py_int": 42,
    "py_float": 0.1,
    "py_complex": 1 + 2j,
    "list": [1, "a", None],
    "tuple": (np.zeros(2, np.uint8), (1.5, [2])),
    "dict": {"a": 1, 7: np.ones(3), "nested": {"b": (None, "x")}},
    "pil_rgb": Image.fromarray(np.full((2, 3, 3), 9, np.uint8), mode="RGB"),
    "pil_l": Image.fromarray(np.arange(6, dtype=np.uint8).reshape(2, 3), mode="L"),
    "pil_1": Image.fromarray(np.eye(3, dtype=bool)),
    "pil_p": palette_image(),
    "ma": masked(),
    "masked": np.ma.masked,
    "mixed": {"img": masked(), "items": [np.ma.masked, np.uint8(3)]},
}


@pytest.mark.parametrize("name", OBJECTS)
def test_round_trip(name: str, tmp_path: Path) -> None:
    obj = OBJECTS[name]
    back = npz.load(npz.save(obj, tmp_path / "x.npz"))
    assert_same(back, obj, EXACT)
    assert type(back) is type(obj)
    assert npz.content_hash(back) == npz.content_hash(obj)
    # saving the loaded object again gives the same content
    assert npz.file_hash(npz.save(back, tmp_path / "y.npz")) == npz.content_hash(obj)


def test_save_writes_exactly_the_given_path(tmp_path: Path) -> None:
    path = npz.save(1, tmp_path / "a" / "b" / "x__v")  # no .npz suffix added
    assert path == tmp_path / "a" / "b" / "x__v" and path.is_file()
    assert sorted(p.name for p in path.parent.iterdir()) == ["x__v"]


def test_save_matches_capture_layout(tmp_path: Path) -> None:
    """Same structure string, keys and arrays as capture's _write would store."""
    obj = {"a": np.arange(3), "b": [masked(), 2.5]}
    structure = {
        "t": "dict",
        "items": [
            {"key": "a", "v": {"t": "nd", "k": "a"}},
            {
                "key": "b",
                "v": {
                    "t": "list",
                    "items": [
                        {"t": "ma", "k": "b.0", "mask": "b.0.__mask__",
                         "fill": "b.0.__fill__"},
                        {"t": "py", "type": "float", "k": "b.1"},
                    ],
                },
            },
        ],
    }  # fmt: skip
    expected = {
        "a": np.arange(3),
        "b.0": np.arange(6, dtype=np.uint8),
        "b.0.__mask__": np.array([0, 1, 0, 0, 1, 0], bool),
        "b.0.__fill__": np.array(7, np.uint8),
        "b.1": np.array(2.5),
    }
    with np.load(npz.save(obj, tmp_path / "x.npz")) as z:
        assert sorted(z.files) == sorted([*expected, npz.STRUCTURE_KEY])
        assert str(z[npz.STRUCTURE_KEY][()]) == json.dumps(structure, sort_keys=True)
        for k, a in expected.items():
            assert z[k].dtype == a.dtype and np.array_equal(z[k], a)


def test_capture_style_file_loads_and_hashes_identically(tmp_path: Path) -> None:
    """A file laid out like capture.save_output (savez_compressed by name)
    loads to the same object as ours and has the same hash."""
    obj = (np.arange(4, dtype=np.int32), "s", {"k": 1.0})
    structure, arrays = npz.encode(obj)
    theirs = tmp_path / "theirs.npz"
    np.savez_compressed(
        str(theirs), **arrays, **{npz.STRUCTURE_KEY: np.array(structure)}
    )
    ours = npz.save(obj, tmp_path / "ours.npz")
    assert_same(npz.load(theirs), npz.load(ours), EXACT)
    assert npz.file_hash(theirs) == npz.file_hash(ours) == npz.content_hash(obj)


@pytest.mark.parametrize(
    ("obj", "text"),
    [
        (np.array([object()]), "object array"),
        ({1, 2}, "cannot serialise set"),
        ({(1, 2): 3}, "dict key of type tuple"),
        ({True: 3}, "dict key of type bool"),
        ({"a.b": 1, "a": {"b": 2}}, "key collision"),
    ],
)
def test_unserialisable(obj: Any, text: str, tmp_path: Path) -> None:
    with pytest.raises(npz.Unserialisable, match=text):
        npz.save(obj, tmp_path / "x.npz")
    assert not list(tmp_path.iterdir())


# --------------------------------------------------------------------------
# hash


def test_hash_ignores_zip_layout(tmp_path: Path) -> None:
    obj = {"x": np.arange(10.0), "y": np.uint8(3)}
    structure, arrays = npz.encode(obj)
    plain = tmp_path / "plain.npz"  # uncompressed, other member order
    np.savez(
        plain,
        **{npz.STRUCTURE_KEY: np.array(structure)},
        **dict(reversed(list(arrays.items()))),
    )
    assert plain.read_bytes() != npz.save(obj, tmp_path / "c.npz").read_bytes()
    assert npz.file_hash(plain) == npz.content_hash(obj)


@pytest.mark.parametrize(
    "other",
    [
        np.arange(6, dtype=np.int32),  # dtype
        np.arange(6, dtype=np.int64).reshape(2, 3),  # shape, same bytes
        np.arange(1, 7, dtype=np.int64),  # values
        [np.arange(6, dtype=np.int64)],  # structure
        np.arange(6, dtype=">i8"),  # byte order
    ],
)
def test_hash_sees_dtype_shape_bytes_structure(other: Any) -> None:
    assert npz.content_hash(other) != npz.content_hash(np.arange(6, dtype=np.int64))


def test_hash_ignores_masked_fill_only() -> None:
    a, b = masked(), masked()
    b.fill_value = 99
    assert npz.content_hash(a) == npz.content_hash(b)
    b.mask = np.zeros(6, bool)
    assert npz.content_hash(a) != npz.content_hash(b)


def test_hash_is_stable() -> None:
    """The recipe in content_hash's docstring, computed by hand."""
    import hashlib

    obj = np.array([1, 2], np.uint8)
    structure = json.dumps({"t": "nd", "k": "value"}, sort_keys=True)
    h = hashlib.sha256(b"structure\0" + structure.encode() + b"\0")
    h.update(json.dumps(["value", "|u1", [2]]).encode() + b"\0")
    h.update(bytes([1, 2]))
    assert npz.content_hash(obj) == h.hexdigest()


# --------------------------------------------------------------------------
# real references: read-only round trip (skipped when absent)


@pytest.mark.parametrize("run", ["synthetic", "slide"])
def test_real_references_round_trip(run: str, tmp_path: Path) -> None:
    outputs = REFERENCE / run / "outputs"
    if not outputs.is_dir():
        pytest.skip(f"{run} reference missing")
    files = sorted(outputs.rglob("*.npz"))
    for path in files:
        obj = npz.load(path)
        structure, arrays = npz.encode(obj)
        with np.load(path, allow_pickle=False) as z:
            # re-encoding gives what capture stored (fill values aside)
            assert structure == str(z[npz.STRUCTURE_KEY][()]), path
            stored = {k for k in z.files if k != npz.STRUCTURE_KEY}
            assert stored == set(arrays), path
            for k, a in arrays.items():
                if k.endswith(npz.FILL):
                    continue
                b = z[k]
                assert (a.dtype, a.shape) == (b.dtype, b.shape), (path, k)
                assert a.tobytes() == b.tobytes(), (path, k)
        copy = npz.save(obj, tmp_path / "copy.npz")
        assert_same(npz.load(copy), obj, EXACT)
        assert npz.file_hash(copy) == npz.file_hash(path), path
    print(f"{run}: {len(files)} reference files round-tripped")
    assert files


# --------------------------------------------------------------------------
# report writer


def test_report_raw_round_trip(tmp_path: Path) -> None:
    raw = {
        "meta": {"inputs": ["a"], "seed": 0},
        "results": {"f/a__v": {"case": "f", "status": "ok", "error": None}},
        "skipped": {},
    }
    path = tmp_path / "report.json"
    report.write_raw(path, raw)
    assert path.read_text() == json.dumps(raw, indent=1, sort_keys=True) + "\n"
    assert report.read_raw(path) == raw
    raw["results"]["f/a__v"] |= {
        "status": "error",
        "error": "E: x",
        "updated_by": "S46",
    }
    report.write_raw(path, raw)
    entry = report.Report.load(path).results["f/a__v"]
    assert entry.updated_by == "S46"
    assert entry.describe() == "error: E: x (updated by S46)"
    assert [p.name for p in tmp_path.iterdir()] == ["report.json"]


# --------------------------------------------------------------------------
# tools/refs.py on a fake reference folder

F, G, H = "pkg.f", "pkg.g", "pkg.h"


class Code:
    """The 'new code': what each fake case returns (changed by tests)."""

    def __init__(self) -> None:
        self.delta = 0.0
        self.raise_g = False

    def f(self, images: Any, name: str | None) -> np.ndarray:
        assert name is not None
        return np.asarray(images[name], np.float64) + self.delta

    def g(self, images: Any, name: str | None) -> Any:
        assert name is None
        if self.raise_g:
            raise ValueError("removed on purpose")
        return {"n": 3}

    def h(self, images: Any, name: str | None) -> Any:
        return (name, 1)


@pytest.fixture
def code() -> Code:
    return Code()


@pytest.fixture
def table(code: Code) -> list[RefCase]:
    return [
        RefCase(F, "v", ["a", "b"], code.f),
        RefCase(G, "default", None, code.g),
        RefCase(H, "v", ["a", "b"], code.h, no_reference={"b": "excluded"}),
    ]


def capture(reference: Path) -> None:
    """A fresh 'capture from the old code' into reference/synthetic."""
    inputs = reference / "synthetic" / "inputs"
    inputs.mkdir(parents=True, exist_ok=True)
    for name, value in (("a", 10), ("b", 200)):
        Image.fromarray(np.full((2, 2, 3), value, np.uint8)).save(
            inputs / f"{name}.png"
        )
    outputs = reference / "synthetic" / "outputs"
    old = {
        f"{F}/a__v": np.full((2, 2, 3), 10.0),
        f"{F}/b__v": np.full((2, 2, 3), 200.0),
        f"{G}/noinput__default": {"n": 3},
        f"{H}/a__v": ("a", 1),
    }
    for key in [f"{F}/a__v", f"{F}/b__v", f"{G}/noinput__default", f"{H}/a__v"]:
        npz.save(old[key], outputs / f"{key}.npz")
    results = {k: {"case": k.split("/")[0], "status": "ok", "error": None,
                   "reason": None, "seconds": 0.1} for k in old}  # fmt: skip
    results[f"{H}/b__v"] = {
        "case": H, "status": "excluded", "error": None, "reason": "crash", "seconds": 0,
    }  # fmt: skip
    report.write_raw(outputs / "report.json", {"meta": {}, "results": results})


@pytest.fixture
def ref(tmp_path: Path) -> Path:
    reference = tmp_path / "reference"
    capture(reference)
    return reference


@pytest.fixture
def registry(tmp_path: Path) -> Path:
    path = tmp_path / "reference_updates.py"
    path.write_text(refs.render_registry(REGISTRY, []))
    return path


def entries(ref: Path) -> dict[str, Any]:
    return report.read_raw(ref / "synthetic/outputs/report.json")["results"]


def snapshot(root: Path) -> dict[str, bytes]:
    return {
        str(p.relative_to(root)): p.read_bytes() for p in root.rglob("*") if p.is_file()
    }


Main = Callable[..., int]


@pytest.fixture
def not_compared() -> dict[str, str]:
    return {}


@pytest.fixture
def cli(
    ref: Path, registry: Path, table: list[RefCase], not_compared: dict[str, str]
) -> Main:
    def run(*argv: str) -> int:
        paths = ["--reference", str(ref), "--registry", str(registry)]
        return int(refs.main([*argv, *paths], cases=table, not_compared=not_compared))

    return run


def test_update(cli: Main, code: Code, ref: Path, registry: Path, capsys: Any) -> None:
    code.delta = 0.5
    assert cli("update", "--step", "S46", "--reason", "fix f", "--keys", f"{F}/*") == 0
    out = capsys.readouterr().out
    assert "S46 update synthetic: 2 key(s), 2 ok, 0 error" in out
    outputs, history = ref / "synthetic/outputs", ref / "synthetic/history/S46"
    for name, value in (("a", 10.0), ("b", 200.0)):
        key = f"{F}/{name}__v"
        np.testing.assert_array_equal(npz.load(outputs / f"{key}.npz"), value + 0.5)
        np.testing.assert_array_equal(npz.load(history / f"{key}.npz"), value)
        assert entries(ref)[key] == {
            "case": F, "status": "ok", "error": None, "reason": None,
            "updated_by": "S46",
        }  # fmt: skip
    old = report.read_raw(history / "report.json")["results"]
    assert sorted(old) == [f"{F}/a__v", f"{F}/b__v"] and old[f"{F}/a__v"]["seconds"]
    changes = json.loads((history / "changes.json").read_text())
    assert changes[0] == {
        "key": f"{F}/a__v", "old_status": "ok", "status": "ok",
        "max_abs_diff": 0.5, "share_differing": 1.0, "problems": [],
    }  # fmt: skip
    [entry] = refs.load_registry(registry)
    assert (entry["step"], entry["action"], entry["run"], entry["reason"]) == (
        "S46", "update", "synthetic", "fix f",
    )  # fmt: skip
    rec = entry["keys"][0]
    assert rec["hash"] == npz.file_hash(outputs / f"{F}/a__v.npz")
    assert rec["error"] is None and rec["max_abs_diff"] == 0.5
    # the untouched entries keep their capture fields
    assert entries(ref)[f"{G}/noinput__default"]["seconds"] == 0.1


def test_update_accepts_step_with_letter_suffix(
    cli: Main, code: Code, ref: Path, registry: Path
) -> None:
    code.delta = 0.5
    assert cli("update", "--step", "S12b", "--reason", "r", "--keys", f"{F}/*") == 0
    assert [e["step"] for e in refs.load_registry(registry)] == ["S12b"]
    assert (ref / f"synthetic/history/S12b/{F}/a__v.npz").is_file()
    assert entries(ref)[f"{F}/a__v"]["updated_by"] == "S12b"


def test_update_error_status(cli: Main, code: Code, ref: Path, registry: Path) -> None:
    code.raise_g = True
    key = f"{G}/noinput__default"
    argv = ("update", "--step", "S51", "--reason", "removed", "--keys", key)
    assert cli(*argv, "--expect-error") == 0
    assert entries(ref)[key] == {
        "case": G, "status": "error", "error": "ValueError: removed on purpose",
        "reason": None, "updated_by": "S51",
    }  # fmt: skip
    assert not (ref / f"synthetic/outputs/{key}.npz").exists()
    assert npz.load(ref / f"synthetic/history/S51/{key}.npz") == {"n": 3}
    rec = refs.load_registry(registry)[0]["keys"][0]
    assert rec["status"] == "error" and rec["hash"] is None
    assert rec["error"] == "ValueError: removed on purpose"
    changes = json.loads((ref / "synthetic/history/S51/changes.json").read_text())
    assert changes[0]["status"] == "error"


def _argv(command: str, *rest: str, step: str = "S46", reason: str = "r") -> list[str]:
    return [command, "--step", step, "--reason", reason, *rest]


@pytest.mark.parametrize(
    ("argv", "setup", "text"),
    [
        (_argv("update", "--keys", f"{G}/noinput__default"), "raise", "--expect-error"),
        (_argv("update", "--expect-error", "--keys", f"{F}/a__v"), "", "did not raise"),
        (_argv("update", "--keys", "pkg.zzz/*"), "", "matches no key"),
        (_argv("update", "--keys", f"{F}/a__v", step="46"), "", "--step must"),
        (_argv("update", "--keys", f"{F}/a__v", step="S1"), "", "--step must"),
        (_argv("update", "--keys", f"{F}/a__v", step="S123"), "", "--step must"),
        (_argv("update", "--keys", f"{F}/a__v", step="S12B"), "", "--step must"),
        (_argv("update", "--keys", f"{F}/a__v", step="s12"), "", "--step must"),
        (_argv("update", "--keys", f"{F}/a__v", step="S12bb"), "", "--step must"),
        (_argv("update", "--keys", f"{F}/a__v", reason=" "), "", "--reason is empty"),
        (_argv("add", "--keys", f"{F}/a__v"), "", "status is ok; use update"),
        (_argv("update", "--keys", f"{F}/a__v"), "unregistered", "no case registered"),
    ],
)
def test_refusals_write_nothing(
    argv: list[str], setup: str, text: str, code: Code, table: list[RefCase],
    cli: Main, ref: Path, registry: Path, capsys: Any,
) -> None:  # fmt: skip
    code.raise_g = setup == "raise"
    if setup == "unregistered":
        table.pop(0)
    before = snapshot(ref), registry.read_text()
    assert cli(*argv) == 1
    assert text in capsys.readouterr().err
    assert (snapshot(ref), registry.read_text()) == before


def test_same_key_twice_in_one_step_refused(cli: Main, code: Code) -> None:
    code.delta = 1
    assert cli("update", "--step", "S46", "--reason", "r", "--keys", f"{F}/a__v") == 0
    assert cli("update", "--step", "S46", "--reason", "r", "--keys", f"{F}/b__v") == 0
    assert cli("update", "--step", "S46", "--reason", "r", "--keys", f"{F}/a__v") == 1


def test_update_merges_history_of_one_step(cli: Main, code: Code, ref: Path) -> None:
    code.delta, code.raise_g = 1, True
    assert cli("update", "--step", "S46", "--reason", "r", "--keys", f"{F}/a__v") == 0
    argv = ("--step", "S46", "--reason", "r", "--keys", f"{G}/noinput__default")
    assert cli("update", *argv, "--expect-error") == 0
    history = ref / "synthetic/history/S46"
    assert len(report.read_raw(history / "report.json")["results"]) == 2
    assert len(json.loads((history / "changes.json").read_text())) == 2


def test_add(cli: Main, ref: Path, registry: Path) -> None:
    key = f"{H}/b__v"
    assert cli("add", "--step", "S30", "--reason", "works now (D6)", "--keys", key) == 0
    assert npz.load(ref / f"synthetic/outputs/{key}.npz") == ("b", 1)
    assert entries(ref)[key]["status"] == "ok"
    assert entries(ref)[key]["updated_by"] == "S30"
    assert not (ref / "synthetic/history").exists()
    [entry] = refs.load_registry(registry)
    assert entry["action"] == "add" and entry["keys"][0]["old_status"] == "excluded"
    assert entry["keys"][0]["hash"] == npz.content_hash(("b", 1))


def updated_state(ref: Path) -> tuple[dict[str, Any], dict[str, str]]:
    outputs = ref / "synthetic/outputs"
    hashes = {
        str(p.relative_to(outputs)): npz.file_hash(p) for p in outputs.rglob("*.npz")
    }
    return entries(ref), hashes


def recapture(ref: Path) -> None:
    shutil.rmtree(ref / "synthetic" / "outputs")
    capture(ref)


def test_replay_reapplies_registry(
    cli: Main, code: Code, ref: Path, capsys: Any
) -> None:
    code.delta, code.raise_g = 0.25, True
    assert cli("update", "--step", "S46", "--reason", "r", "--keys", f"{F}/a__v") == 0
    argv = ("--step", "S51", "--reason", "r", "--keys", f"{G}/noinput__default")
    assert cli("update", *argv, "--expect-error") == 0
    assert cli("add", "--step", "S52", "--reason", "r", "--keys", f"{H}/b__v") == 0
    expected = updated_state(ref)
    history = snapshot(ref / "synthetic/history")

    recapture(ref)
    assert updated_state(ref) != expected
    capsys.readouterr()
    assert cli("replay") == 0
    assert "replay synthetic: 3 key(s), 2 ok, 1 error" in capsys.readouterr().out
    state = updated_state(ref)
    assert state[1] == expected[1]
    for key, entry in expected[0].items():
        assert {k: state[0][key].get(k) for k in entry if k != "seconds"} == {
            k: v for k, v in entry.items() if k != "seconds"
        }
    assert snapshot(ref / "synthetic/history") == history  # untouched
    assert cli("replay") == 0  # idempotent
    assert updated_state(ref)[1] == expected[1]


def test_replay_mismatch_names_key_and_writes_nothing(
    cli: Main, code: Code, ref: Path, registry: Path, capsys: Any
) -> None:
    code.delta = 0.5
    assert cli("update", "--step", "S46", "--reason", "r", "--keys", f"{F}/*") == 0
    recapture(ref)
    before = snapshot(ref), registry.read_text()
    code.delta = 0.5 + 1e-9  # e.g. another BLAS
    capsys.readouterr()
    assert cli("replay") == 1
    err = capsys.readouterr().err
    assert "2 key(s) do not match" in err
    assert f"{F}/a__v (S46): expected hash " in err
    assert "registry diff vs old output: max abs 0.5, share 1.0" in err
    assert "now vs current reference file: max abs 0.500000001" in err
    assert (snapshot(ref), registry.read_text()) == before


def test_replay_error_key_must_still_raise(
    cli: Main, code: Code, ref: Path, capsys: Any
) -> None:
    code.raise_g = True
    argv = ("--step", "S51", "--reason", "r", "--keys", f"{G}/noinput__default")
    assert cli("update", *argv, "--expect-error") == 0
    recapture(ref)
    code.raise_g = False
    assert cli("replay") == 1
    assert "expected error 'ValueError: removed on purpose', got hash" in (
        capsys.readouterr().err
    )


def test_replay_twice_updated_key_uses_latest_entry(
    cli: Main, code: Code, ref: Path, registry: Path, capsys: Any
) -> None:
    key = f"{F}/a__v"
    for step, delta in (("S46", 1.0), ("S48", 2.0)):
        code.delta = delta
        assert cli("update", "--step", step, "--reason", "r", "--keys", key) == 0
    hashes = [e["keys"][0]["hash"] for e in refs.load_registry(registry)]
    assert hashes[0] != hashes[1]
    # history of each step holds the output that step replaced
    np.testing.assert_array_equal(
        npz.load(ref / f"synthetic/history/S48/{key}.npz"), 11.0
    )

    recapture(ref)
    code.delta = 1.0  # the S46 output: matches the earlier entry only
    assert cli("replay") == 1
    assert f"{key} (S48): expected hash {hashes[1]}" in capsys.readouterr().err
    code.delta = 2.0
    assert cli("replay") == 0
    assert npz.file_hash(ref / f"synthetic/outputs/{key}.npz") == hashes[1]
    assert entries(ref)[key]["updated_by"] == "S48"


def test_replay_unregistered_case_fails(
    cli: Main, code: Code, table: list[RefCase], ref: Path, capsys: Any
) -> None:
    code.delta = 1
    assert cli("update", "--step", "S46", "--reason", "r", "--keys", f"{F}/a__v") == 0
    table.pop(0)
    assert cli("replay") == 1
    assert f"{F}/a__v: no case registered for it (S46)" in capsys.readouterr().err


def test_replay_other_run_and_empty_registry(cli: Main, code: Code) -> None:
    assert cli("replay") == 0  # empty registry: nothing to do
    code.delta = 1
    assert cli("update", "--step", "S46", "--reason", "r", "--keys", f"{F}/a__v") == 0
    assert cli("replay", "--run", "slide") == 0  # no slide entries


# --------------------------------------------------------------------------
# the registry file


def test_registry_render_round_trip(registry: Path) -> None:
    updates = [
        {
            "step": "S46", "action": "update", "run": "synthetic",
            "reason": 'quotes " and \\ and é',
            "keys": [
                {"key": "a/b__c", "hash": None, "max_abs_diff": math.inf,
                 "share_differing": 0.25, "problems": [], "nan": math.nan},
            ],
        }
    ]  # fmt: skip
    registry.write_text(refs.render_registry(registry, updates))
    back = refs.load_registry(registry)
    assert math.isnan(back[0]["keys"][0].pop("nan"))
    updates[0]["keys"][0].pop("nan")
    assert back == updates
    assert registry.read_text().startswith(REGISTRY.read_text().split("\nUPDATES")[0])
    lint = subprocess.run(
        [sys.executable, "-m", "ruff", "check", "--config",
         str(ROOT / "pyproject.toml"),
         "--stdin-filename", "tests/reference_updates.py", "-"],
        input=registry.read_text(), capture_output=True, text=True, cwd=ROOT,
    )  # fmt: skip
    assert lint.returncode == 0, lint.stdout + lint.stderr


def test_committed_registry_is_well_formed() -> None:
    updates = refs.load_registry(REGISTRY)
    fields = {"key", "old_status", "status", "hash", "error",
              "max_abs_diff", "share_differing", "problems"}  # fmt: skip
    for entry in updates:
        assert set(entry) == {"step", "action", "run", "reason", "keys"}
        assert refs.STEP.fullmatch(entry["step"]) and entry["reason"].strip()
        assert entry["action"] in ("update", "add") and entry["run"] in refs.RUNS
        for rec in entry["keys"]:
            assert set(rec) == fields
            assert (rec["hash"] is None) == (rec["status"] == "error")


def test_script_runs_from_repo_root() -> None:
    done = subprocess.run(
        [sys.executable, "tools/refs.py", "--help"], capture_output=True, text=True,
        cwd=ROOT,
    )  # fmt: skip
    assert done.returncode == 0, done.stderr
    assert "update" in done.stdout and "replay" in done.stdout


# --------------------------------------------------------------------------
# fix round 1: all-or-nothing writes, dropped cases at replay, slide guard


def tree(root: Path) -> dict[str, bytes | None]:
    """Every file (bytes) and directory (None) under ``root``."""
    return {
        str(p.relative_to(root)): p.read_bytes() if p.is_file() else None
        for p in sorted(root.rglob("*"))
    }


class Boom(OSError):
    pass


def fail_on(
    monkeypatch: pytest.MonkeyPatch, target: Any, name: str, n: int,
    when: Callable[..., bool] = lambda *a: True,
) -> None:  # fmt: skip
    """Make ``target.name`` raise on its ``n``-th call that ``when`` accepts."""
    real = getattr(target, name)
    calls = [0]

    def wrapped(*args: Any, **kwargs: Any) -> Any:
        if when(*args):
            calls[0] += 1
            if calls[0] == n:
                raise Boom(f"injected failure in {name}")
        return real(*args, **kwargs)

    monkeypatch.setattr(target, name, wrapped)


def inject(point: str, monkeypatch: pytest.MonkeyPatch, ref: Path, reg: Path) -> None:
    def in_ref(*args: Any) -> bool:  # skip compute's save into a temp dir
        return any(isinstance(a, Path) and ref in a.parents for a in args)

    if point.startswith("save"):
        fail_on(monkeypatch, refs.npz, "save", int(point[4:]), in_ref)
    elif point == "move2":
        fail_on(monkeypatch, refs.shutil, "move", 2)
    elif point == "history_report":
        fail_on(monkeypatch, refs, "write_raw", 1, lambda p, *_: "history" in str(p))
    elif point == "report":
        fail_on(monkeypatch, refs, "write_raw", 1, lambda p, *_: "outputs" in str(p))
    elif point == "registry":
        fail_on(monkeypatch, Path, "write_text", 1, lambda p, *_: p == reg)


POINTS = ["save1", "save2", "move2", "history_report", "report", "registry"]


@pytest.mark.parametrize("point", POINTS)
def test_update_failure_rolls_back(
    point: str, cli: Main, code: Code, ref: Path, registry: Path, tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch, capsys: Any,
) -> None:  # fmt: skip
    code.delta = 1
    # an earlier update of the same step: its history must survive the rollback
    assert cli("update", "--step", "S46", "--reason", "r", "--keys", f"{H}/a__v") == 0
    before = tree(tmp_path)
    with monkeypatch.context() as m:
        inject(point, m, ref, registry)
        assert cli("update", "--step", "S46", "--reason", "r", "--keys", f"{F}/*") == 1
    err = capsys.readouterr().err
    assert "writing failed, everything restored" in err and "injected failure" in err
    assert tree(tmp_path) == before
    assert cli("update", "--step", "S46", "--reason", "r", "--keys", f"{F}/*") == 0
    assert len(refs.load_registry(registry)) == 2
    assert entries(ref)[f"{F}/b__v"]["updated_by"] == "S46"


@pytest.mark.parametrize("point", ["save1", "report", "registry"])
def test_add_failure_in_new_dir_rolls_back(
    point: str, cli: Main, code: Code, table: list[RefCase], ref: Path,
    registry: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: Any,
) -> None:  # fmt: skip
    # a key whose output directory does not exist yet
    table.append(RefCase("pkg.new", "v", None, lambda images, name: 5))
    outputs = ref / "synthetic/outputs"
    raw = report.read_raw(outputs / "report.json")
    raw["results"]["pkg.new/noinput__v"] = {"case": "pkg.new", "status": "error"}
    report.write_raw(outputs / "report.json", raw)
    before = tree(tmp_path)
    with monkeypatch.context() as m:
        inject(point, m, ref, registry)
        assert cli("add", "--step", "S30", "--reason", "r", "--keys", "pkg.new/*") == 1
    assert "injected failure" in capsys.readouterr().err
    assert tree(tmp_path) == before
    assert not (outputs / "pkg.new").exists()
    assert cli("add", "--step", "S30", "--reason", "r", "--keys", "pkg.new/*") == 0
    assert npz.load(outputs / "pkg.new/noinput__v.npz") == 5


@pytest.mark.parametrize("point", ["save2", "report"])
def test_replay_failure_rolls_back(
    point: str, cli: Main, code: Code, ref: Path, registry: Path, tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch, capsys: Any,
) -> None:  # fmt: skip
    code.delta = 1
    assert cli("update", "--step", "S46", "--reason", "r", "--keys", f"{F}/*") == 0
    recapture(ref)
    before = tree(tmp_path)
    with monkeypatch.context() as m:
        inject(point, m, ref, registry)
        assert cli("replay") == 1
    assert "injected failure" in capsys.readouterr().err
    assert tree(tmp_path) == before
    assert cli("replay") == 0
    assert entries(ref)[f"{F}/a__v"]["updated_by"] == "S46"


def test_replay_skips_case_dropped_by_owner(
    cli: Main, code: Code, table: list[RefCase], not_compared: dict[str, str],
    ref: Path, capsys: Any,
) -> None:  # fmt: skip
    code.delta = 1
    assert cli("update", "--step", "S46", "--reason", "r", "--keys", f"{F}/*") == 0
    argv = ("--step", "S47", "--reason", "r", "--keys", f"{H}/a__v")
    assert cli("update", *argv) == 0  # H's output is unchanged, still an entry
    recapture(ref)
    table.pop(0)  # S60-style drop of pkg.f ...
    not_compared[F] = "dropped by owner (S60): unused"  # ... registered as dropped
    capsys.readouterr()
    assert cli("replay") == 0
    out = capsys.readouterr().out
    assert f"skipped {F}/a__v (S46): dropped by owner (S60): unused" in out
    assert f"skipped {F}/b__v (S46)" in out
    assert "replay synthetic: 1 key(s), 1 ok, 0 error" in out
    assert "updated_by" not in entries(ref)[f"{F}/a__v"]  # left as captured
    assert entries(ref)[f"{H}/a__v"]["updated_by"] == "S47"


def test_replay_unregistered_with_other_reason_fails(
    cli: Main, code: Code, table: list[RefCase], not_compared: dict[str, str],
    capsys: Any,
) -> None:  # fmt: skip
    code.delta = 1
    assert cli("update", "--step", "S46", "--reason", "r", "--keys", f"{F}/a__v") == 0
    table.pop(0)
    not_compared[F] = "infrastructure: not a dropped function"
    assert cli("replay") == 1
    assert f"{F}/a__v: no case registered for it (S46)" in capsys.readouterr().err


def test_slide_run_needs_public_slide(
    cli: Main, code: Code, registry: Path, monkeypatch: pytest.MonkeyPatch,
    capsys: Any,
) -> None:  # fmt: skip
    monkeypatch.delenv("HE_PUBLIC_SLIDE", raising=False)
    code.raise_g = True
    key = f"{G}/noinput__default"
    before = registry.read_text()
    for argv in (
        ("update", "--expect-error"), ("add",),
    ):  # fmt: skip
        full = [argv[0], "--run", "slide", "--step", "S51", "--reason", "r",
                "--keys", key, *argv[1:]]  # fmt: skip
        assert cli(*full) == 1
        assert "--run slide needs HE_PUBLIC_SLIDE" in capsys.readouterr().err
    entry = {"step": "S51", "action": "update", "run": "slide", "reason": "r",
             "keys": [{"key": key, "hash": None, "error": "E: x"}]}  # fmt: skip
    registry.write_text(refs.render_registry(registry, [entry]))
    assert cli("replay", "--run", "slide") == 1
    assert "--run slide needs HE_PUBLIC_SLIDE" in capsys.readouterr().err
    registry.write_text(before)
    # with the variable set, the guard passes (here: no slide folder exists)
    monkeypatch.setenv("HE_PUBLIC_SLIDE", "/nonexistent/slide.svs")
    assert cli("update", "--run", "slide", "--step", "S51", "--reason", "r",
               "--keys", key, "--expect-error") == 1  # fmt: skip
    assert "report missing" in capsys.readouterr().err


def test_rollback_failure_restores_the_rest_and_lists_the_path(
    cli: Main, code: Code, ref: Path, registry: Path, tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch, capsys: Any,
) -> None:  # fmt: skip
    code.delta = 1
    before = tree(tmp_path)
    stuck = ref / f"synthetic/outputs/{F}/a__v.npz"  # e.g. locked by OneDrive
    original = stuck.read_bytes()
    real_write_bytes = Path.write_bytes

    def write_bytes(self: Path, data: Any) -> int:
        if self == stuck:
            raise PermissionError("locked")
        return real_write_bytes(self, data)

    with monkeypatch.context() as m:
        inject("report", m, ref, registry)  # fails after both outputs moved
        m.setattr(Path, "write_bytes", write_bytes)
        assert cli("update", "--step", "S46", "--reason", "r", "--keys", f"{F}/*") == 1
    err = capsys.readouterr().err
    assert "ROLLBACK INCOMPLETE" in err and "1 path(s) were NOT restored" in err
    assert f"{stuck}: PermissionError('locked'); original saved at " in err
    saved = Path(err.split("original saved at ")[1].split()[0])
    assert saved.read_bytes() == original
    # the copy lands under the reference root given to the tool, outside the runs
    assert saved.parent.parent == ref / "recovery"
    recovery = str((ref / "recovery").relative_to(tmp_path))
    # everything else is back (history copy and new directories removed); the
    # stuck path still holds the new output, its original survives as the copy
    rel = str(stuck.relative_to(tmp_path))
    after = tree(tmp_path)
    assert after.pop(rel) != original
    kept = {k: after.pop(k) for k in list(after) if k.startswith(recovery)}
    assert len(kept) == 3  # recovery/, recovery/<time>-<random>/, the copy
    assert after == {k: v for k, v in before.items() if k != rel}
    # the owner restores it by hand; then a retry works
    stuck.write_bytes(saved.read_bytes())
    shutil.rmtree(ref / "recovery")
    assert tree(tmp_path) == before
    assert cli("update", "--step", "S46", "--reason", "r", "--keys", f"{F}/*") == 0


def test_rollback_without_recovery_folder_says_so(
    cli: Main, code: Code, ref: Path, registry: Path, monkeypatch: pytest.MonkeyPatch,
    capsys: Any,
) -> None:  # fmt: skip
    code.delta = 1
    (ref / "recovery").write_text("a file, so the folder cannot be created")
    stuck = ref / f"synthetic/outputs/{F}/a__v.npz"
    real_write_bytes = Path.write_bytes

    def write_bytes(self: Path, data: Any) -> int:
        if self == stuck:
            raise PermissionError("locked")
        return real_write_bytes(self, data)

    with monkeypatch.context() as m:
        inject("report", m, ref, registry)
        m.setattr(Path, "write_bytes", write_bytes)
        assert cli("update", "--step", "S46", "--reason", "r", "--keys", f"{F}/*") == 1
    err = capsys.readouterr().err
    assert f"{stuck}: PermissionError('locked'); original could not be saved: " in err
