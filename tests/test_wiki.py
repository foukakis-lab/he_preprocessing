"""Compare the wiki pages with the installed package, and run the examples.

The public objects and their signatures come from the imported package, not from
the generator, so that a mistake in the generator is found.
"""

import ast
import dataclasses
import html
import importlib
import importlib.util
import inspect
import io
import pkgutil
import re
import subprocess
import sys
import textwrap
import tokenize
from pathlib import Path
from types import ModuleType
from typing import Any

import pytest

import he_preprocessing

ROOT = Path(__file__).resolve().parent.parent
EXAMPLES = sorted((ROOT / "docs/examples").glob("*.py"))
CONSTANTS_ONLY = {"he_preprocessing.constants"}
# `raise` and `assert` that cannot be reached
UNREACHABLE = {("mask_rgb", "AssertionError")}


def _load_generator() -> ModuleType:
    spec = importlib.util.spec_from_file_location(
        "make_wiki", ROOT / "tools/make_wiki.py"
    )
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module  # needed by dataclasses
    spec.loader.exec_module(module)
    return module


make_wiki = _load_generator()
PAGES: dict[str, str] = make_wiki.Wiki().pages()


def _public_objects() -> dict[tuple[str, str], Any]:
    """Every public class and function, by (module, name)."""
    found = {}
    walk = pkgutil.walk_packages(he_preprocessing.__path__, "he_preprocessing.")
    for info in walk:
        if any(part.startswith("_") for part in info.name.split(".")):
            continue
        module = importlib.import_module(info.name)
        exported = getattr(module, "__all__", [])
        for name, thing in vars(module).items():
            if name.startswith("_") or not (
                inspect.isfunction(thing) or inspect.isclass(thing)
            ):
                continue
            internal = "._" in thing.__module__ and name in exported
            if thing.__module__ == info.name or internal:
                found[info.name.removeprefix("he_preprocessing."), name] = thing
    return found


OBJECTS = _public_objects()
CLASSES = {
    name: thing for (_, name), thing in OBJECTS.items() if inspect.isclass(thing)
}


def _callables() -> dict[str, tuple[str, str, Any, Any]]:
    """Every callable with arguments, as id: (page, heading, object, owner)."""
    result = {}
    for (module, name), thing in OBJECTS.items():
        if not inspect.isclass(thing):
            page = f"Functions-{module.replace('.', '-')}.md"
            result[f"{module}.{name}"] = page, f"## `{name}`", thing, None
            continue
        result[name] = f"{name}.md", "## Constructor", thing, None
        for key, member in vars(thing).items():
            if not key.startswith("_") and not isinstance(member, property):
                if callable(getattr(thing, key)):
                    result[f"{name}.{key}"] = (
                        f"{name}.md",
                        f"### `{key}`",
                        getattr(thing, key),
                        thing,
                    )
    return result


CALLABLES = _callables()


def _section(page: str, heading: str) -> str:
    """The text below a heading, up to the next heading of its level or higher."""
    level = heading.split()[0]
    lines = PAGES[page].splitlines()
    assert lines.count(heading) == 1, f"{page}: {heading}"
    body = lines[lines.index(heading) + 1 :]
    end = next(
        (i for i, line in enumerate(body) if re.match(rf"#{{2,{len(level)}}} ", line)),
        len(body),
    )
    return "\n".join(body[:end])


def _rows(text: str, header: str) -> list[list[str]]:
    """The rows of the table that starts with `header`."""
    lines = text.splitlines()
    start = next((i for i, line in enumerate(lines) if line.startswith(header)), None)
    if start is None:
        return []
    rows = []
    for line in lines[start + 2 :]:
        if not line.startswith("|"):
            break
        cells = re.split(r"(?<!\\)\|", line)[1:-1]
        rows.append([cell.strip().replace(r"\|", "|") for cell in cells])
    return rows


def _shown_signature(text: str) -> ast.FunctionDef:
    for block in re.findall(r"```python\n(.*?)\n```", text, re.DOTALL):
        if not block.startswith(("from ", "import ")):
            code = re.sub(r"^(\w+\.)?(\w+)\(", r"def \2(", block) + ": ..."
            function = ast.parse(code).body[0]
            assert isinstance(function, ast.FunctionDef)
            return function
    raise AssertionError("no signature")


def _namespace(thing: Any) -> dict[str, Any]:
    return vars(sys.modules[inspect.unwrap(thing).__module__])


def test_every_module_with_public_objects_is_in_the_wiki() -> None:
    listed = {module for _, names in make_wiki.GROUPS.values() for module in names}
    assert {module for module, _ in OBJECTS} <= listed
    walk = pkgutil.walk_packages(he_preprocessing.__path__, "he_preprocessing.")
    for info in walk:
        name = info.name.removeprefix("he_preprocessing.")
        if "._" not in info.name and not info.ispkg and name not in listed:
            assert info.name in CONSTANTS_ONLY, f"{info.name} is not in GROUPS"


def test_home_lists_every_object_once_with_a_summary() -> None:
    rows = _rows_of_all_tables(PAGES["Home.md"])
    shown = [(module.strip("`"), name.split("`")[1]) for name, module, _ in rows]
    assert sorted(shown) == sorted(OBJECTS)
    assert all(text.endswith(".") for *_, text in rows)
    for _, name in OBJECTS:
        assert f"- [`{name}`](" in PAGES["_Sidebar.md"]


def _rows_of_all_tables(page: str) -> list[list[str]]:
    parts = page.split("| Name | Module | Description |")
    return [
        row
        for part in parts[1:]
        for row in _rows("| Name | Module | Description |" + part, "| Name")
    ]


def test_there_is_no_other_page() -> None:
    pages = {page for page, *_ in CALLABLES.values()}
    assert set(PAGES) == pages | {"Home.md", "_Sidebar.md", "_Footer.md"}
    assert len({page.lower() for page in PAGES}) == len(PAGES)


@pytest.mark.parametrize("key", CALLABLES)
def test_signature_and_descriptions_match_the_code(key: str) -> None:
    page, heading, thing, _ = CALLABLES[key]
    text, namespace = _section(page, heading), _namespace(thing)
    expected = inspect.signature(thing)
    parameters = list(expected.parameters.values())
    if key.count(".") and _is_plain_method(key):
        parameters = parameters[1:]
    shown = _shown_signature(text)

    def value(node: ast.expr | None) -> Any:
        if node is None:
            return inspect.Parameter.empty
        code = compile(ast.Expression(node), page, "eval")
        return eval(code, dict(namespace))

    given = shown.args
    kinds = inspect.Parameter
    names = [(a, kinds.POSITIONAL_ONLY) for a in given.posonlyargs]
    names += [(a, kinds.POSITIONAL_OR_KEYWORD) for a in given.args]
    padding: list[ast.expr | None] = [None] * (len(names) - len(given.defaults))
    actual = [
        (a.arg, kind, value(default), value(a.annotation))
        for (a, kind), default in zip(names, padding + given.defaults, strict=True)
    ]
    if given.vararg:
        star = given.vararg
        actual.append(
            (star.arg, kinds.VAR_POSITIONAL, kinds.empty, value(star.annotation))
        )
    actual += [
        (a.arg, kinds.KEYWORD_ONLY, value(default), value(a.annotation))
        for a, default in zip(given.kwonlyargs, given.kw_defaults, strict=True)
    ]
    if given.kwarg:
        star = given.kwarg
        actual.append(
            (star.arg, kinds.VAR_KEYWORD, kinds.empty, value(star.annotation))
        )
    assert actual == [(p.name, p.kind, p.default, p.annotation) for p in parameters]
    assert shown.name == key.rpartition(".")[2]

    if not inspect.isclass(thing):
        assert expected.return_annotation is not inspect.Signature.empty
        assert value(shown.returns) == expected.return_annotation
        returns_none = expected.return_annotation is None
        assert ("**Returns:** " in text) is not returns_none

    title = "| Field" if dataclasses.is_dataclass(thing) else "| Argument"
    rows = _rows(text, title)
    prefix = {kinds.VAR_POSITIONAL: "*", kinds.VAR_KEYWORD: "**"}
    assert [row[0].strip("`") for row in rows] == [
        prefix.get(p.kind, "") + p.name for p in parameters
    ]
    for row, parameter in zip(rows, parameters, strict=True):
        kind = ast.parse(row[1].strip("`"), mode="eval").body
        assert value(kind) == parameter.annotation
        if parameter.kind in prefix:
            assert row[2] == ""
        elif parameter.default is kinds.empty:
            assert row[2] == "required"
        else:
            default = ast.parse(row[2].strip("`"), mode="eval").body
            assert value(default) == parameter.default
        assert row[3], f"{parameter.name} has no description"


def _is_plain_method(key: str) -> bool:
    owner, _, name = key.rpartition(".")
    return owner in CLASSES and inspect.isfunction(vars(CLASSES[owner])[name])


@pytest.mark.parametrize("name", CLASSES)
def test_class_page_has_every_member(name: str) -> None:
    thing, page = CLASSES[name], f"{name}.md"
    members = {
        key
        for base in thing.__mro__
        if base.__module__.startswith("he_preprocessing")
        for key, member in vars(base).items()
        if not key.startswith("_")
        and (isinstance(member, (property, classmethod)) or inspect.isfunction(member))
    }
    shown = _rows(PAGES[page], "| Name | Description |")
    assert sorted(row[0].split("`")[1] for row in shown) == sorted(members)
    assert all(row[1] for row in shown)
    for key, member in vars(thing).items():
        if isinstance(member, property):
            text = _section(page, f"### `{key}`")
            kind = re.match(r"\s*Property, `(.+)`\.\n\n\S", text)
            assert kind is not None
            annotation = inspect.signature(member.fget).return_annotation
            assert eval(kind[1], dict(_namespace(member.fget))) == annotation
    special = {
        key
        for key, member in vars(thing).items()
        if key.startswith("__") and inspect.isfunction(member)
    }
    if not dataclasses.is_dataclass(thing):
        assert special == {"__init__"}, "the generator does not show other ones"


def _raised(thing: Any) -> set[str]:
    """The errors of each `raise` and `assert` in the function itself."""
    source = textwrap.dedent(inspect.getsource(thing))
    todo: list[ast.AST] = list(ast.parse(source).body[0].body)  # type: ignore
    result = set()
    while todo:
        node = todo.pop()
        if isinstance(node, (ast.FunctionDef, ast.ClassDef, ast.Lambda)):
            continue
        if isinstance(node, ast.Assert):
            result.add("AssertionError")
        elif isinstance(node, ast.Raise) and node.exc is not None:
            error = node.exc.func if isinstance(node.exc, ast.Call) else node.exc
            result.add(ast.unparse(error))
        todo.extend(ast.iter_child_nodes(node))
    return result


@pytest.mark.parametrize("key", CALLABLES)
def test_raised_errors_are_described(key: str) -> None:
    page, heading, thing, _ = CALLABLES[key]
    if inspect.isclass(thing):
        if dataclasses.is_dataclass(thing):
            return
        thing = thing.__init__
    name = key.rpartition(".")[2]
    text = _section(page, heading)
    described = set(re.findall(r"^- `([\w.]+)`: \S", text, re.MULTILINE))
    missing = {error for error in _raised(thing) if (name, error) not in UNREACHABLE}
    assert missing <= described


def _paragraphs(text: str) -> list[str]:
    """The paragraphs and list items, without line breaks, links and escapes."""
    text = re.sub(r"```.*?```", "", text, flags=re.DOTALL)
    text = re.sub(r"\[(`[^`]+`)\]\([^)]+\)", r"\1", text)
    text = html.unescape(re.sub(r"\\([*\[\]|])", r"\1", text))
    result = [""]
    for line in text.splitlines():
        if not line.strip() or re.match(r" *(-|\d+\.) ", line):
            result.append("")
        result[-1] += " " + line.strip()
    return [" ".join(part.split()) for part in result if part.strip()]


def _doc(thing: Any) -> dict[str, str]:
    """The sections of a docstring. The text before the first one has the key ''."""
    titles = r"^(Args|Attributes|Returns|Raises|Ref):[ ]*$"
    parts = re.split(titles, inspect.getdoc(thing) or "", flags=re.MULTILINE)
    return {"": parts[0]} | dict(zip(parts[1::2], parts[2::2], strict=True))


def _entries(section: str) -> list[tuple[str, str]]:
    """The names and texts of a section such as Args."""
    parts = re.split(r"^([*\w.]+):", textwrap.dedent(section), flags=re.MULTILINE)
    assert not parts[0].strip()
    texts = [" ".join(text.split()) for text in parts[2::2]]
    return list(zip(parts[1::2], texts, strict=True))


def _assert_shown(text: str, page_text: str) -> None:
    """The whole text is on the page, in one piece and in the same order."""
    wanted, shown = _paragraphs(text), _paragraphs(page_text)
    assert wanted
    starts = range(len(shown) - len(wanted) + 1)
    assert any(shown[i : i + len(wanted)] == wanted for i in starts), wanted


def _is_first_sentence(summary: str, thing: Any) -> bool:
    return f"{_paragraphs(_doc(thing)[''])[0]} ".startswith(f"{summary} ")


@pytest.mark.parametrize("key", CALLABLES)
def test_descriptions_are_the_docstrings(key: str) -> None:
    page, heading, thing, _ = CALLABLES[key]
    text = _section(page, heading)
    described = thing
    if inspect.isclass(thing):
        _assert_shown(_doc(thing)[""], PAGES[page].split("\n## ")[0])
        if not dataclasses.is_dataclass(thing):
            described = vars(thing)["__init__"]
    doc = _doc(described)
    if described is not thing or not inspect.isclass(thing):
        _assert_shown(doc[""], text)
    rows = _rows(text, "| Field" if "Attributes" in doc else "| Argument")
    shown = [(row[0].strip("`"), "".join(_paragraphs(row[3]))) for row in rows]
    assert shown == _entries(doc.get("Args", "") + doc.get("Attributes", ""))

    paragraphs = _paragraphs(text)
    raised = re.compile(r"- `([\w.]+)`: (.*)")
    start = paragraphs.index("**Raises:**") + 1 if "Raises" in doc else len(paragraphs)
    found = [raised.fullmatch(part) for part in paragraphs[start:]]
    assert [m.groups() for m in found if m] == _entries(doc.get("Raises", ""))
    for title, section in (("Returns", "Returns"), ("Reference", "Ref")):
        start_of_line = f"**{title}:** "
        lines = [part for part in paragraphs if part.startswith(start_of_line)]
        wanted = [doc[section]] if section in doc else []
        assert lines == [start_of_line + " ".join(part.split()) for part in wanted]


@pytest.mark.parametrize("name", CLASSES)
def test_kinds_and_summaries_of_members_are_shown(name: str) -> None:
    thing, page = CLASSES[name], PAGES[f"{name}.md"]
    bases = [base.__name__ for base in thing.__bases__ if base in CLASSES.values()]
    assert re.findall(r"^Based on \[`(\w+)`\]\(\1\)\.$", page, re.MULTILINE) == bases
    assert ("\nAn abstract class: " in page) is inspect.isabstract(thing)
    for title, _, text in (
        (row[0].split("`")[1], *row) for row in _rows(page, "| Name | Description |")
    ):
        member = inspect.getattr_static(thing, title)
        summary = "".join(_paragraphs(text))
        if title not in vars(thing):
            summary, _, source = summary.rpartition(" From ")
            assert source.strip("`.") in bases
        assert summary.endswith(".") and _is_first_sentence(summary, member)
        if title in vars(thing):
            section = _section(f"{name}.md", f"### `{title}`")
            abstract = getattr(member, "__isabstractmethod__", False)
            assert ("\nAbstract: " in section) is abstract
            is_class_method = isinstance(member, classmethod)
            assert ("\nClass method." in section) is is_class_method
            if isinstance(member, property):
                _assert_shown(_doc(member)[""], section)


def test_lists_of_objects_link_to_the_right_place() -> None:
    summaries = {
        (row[1].strip("`"), row[0].split("`")[1]): row
        for row in _rows_of_all_tables(PAGES["Home.md"])
    }
    for (module, name), thing in OBJECTS.items():
        target = f"Functions-{module.replace('.', '-')}#{name.lower()}"
        link = f"[`{name}`]({name if inspect.isclass(thing) else target})"
        assert summaries[module, name][0] == link
        assert f"- {link}\n" in PAGES["_Sidebar.md"] + "\n"
        summary = "".join(_paragraphs(summaries[module, name][2]))
        assert _is_first_sentence(summary, thing)


def test_descriptions_of_modules_are_shown() -> None:
    for module in {module for module, _ in OBJECTS}:
        text = _doc(importlib.import_module(f"he_preprocessing.{module}"))[""]
        page = PAGES.get(f"Functions-{module.replace('.', '-')}.md")
        if page is not None:
            _assert_shown(text, page.split("\n## ")[0])
        first = _paragraphs(text)[0]
        assert first in " ".join(_paragraphs(PAGES["Home.md"])), module


def test_every_link_has_a_target() -> None:
    headings = {}
    for page, text in PAGES.items():
        text = re.sub(r"```.*?```", "", text, flags=re.DOTALL)
        found = re.findall(r"^#+ `?([^`\n]+)`?$", text, re.MULTILINE)
        anchors = [heading.lower().replace(" ", "-") for heading in found]
        assert len(set(anchors)) == len(anchors), f"{page}: a heading appears twice"
        headings[page] = set(anchors)
    blob = "https://github.com/tsikup/he_preprocessing/blob/master/"
    count = 0
    for page, text in PAGES.items():
        text = re.sub(r"```.*?```", "", text, flags=re.DOTALL)
        for link in re.findall(r"\]\(([^)]+)\)", text):
            count += 1
            if link.startswith(blob):
                assert (ROOT / link.removeprefix(blob)).is_file(), f"{page}: {link}"
                continue
            target, _, anchor = link.partition("#")
            target = f"{target}.md" if target else page
            assert target in PAGES, f"{page}: {link}"
            assert not anchor or anchor in headings[target], f"{page}: {link}"
    assert count > 300


def test_only_names_in_backticks_become_links() -> None:
    wiki = make_wiki.Wiki()
    text = "Use sign or `sign`, not `get_stain_matrix` [0, 1] * <b>."
    link = "[`sign`](Functions-normalization-utils#sign)"
    expected = f"Use sign or {link}, not `get_stain_matrix` \\[0, 1\\] \\* &lt;b&gt;."
    assert wiki.prose(text, None, {}) == expected


@pytest.mark.parametrize("indent", [2, 4])
@pytest.mark.parametrize("gap", ["", "\n"])
def test_docstring_sections_are_read(indent: int, gap: str) -> None:
    pad = " " * indent
    docstring = (
        f"Do it. And more.\n\nText.\n{gap}Args:\n{pad}a: First\n{pad}  line: two.\n"
        f"{pad}**b: Second.\n{gap}Returns:\n{pad}A\n{pad}value.\n"
        f"{gap}Raises:\n{pad}pkg.Error: When.\n{gap}Ref:\n{pad}Paper."
    )
    doc = make_wiki.parse_docstring(docstring)
    assert doc.summary == "Do it."
    assert doc.text == "Do it. And more.\n\nText."
    assert doc.entries["Args"] == [("a", "First line: two."), ("**b", "Second.")]
    assert doc.entries["Raises"] == [("pkg.Error", "When.")]
    assert doc.blocks == {"Returns": "A value.", "Ref": "Paper."}


@pytest.mark.parametrize(
    "docstring",
    ["A.\n\nArgs:\n  no colon", "A.\n\nReturns:\n  B.\nMore.", "Args:\nArgs:\n"],
)
def test_a_docstring_that_cannot_be_read_is_an_error(docstring: str) -> None:
    with pytest.raises(ValueError):
        make_wiki.parse_docstring(docstring)


def test_the_short_import_is_shown() -> None:
    masks = PAGES["Functions-masks-color.md"]
    assert "from he_preprocessing.masks import filter_grays\n" in masks
    normalization = PAGES["Functions-normalization.md"]
    assert "from he_preprocessing.normalization import load_normalizer" in normalization
    assert "/normalization/_persistence.py)" in normalization


def test_every_import_line_works() -> None:
    lines = {
        line
        for page in PAGES.values()
        for line in re.findall(r"```python\n(from he_\S+ import \w+)\n```", page)
    }
    assert len(lines) == len(OBJECTS)
    for line in lines:
        exec(line, {})


def test_every_example_belongs_to_one_object() -> None:
    names = [name for _, name in OBJECTS]
    assert len(EXAMPLES) >= 16
    for path in EXAMPLES:
        assert names.count(path.stem) == 1, path.name
        shown = [page for page in PAGES.values() if path.read_text().strip() in page]
        assert len(shown) == 1, path.name


@pytest.mark.parametrize("path", EXAMPLES, ids=lambda path: path.stem)
def test_example_prints_what_its_comments_say(path: Path, tmp_path: Path) -> None:
    """The output is in comments on the lines of `print`, or after the last line."""
    code = path.read_text("utf-8")
    tree = ast.parse(code)
    prints = {
        node.end_lineno
        for node in ast.walk(tree)
        if isinstance(node, ast.Call) and ast.unparse(node.func) == "print"
    }
    last = tree.body[-1].end_lineno
    assert last is not None
    expected = [
        token.string.removeprefix("# ")
        for token in tokenize.generate_tokens(io.StringIO(code).readline)
        if token.type == tokenize.COMMENT
        and (token.start[0] in prints or token.start[0] > last)
    ]
    assert expected
    run = subprocess.run(
        [sys.executable, str(path)], cwd=tmp_path, capture_output=True, text=True
    )
    assert run.returncode == 0, run.stderr
    assert run.stdout.splitlines() == expected


def test_the_generator_needs_only_the_standard_library(tmp_path: Path) -> None:
    command = [sys.executable, "-I", "-S", str(ROOT / "tools/make_wiki.py")]
    subprocess.run([*command, str(tmp_path)], check=True)
    written = {path.name: path.read_text("utf-8") for path in tmp_path.iterdir()}
    assert written == PAGES
