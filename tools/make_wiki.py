"""Make the pages of the GitHub wiki from the code and the examples.

Usage: python tools/make_wiki.py OUTPUT_FOLDER

The pages come from the signatures and docstrings in src/, and the examples in
docs/examples/. The code is only read, not imported, so nothing has to be
installed. A new module needs one entry in GROUPS.
"""

import ast
import copy
import html
import re
import sys
from collections.abc import Iterator
from dataclasses import dataclass, field
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
PACKAGE = "he_preprocessing"
GITHUB = f"https://github.com/tsikup/{PACKAGE}/blob/master"
SECTIONS = ("Args", "Returns", "Raises", "Attributes", "Ref")
GROUPS = {  # title: (description, modules)
    "Stain normalization": (
        "Give tiles the colors of a reference image.",
        [
            "normalization",
            "normalization.base",
            "normalization.macenko",
            "normalization.reinhard",
            "normalization.vahadane",
            "normalization.references",
            "normalization.utils",
        ],
    ),
    "Filters and batches": (
        "Choose filters with one config, and apply them to one image or many files.",
        ["pipeline.config", "pipeline.filters", "pipeline.runner"],
    ),
    "Masks": (
        "Find pixels by color, pen marks, gray level or shape, and apply the masks.",
        ["masks", "masks.color", "masks.pens", "masks.morphology", "masks.core"],
    ),
    "Tissue and quality checks": (
        "Find tissue, choose tiles, and check blur, pen marks and cell positions.",
        ["tissue", "qc.pens", "qc.cells"],
    ),
    "Images and colors": (
        "Read, resize, pad and tile images, and convert their colors.",
        ["io", "imageops", "color"],
    ),
}
HOME = f"""\
This wiki describes every public class and function of `{PACKAGE}`: what it does, \
its arguments, its result and its errors. To install the package and for a first \
look, read the [README]({GITHUB}/README.md).

- Every class has its own page, with all its methods. The functions of one module \
are together on a page.
- Images are NumPy arrays of shape (height, width, channels), with the channels in \
the order red, green, blue, unless the description says something else.
- The examples make their own small images. The comments after `print` show what \
is printed. Some examples write small files to the current folder and replace files \
with the same name, so run them in an empty folder.
- The constants are not described here. See \
[`{PACKAGE}.constants`]({GITHUB}/src/{PACKAGE}/constants.py).
- The pages describe the newest code. The \
[changelog]({GITHUB}/CHANGELOG.md) lists the differences between versions.
"""
FOOTER = (
    "Made from the code by `tools/make_wiki.py`. At the next update, changes made "
    "here by hand are overwritten, and pages and files added by hand are deleted.\n"
)

Function = ast.FunctionDef
Named = ast.ClassDef | ast.FunctionDef


def is_public(node: ast.AST) -> bool:
    return isinstance(node, Named) and not node.name.startswith("_")


def has_decorator(node: Named, name: str) -> bool:
    return any(name in ast.unparse(item) for item in node.decorator_list)


def anchor(heading: str) -> str:
    """The anchor that GitHub makes for a heading."""
    return re.sub(r"[^\w\- ]", "", heading.lower()).replace(" ", "-")


def unwrap(text: str) -> str:
    """Join the lines of each paragraph and list item.

    Some pages of GitHub show the line breaks inside a paragraph.
    """
    return re.sub(r"(?<!\n)\n(?!\n| *(?:-|\d+\.) ) *", " ", text)


@dataclass
class Docstring:
    text: str = ""
    entries: dict[str, list[tuple[str, str]]] = field(default_factory=dict)
    """Args, Raises and Attributes, as (name, text)."""
    blocks: dict[str, str] = field(default_factory=dict)
    """Returns and Ref."""

    @property
    def summary(self) -> str:
        """The first sentence."""
        paragraph = " ".join(self.text.split("\n\n")[0].split())
        return re.match(r".*?[.](?=\s|$)|.*", paragraph).group()  # type: ignore


def parse_docstring(docstring: str | None) -> Docstring:
    """Split a docstring into its text and its sections.

    A section starts with a line such as `Args:`, with or without an empty line
    before it, and its lines are indented by any number of spaces.
    """
    result = Docstring()
    lines: dict[str, list[str]] = {"": []}
    section = ""
    for line in (docstring or "").splitlines():
        if line.rstrip().removesuffix(":") in SECTIONS and line.rstrip()[-1] == ":":
            section = line.rstrip()[:-1]
            if section in lines:
                raise ValueError(f"Section {section} appears twice: {docstring}")
            lines[section] = []
        elif section and line.strip() and not line.startswith(" "):
            raise ValueError(f"Text after a section: {line!r}")
        else:
            lines[section].append(line)
    result.text = "\n".join(lines.pop("")).strip()
    for name, body in lines.items():
        body = [line for line in body if line.strip()]
        if name in ("Returns", "Ref"):
            result.blocks[name] = " ".join(line.strip() for line in body)
            continue
        entries: list[tuple[str, str]] = []
        first = len(body[0]) - len(body[0].lstrip()) if body else 0
        for line in body:
            if len(line) - len(line.lstrip()) > first:
                entries[-1] = (entries[-1][0], f"{entries[-1][1]} {line.strip()}")
            elif match := re.fullmatch(r"\s+([*\w.]+):\s*(.*)", line):
                entries.append((match[1], match[2]))
            else:
                raise ValueError(f"No `name: text` in {name}: {line!r}")
        result.entries[name] = [(key, text.strip()) for key, text in entries]
    return result


def read_doc(node: Named | ast.Module) -> Docstring:
    return parse_docstring(ast.get_docstring(node))


@dataclass
class Argument:
    name: str
    annotation: ast.expr | None
    default: ast.expr | None

    def show(self) -> str:
        text = self.name
        if self.annotation is not None:
            text += f": {ast.unparse(self.annotation)}"
        if self.default is not None:
            equals = "=" if self.annotation is None else " = "
            text += equals + ast.unparse(self.default)
        return text


def read_arguments(function: Function, is_method: bool = False) -> list[Argument]:
    """The arguments in order, with stars, and without the self or cls of a method."""
    given = function.args
    result = []
    names = [*given.posonlyargs, *given.args]
    defaults = [None] * (len(names) - len(given.defaults)) + given.defaults
    for index, (name, default) in enumerate(zip(names, defaults, strict=True)):
        result.append(Argument(name.arg, name.annotation, default))
        if index + 1 == len(given.posonlyargs):
            result.append(Argument("/", None, None))
    if is_method and not has_decorator(function, "staticmethod"):
        del result[0]
    if given.vararg:
        result.append(Argument("*" + given.vararg.arg, given.vararg.annotation, None))
    elif given.kwonlyargs:
        result.append(Argument("*", None, None))
    for name, default in zip(given.kwonlyargs, given.kw_defaults, strict=True):
        result.append(Argument(name.arg, name.annotation, default))
    if given.kwarg:
        result.append(Argument("**" + given.kwarg.arg, given.kwarg.annotation, None))
    return result


def read_dataclass_fields(node: ast.ClassDef) -> list[Argument]:
    fields = [
        Argument(line.target.id, line.annotation, line.value)
        for line in node.body
        if isinstance(line, ast.AnnAssign) and isinstance(line.target, ast.Name)
    ]
    star = [Argument("*", None, None)] if has_decorator(node, "kw_only=True") else []
    return star + fields


def show_signature(
    name: str, arguments: list[Argument], returns: ast.expr | None = None
) -> str:
    """A call with its arguments, on several lines if it is long."""
    parts = [argument.show() for argument in arguments]
    end = ")" if returns is None else f") -> {ast.unparse(returns)}"
    line = f"{name}({', '.join(parts)}{end}"
    if len(line) > 80 and parts:
        line = f"{name}(\n" + "".join(f"    {part},\n" for part in parts) + end
    return f"```python\n{line}\n```"


def table(header: list[str], rows: list[list[str]]) -> str:
    lines = [header, ["---"] * len(header), *rows]
    return "\n".join(
        "| "
        + " | ".join(" ".join(cell.split()).replace("|", r"\|") for cell in line)
        + " |"
        for line in lines
    )


class ExpandAliases(ast.NodeTransformer):
    """Replace private type names, such as `_Path`, by what they stand for."""

    def __init__(self, tree: ast.Module) -> None:
        self.aliases = {
            target.id: line.value
            for line in tree.body
            if isinstance(line, ast.Assign)
            for target in line.targets
            if isinstance(target, ast.Name) and re.match(r"_[A-Z][a-z]", target.id)
        }

    def visit_Name(self, node: ast.Name) -> ast.expr:
        return copy.deepcopy(self.aliases.get(node.id, node))


@dataclass
class Item:
    """A public class or function."""

    node: Named
    module: str  # the module in GROUPS
    file: Path  # the file with the code
    short: str  # the module to import it from

    @property
    def is_class(self) -> bool:
        return isinstance(self.node, ast.ClassDef)

    @property
    def link(self) -> str:
        if self.is_class:
            return self.node.name
        return f"{function_page(self.module)}#{anchor(self.node.name)}"


def function_page(module: str) -> str:
    return "Functions-" + module.replace(".", "-")


class Wiki:
    """All public classes and functions of the package, and the pages about them."""

    def __init__(self, root: Path = ROOT) -> None:
        self.root = root
        self.source = root / "src" / PACKAGE
        modules = [module for _, names in GROUPS.values() for module in names]
        self.docs = {
            module: read_doc(self.parse(self.path(module))) for module in modules
        }
        self.items = {module: list(self.find_items(module)) for module in modules}
        self.by_name: dict[str, list[Item]] = {}
        for items in self.items.values():
            for item in items:
                self.by_name.setdefault(item.node.name, []).append(item)

    def path(self, module: str) -> Path:
        path = self.source / module.replace(".", "/")
        return path / "__init__.py" if path.is_dir() else path.with_suffix(".py")

    def parse(self, path: Path) -> ast.Module:
        tree = ast.parse(path.read_text("utf-8"))
        return ExpandAliases(tree).visit(tree)

    @staticmethod
    def exported(tree: ast.Module) -> list[str]:
        """The names in `__all__`."""
        for line in tree.body:
            if isinstance(line, ast.Assign) and ast.unparse(line.targets[0]) == (
                "__all__"
            ):
                return list(ast.literal_eval(line.value))
        return []

    def find_items(self, module: str) -> Iterator[Item]:
        path = self.path(module)
        tree = self.parse(path)
        parent = module.rpartition(".")[0]
        exported = self.exported(self.parse(self.path(parent))) if parent else []
        for node in filter(is_public, tree.body):
            short = parent if node.name in exported else module
            yield Item(node, module, path, short)
        # Public names from an internal module, such as load_normalizer.
        for line in tree.body:
            if not isinstance(line, ast.ImportFrom) or not line.level:
                continue
            if not (line.module or "").startswith("_"):
                continue
            wanted = {name.name for name in line.names} & set(self.exported(tree))
            internal = path.with_name(f"{line.module}.py")
            for node in filter(is_public, self.parse(internal).body):
                if node.name in wanted:
                    yield Item(node, module, internal, module)

    def prose(self, text: str, item: Item | None, links: dict[str, str]) -> str:
        """Escape a text for Markdown, except the code in it.

        A name in backticks becomes a link if it is one of `links`, or a public class
        or function with only one possible page.
        """
        result = []
        for part in re.split(r"(``.+?``|`[^`]+`)", text, flags=re.DOTALL):
            if not part.startswith("`"):
                part = html.escape(part, quote=False)
                result.append(unwrap(re.sub(r"([*\[\]])", r"\\\1", part)))
                continue
            part = unwrap(part)
            name = part.strip("`").removesuffix("()")
            found = self.by_name.get(name, [])
            if name in links:
                part = f"[{part}]({links[name]})"
            elif len(found) == 1 and (item is None or found[0].node is not item.node):
                part = f"[{part}]({found[0].link})"
            result.append(part)
        return "".join(result)

    def import_line(self, item: Item) -> str:
        code = f"{GITHUB}/{item.file.relative_to(self.root).as_posix()}"
        return (
            f"```python\nfrom {PACKAGE}.{item.short} import {item.node.name}\n```\n\n"
            f"[Code]({code})"
        )

    def example(self, item: Item) -> list[str]:
        path = self.root / f"docs/examples/{item.node.name}.py"
        if not path.exists():
            return []
        return [f"**Example**\n\n```python\n{path.read_text('utf-8').strip()}\n```"]

    def details(
        self,
        doc: Docstring,
        arguments: list[Argument],
        item: Item,
        links: dict[str, str],
        section: str = "Args",
    ) -> list[str]:
        """The table of the arguments, then what is returned and raised."""

        def prose(text: str) -> str:
            return self.prose(text, item, links)

        described = dict(doc.entries.get(section, []))
        rows = []
        for argument in arguments:
            if argument.name in ("*", "/"):
                continue
            kind = argument.annotation
            default = "" if argument.name.startswith("*") else "required"
            if argument.default is not None:
                default = f"`{ast.unparse(argument.default)}`"
            rows.append(
                [
                    f"`{argument.name}`",
                    "" if kind is None else f"`{ast.unparse(kind)}`",
                    default,
                    prose(described.pop(argument.name, "")),
                ]
            )
        if described:
            raise ValueError(f"{item.node.name}: no argument {', '.join(described)}")
        title = "Argument" if section == "Args" else "Field"
        blocks = [table([title, "Type", "Default", "Description"], rows)] * bool(rows)
        if "Returns" in doc.blocks:
            blocks.append(f"**Returns:** {prose(doc.blocks['Returns'])}")
        if raised := doc.entries.get("Raises"):
            lines = [f"- `{name}`: {prose(text)}" for name, text in raised]
            blocks.append("**Raises:**\n\n" + "\n".join(lines))
        if "Ref" in doc.blocks:
            blocks.append(f"**Reference:** {prose(doc.blocks['Ref'])}")
        return blocks

    def base(self, item: Item) -> Item | None:
        """The base class from this package."""
        assert isinstance(item.node, ast.ClassDef)
        for base in map(ast.unparse, item.node.bases):
            if base in self.by_name:
                return self.by_name[base][0]
        return None

    @staticmethod
    def methods(item: Item) -> list[Function]:
        return [
            node
            for node in item.node.body
            if isinstance(node, Function) and is_public(node)
        ]

    def class_page(self, item: Item) -> list[str]:
        node = item.node
        assert isinstance(node, ast.ClassDef)
        doc, methods, base = read_doc(node), self.methods(item), self.base(item)
        inherited = []
        if base is not None:
            own = {method.name for method in methods}
            inherited = [m for m in self.methods(base) if m.name not in own]
        links = {method.name: f"#{anchor(method.name)}" for method in methods}
        if base is not None:
            links |= {m.name: f"{base.link}#{anchor(m.name)}" for m in inherited}

        def prose(text: str) -> str:
            return self.prose(text, item, links)

        blocks = [self.import_line(item)]
        if base is not None:
            blocks.append(f"Based on [`{base.node.name}`]({base.link}).")
        if any(has_decorator(method, "abstractmethod") for method in methods):
            blocks.append("An abstract class: use one of the classes based on it.")
        blocks += [prose(doc.text), *self.example(item), "## Constructor"]
        if has_decorator(node, "dataclass"):
            fields = read_dataclass_fields(node)
            blocks.append(show_signature(node.name, fields))
            blocks += self.details(doc, fields, item, links, "Attributes")
        else:
            init = next(
                line
                for line in node.body
                if isinstance(line, Function) and line.name == "__init__"
            )
            init_doc, arguments = read_doc(init), read_arguments(init, True)
            blocks += [show_signature(node.name, arguments), prose(init_doc.text)]
            blocks += self.details(init_doc, arguments, item, links)
        rows = [
            [f"[`{m.name}`]({links[m.name]})", prose(read_doc(m).summary)]
            for m in methods
        ]
        for method in inherited:
            assert base is not None
            source = f"From [`{base.node.name}`]({base.link})."
            text = f"{prose(read_doc(method).summary)} {source}"
            rows.append([f"[`{method.name}`]({links[method.name]})", text])
        if rows:
            blocks.append("## Methods and properties")
            blocks.append(table(["Name", "Description"], rows))
        for method in methods:
            own_links = {k: v for k, v in links.items() if k != method.name}
            blocks.append(f"### `{method.name}`")
            blocks += self.method(item, method, own_links)
        return blocks

    def method(self, item: Item, method: Function, links: dict[str, str]) -> list[str]:
        doc, arguments = read_doc(method), read_arguments(method, True)
        if has_decorator(method, "property"):
            assert method.returns is not None
            blocks = [f"Property, `{ast.unparse(method.returns)}`."]
        elif has_decorator(method, "classmethod"):
            name = f"{item.node.name}.{method.name}"
            blocks = [show_signature(name, arguments, method.returns), "Class method."]
        else:
            blocks = [show_signature(method.name, arguments, method.returns)]
        if has_decorator(method, "abstractmethod"):
            blocks.append("Abstract: each class based on this one has its own.")
        blocks.append(self.prose(doc.text, item, links))
        return blocks + self.details(doc, arguments, item, links)

    def function(self, item: Item) -> list[str]:
        assert isinstance(item.node, Function)
        doc, arguments = read_doc(item.node), read_arguments(item.node)
        return [
            f"## `{item.node.name}`",
            self.import_line(item),
            show_signature(item.node.name, arguments, item.node.returns),
            self.prose(doc.text, item, {}),
            *self.details(doc, arguments, item, {}),
            *self.example(item),
        ]

    def pages(self) -> dict[str, str]:
        """The text of every page, by file name."""
        pages: dict[str, list[str]] = {}
        home, sidebar = [HOME], ["**[Home](Home)**"]
        for group, (description, modules) in GROUPS.items():
            intros, rows, menu = [], [], []
            for module in modules:
                text = self.docs[module].text
                functions = []
                for item in self.items[module]:
                    name = item.node.name
                    link = f"[`{name}`]({item.link})"
                    summary = self.prose(read_doc(item.node).summary, item, {})
                    rows.append([link, f"`{module}`", summary])
                    menu.append(f"- {link}")
                    if item.is_class:
                        pages[f"{name}.md"] = self.class_page(item)
                    else:
                        functions += self.function(item)
                if functions:
                    pages[f"{function_page(module)}.md"] = [
                        f"Functions of `{PACKAGE}.{module}`.",
                        self.prose(text, None, {}),
                        *functions,
                    ]
                if self.items[module]:  # else the whole text has no other place
                    text = text.split("\n\n")[0]
                text = " ".join(text.split())
                intros.append(f"- `{PACKAGE}.{module}`: {self.prose(text, None, {})}")
            home += [f"## {group}", description, "\n".join(intros)]
            home.append(table(["Name", "Module", "Description"], rows))
            sidebar += [f"**{group}**", "\n".join(menu)]
        pages |= {"Home.md": home, "_Sidebar.md": sidebar, "_Footer.md": [FOOTER]}
        return {
            name: "\n\n".join(block.strip() for block in blocks if block) + "\n"
            for name, blocks in pages.items()
        }


def main() -> None:
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    folder = Path(sys.argv[1])
    folder.mkdir(parents=True, exist_ok=True)
    for name, page in Wiki().pages().items():
        (folder / name).write_text(page, encoding="utf-8")


if __name__ == "__main__":
    main()
