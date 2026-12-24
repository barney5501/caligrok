"""Change the values of a TOML model file and leave everything else as it was.

tomlkit replaces a value where it stands and keeps its comment. When it adds or removes a
key or a table it moves or drops the comments around it, so those are done on the lines.
"""

from __future__ import annotations

import re
import tomllib
from typing import Any

import tomli_w
import tomlkit
from tomlkit.items import AoT, Array, InlineTable

Path = tuple[Any, ...]  # keys, and the index after the name of an array of tables


def edit_text(text: str, old: dict[str, Any], new: dict[str, Any]) -> str:
    """Return `text` changed by the difference between `old` and `new`.

    Both are JSON-mode dumps of the model: `old` of what `text` holds now.
    """
    if not text.endswith("\n"):
        text += "\n"
    edit = _Edit(text)
    edit.table((), _without_none(old), _without_none(new))
    return edit.result()


def _without_none(value: Any) -> Any:
    """TOML has no null: a value that is None is a key that is absent."""
    if isinstance(value, dict):
        return {k: _without_none(v) for k, v in value.items() if v is not None}
    if isinstance(value, list):
        return [_without_none(v) for v in value]
    return value


def _without_defaults(value: Any) -> Any:
    """Keep defaults the schema adds by itself out of a newly written table."""
    if isinstance(value, dict):
        return {
            k: _without_defaults(v)
            for k, v in value.items()
            if not (k == "loc" and "kind" in value and v == 0)
        }
    if isinstance(value, list):
        return [_without_defaults(v) for v in value]
    return value


# --- where each table starts ---------------------------------------------------

class _Section:
    def __init__(self, path: Path, start: int, header: int) -> None:
        self.path = path
        self.start = start  # its first comment or blank line above the header
        self.header = header
        self.end = header + 1  # where the next section starts


_TOKEN = re.compile(
    r'"""(?:\\.|[^\\])*?"""|\'\'\'.*?\'\'\'|"(?:\\.|[^"\\\n])*"|\'[^\'\n]*\'|#[^\n]*|[\[\]{}]',
    re.DOTALL,
)


def _header_lines(text: str) -> list[int]:
    """Lines that open a table: a `[` that starts a line outside every value."""
    found: list[int] = []
    depth = 0
    for match in _TOKEN.finditer(text):
        token = match[0]
        if token in "[{":
            line_start = text.rfind("\n", 0, match.start()) + 1
            if depth == 0 and token == "[" and not text[line_start : match.start()].strip():
                found.append(text.count("\n", 0, match.start()))
            depth += 1
        elif token in "]}":
            depth -= 1
    return found


def _header_keys(line: str) -> tuple[list[str], bool]:
    node: Any = tomllib.loads(line)
    keys: list[str] = []
    while node:
        if isinstance(node, list):
            node = node[0]
            continue
        ((key, node),) = node.items()
        keys.append(key)
    return keys, line.strip().startswith("[[")


def _sections(lines: list[str]) -> list[_Section]:
    sections: list[_Section] = []
    latest: dict[Path, int] = {}  # array of tables -> index of its latest element
    for header in _header_lines("".join(lines)):
        keys, is_array = _header_keys(lines[header])
        path: Path = ()
        for i, key in enumerate(keys):
            path += (key,)
            if is_array and i == len(keys) - 1:
                latest[path] = latest.get(path, -1) + 1
            if path in latest:
                path += (latest[path],)
        start = header
        floor = sections[-1].header + 1 if sections else 0
        while start > floor and lines[start - 1].strip()[:1] in ("", "#"):
            start -= 1
        if sections:
            sections[-1].end = start
        sections.append(_Section(path, start, header))
    if sections:
        sections[-1].end = len(lines)
    return sections


# --- writing new lines ----------------------------------------------------------

def _key(key: str) -> str:
    return tomli_w.dumps({key: 0}).rsplit(" = ", 1)[0]


def _header(path: Path, is_array: bool = False) -> str:
    name = ".".join(_key(part) for part in path if isinstance(part, str))
    return f"[[{name}]]\n" if is_array else f"[{name}]\n"


def _block(path: Path, value: dict[str, Any], is_array: bool = False) -> str:
    plain = {k: v for k, v in value.items() if not isinstance(v, dict)}
    tables = {k: v for k, v in value.items() if isinstance(v, dict)}
    blocks = []
    if is_array or plain or not tables:
        blocks.append(_header(path, is_array) + tomli_w.dumps(plain))
    blocks += [_block((*path, key), table) for key, table in tables.items()]
    return "\n".join(blocks)


def _inline(value: Any) -> Any:
    if isinstance(value, dict):
        table = tomlkit.inline_table()
        for key, item in value.items():
            table[key] = _inline(item)
        return table
    if isinstance(value, list):
        array = tomlkit.array()
        for item in value:
            array.append(_inline(item))
        return array
    return value


def _replace_array(array: Array, value: list[Any]) -> None:
    """Change an array element by element, which keeps its layout and comments."""
    for i in range(min(len(array), len(value))):
        if isinstance(array[i], Array) and isinstance(value[i], list):
            _replace_array(array[i], value[i])
        elif array[i] != value[i]:
            array[i] = _inline(value[i])
    while len(array) > len(value):
        del array[len(array) - 1]
    for item in value[len(array) :]:
        array.append(_inline(item))


# --- the difference -------------------------------------------------------------

def _likeness(old: dict[str, Any], new: dict[str, Any]) -> int:
    if old == new:
        return 100
    if old["type"] != new["type"]:
        return 0
    same = ("fields",) if old["type"] == "gaussian_copula" else ("target",)
    return 10 if all(old.get(k) == new.get(k) for k in same) else 1


def _align(old: list[dict[str, Any]], new: list[dict[str, Any]]) -> dict[int, int]:
    """Which new relationship each old one became, without changing their order."""
    best = [[0] * (len(new) + 1) for _ in range(len(old) + 1)]
    for i in reversed(range(len(old))):
        for j in reversed(range(len(new))):
            score = _likeness(old[i], new[j])
            best[i][j] = max(best[i + 1][j], best[i][j + 1], score + best[i + 1][j + 1] if score else 0)
    pairs: dict[int, int] = {}
    i = j = 0
    while i < len(old) and j < len(new):
        score = _likeness(old[i], new[j])
        if score and best[i][j] == score + best[i + 1][j + 1]:
            pairs[i] = j
            i, j = i + 1, j + 1
        elif best[i][j] == best[i + 1][j]:
            i += 1
        else:
            j += 1
    return pairs


class _Edit:
    def __init__(self, text: str) -> None:
        self.document = tomlkit.parse(text)
        self.paths = [s.path for s in _sections(text.splitlines(keepends=True))]
        # Done after tomlkit's changes, on the lines.
        self.removed: list[Path] = []
        self.keys: dict[Path, dict[str, Any]] = {}
        self.tables: list[tuple[Path, dict[str, Any], bool, Path | None]] = []

    def has_section(self, path: Path) -> bool:
        return any(p[: len(path)] == path for p in self.paths)

    def lookup(self, path: Path) -> Any:
        node: Any = self.document
        for part in path:
            try:
                node = node[part]
            except (KeyError, IndexError):
                return None
        return node

    def inside_a_value(self, path: Path) -> bool:
        """True where the file writes `path` as `key = {...}` or `key = [...]`."""
        return any(
            isinstance(self.lookup(path[:i]), (InlineTable, Array)) for i in range(1, len(path) + 1)
        )

    def table(self, path: Path, old: dict[str, Any], new: dict[str, Any]) -> None:
        for key in old:
            if key not in new:
                self.remove((*path, key))
        for key, value in new.items():
            at = (*path, key)
            if key not in old:
                self.add(at, value)
            elif old[key] == value:
                continue
            elif isinstance(value, dict) and isinstance(old[key], dict):
                self.table(at, old[key], value)
            elif key == "dependencies" and len(path) == 2:
                self.dependencies(at, old[key], value)
            else:
                self.set(at, value)

    def remove(self, path: Path) -> None:
        if self.has_section(path):
            self.removed.append(path)
            return
        parent = self.lookup(path[:-1])
        if parent is not None and path[-1] in parent:
            del parent[path[-1]]

    def set(self, path: Path, value: Any) -> None:
        parent = self.lookup(path[:-1])
        if path[-1] not in parent:  # the file relied on the default
            self.add(path, value)
        elif isinstance(parent[path[-1]], Array) and isinstance(value, list):
            _replace_array(parent[path[-1]], value)
        else:
            parent[path[-1]] = _inline(value)

    def add(self, path: Path, value: Any) -> None:
        parent_path, key = path[:-1], path[-1]
        if self.inside_a_value(parent_path):
            self.lookup(parent_path)[key] = _inline(_without_defaults(value))
        elif isinstance(value, dict):
            self.tables.append((path, _without_defaults(value), False, None))
        elif self.has_section(parent_path):
            self.keys.setdefault(parent_path, {})[key] = value
        else:  # dotted keys
            self.lookup(parent_path)[key] = _inline(value)

    def dependencies(self, path: Path, old: list[Any], new: list[Any]) -> None:
        written = self.lookup(path)
        if isinstance(written, Array) and len(written):  # `dependencies = [{...}]`
            self.lookup(path[:-1])[path[-1]] = _inline(_without_defaults(new))
            return
        pairs = _align(old, new)
        for i, j in pairs.items():
            self.table((*path, i), old[i], new[j])
        for i in range(len(old)):
            if i not in pairs:
                self.remove((*path, i))
        kept = {j: i for i, j in pairs.items()}
        added = [j for j in range(len(new)) if j not in kept]
        if added and written is not None and not isinstance(written, AoT):  # `dependencies = []`
            del self.lookup(path[:-1])[path[-1]]
        for j in added:
            following = next((kept[k] for k in range(j + 1, len(new)) if k in kept), None)
            before = None if following is None else (*path, following)
            self.tables.append((path, _without_defaults(new[j]), True, before))

    # --- the lines ---------------------------------------------------------

    def result(self) -> str:
        lines = tomlkit.dumps(self.document).splitlines(keepends=True)
        sections = _sections(lines)
        dropped: set[int] = set()
        inserted: dict[int, list[str]] = {}

        def within(path: Path) -> list[_Section]:
            return [s for s in sections if s.path[: len(path)] == path]

        for path in self.removed:
            for section in within(path):
                # Comments above a removed table stay; blank lines go with it.
                commented = any(lines[i].strip() for i in range(section.start, section.header))
                dropped.update(range(section.header if commented else section.start, section.end))

        for path, keys in self.keys.items():
            own = next((s for s in sections if s.path == path), None)
            if own is None:  # only its sub-tables have headers
                position = within(path)[0].start
                inserted.setdefault(position, []).append("\n" + _header(path) + tomli_w.dumps(keys))
                continue
            position = own.end
            while position > own.header + 1 and lines[position - 1].strip()[:1] in ("", "#"):
                position -= 1
            inserted.setdefault(position, []).append(tomli_w.dumps(keys))

        for path, value, is_array, before in self.tables:
            if before:
                position = within(before)[0].start
            else:
                near = path if is_array else path[:-1]
                while near and not within(near):
                    near = near[:-1]
                position = within(near)[-1].end if near else len(lines)
            inserted.setdefault(position, []).append("\n" + _block(path, value, is_array))

        out: list[str] = []
        for i in range(len(lines) + 1):
            out += inserted.get(i, [])
            if i < len(lines) and i not in dropped:
                out.append(lines[i])
        return "".join(out)
