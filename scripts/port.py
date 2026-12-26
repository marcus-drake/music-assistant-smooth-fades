"""
Make the fades fit another version of the server.

The playback loop of the server is one long function, of which smooth_fades/versions holds a changed
copy per version. This takes the newest copy, merges in what changed in the server since, and writes
the copy for the new version with its checksums. Run it from the root of the repository:

    uv run python scripts/port.py 2.12.0

It stops at what it cannot merge, marked in the new file. Run all tests on the new version before a
release: a merge without conflicts is no proof that the fades still work.
"""

import ast
import hashlib
import re
import subprocess
import sys
import tempfile
import textwrap
import urllib.request
from pathlib import Path

VERSIONS = Path(__file__).parents[1] / "smooth_fades" / "versions"
VERSION = re.compile(r"\d+\.\d+\.\d+(?:b\d+|rc\d+|\.dev\d+)?")
SOURCE = (
    "https://raw.githubusercontent.com/music-assistant/server/{}/"
    "music_assistant/providers/sendspin/{}.py"
)
FUNCTION = "_run_playback"
# an entry of _SUPPORTED: the version, the two checksums and the module
ENTRY = re.compile(r'    # (\S+)\n    \(\n        "(\w+)",\n        "(\w+)",\n    \): "(\w+)",\n')


def main() -> int:
    """Add the server version given on the command line and return the exit code."""
    if len(sys.argv) != 2 or not VERSION.fullmatch(sys.argv[1]):
        print(__doc__)
        return 2
    version = sys.argv[1]
    index = VERSIONS / "__init__.py"
    entries = ENTRY.findall(index.read_text(encoding="utf-8"))
    playback, player = _download(version, "playback"), _download(version, "player")
    checksums = (_checksum(playback), _checksum(_function(player, "play_media")))
    if known := next((entry for entry in entries if entry[1:3] == checksums), None):
        print(f"{version} has the Sendspin code of {known[0]}, which {known[3]}.py supports")
        return 0

    base_version, _, _, module = entries[-1]
    base = _download(base_version, "playback")
    conflicts = 0
    if _function(base, FUNCTION) != _function(playback, FUNCTION):
        ours = (VERSIONS / f"{module}.py").read_text(encoding="utf-8")
        module = "v" + version.replace(".", "_")
        merged, conflicts = _merge(ours, base, playback)
        merged = merged.replace(f"Music Assistant {base_version}", f"Music Assistant {version}", 1)
        (VERSIONS / f"{module}.py").write_text(merged, encoding="utf-8")
        print(f"wrote {module}.py with {conflicts} conflicts")
    entry = f'    # {version}\n    (\n        "{checksums[0]}",\n        "{checksums[1]}",\n'
    content = index.read_text(encoding="utf-8")
    content = content.replace("\n}\n", f'\n{entry}    ): "{module}",\n}}\n', 1)
    index.write_text(content, encoding="utf-8")
    print(f"added {version}; now run: uv run ruff check --fix . && uv run ruff format .")
    return 1 if conflicts else 0


def _merge(ours: str, base: str, theirs: str) -> tuple[str, int]:
    """
    Merge what changed in the server into the changed copy.

    :param ours: The module with the copy that was made from the base.
    :param base: The playback.py of the server the copy was made from.
    :param theirs: The playback.py of the new server.
    :return: The module for the new server, and the number of conflicts in it.
    """
    copy = _function(ours, FUNCTION)
    header = ours[: ours.index(copy)]
    # the copy names what the server's module holds through that module
    sides = [
        re.sub(r"\bplayback\.(?=\w)", "", copy).replace("self: SendspinPlaybackSession", "self"),
        *(textwrap.dedent(_function(source, FUNCTION)) for source in (base, theirs)),
    ]
    with tempfile.TemporaryDirectory() as folder:
        files = [Path(folder, name) for name in ("ours.py", "base.py", "theirs.py")]
        for file, side in zip(files, sides, strict=True):
            # the comments for the linter differ
            file.write_text(
                re.sub(r"  # noqa: [\w, ]+$", "", side, flags=re.MULTILINE), encoding="utf-8"
            )
        subprocess.run(  # noqa: S603 - fixed arguments
            [sys.executable, "-m", "ruff", "format", "--quiet", "--line-length=100", *files],
            check=True,
        )
        result = subprocess.run(  # noqa: S603 - fixed arguments
            ["git", "merge-file", "-p", "--diff3", *files],  # noqa: S607
            check=False,
            capture_output=True,
            text=True,
        )
    merged = result.stdout.replace("(self,", "(self: SendspinPlaybackSession,", 1)
    own = {
        name
        for node in ast.parse(theirs).body
        for name in _defined(node)
        if name not in {"SendspinPlaybackSession", "_PendingChunk"}
    }
    merged = re.sub(
        r"(?<![\w.\"'])(" + "|".join(sorted(own)) + r")\b(?!\s*=[^=])", r"playback.\1", merged
    )
    # what the server newly imports for the function; ruff drops what is not used
    imports = [
        ast.unparse(node)
        for node in ast.parse(theirs).body
        if isinstance(node, ast.ImportFrom)
        and node.module != "__future__"
        and any(
            re.search(rf"\b{alias.name}\b", merged) and not re.search(rf"\b{alias.name}\b", header)
            for alias in node.names
        )
    ]
    header = header.replace(
        "\nfrom .. import fades\n", "\n".join(["", *imports, "from .. import fades", ""])
    )
    return header + merged, result.stdout.count("<<<<<<<")


def _defined(node: ast.stmt) -> list[str]:
    """Return the names a statement of a module defines, imports aside."""
    if isinstance(node, ast.ClassDef | ast.FunctionDef | ast.AsyncFunctionDef):
        return [node.name]
    targets = node.targets if isinstance(node, ast.Assign) else [getattr(node, "target", None)]
    return [target.id for target in targets if isinstance(target, ast.Name)]


def _function(source: str, name: str) -> str:
    """Return the source of a function or method, as inspect.getsource does."""
    for node in ast.walk(ast.parse(source)):
        if isinstance(node, ast.AsyncFunctionDef) and node.name == name:
            return "".join(source.splitlines(keepends=True)[node.lineno - 1 : node.end_lineno])
    msg = f"the server has no {name}"
    raise ValueError(msg)


def _checksum(source: str) -> str:
    return hashlib.sha256(source.encode()).hexdigest()


def _download(version: str, module: str) -> str:
    """Return the source of a module of the server's Sendspin provider."""
    with urllib.request.urlopen(SOURCE.format(version, module), timeout=30) as response:  # noqa: S310 - a fixed https address
        content: bytes = response.read()
    return content.decode()


if __name__ == "__main__":
    sys.exit(main())
