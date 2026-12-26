# AGENTS.md

Smooth Fades is a community plugin for Music Assistant, an async Python server that plays music on
the user's own speakers. The README says what it does, how it works and how to test it.

## How the code is laid out

- `smooth_fades/__init__.py` holds the plugin and its options.
- `smooth_fades/fades.py` holds the fades, the same for every version of the server.
- `smooth_fades/hooks.py` puts the fades in place of functions of the server and takes them away.
- `smooth_fades/versions/` holds a module per version of the server, with a changed copy of its
  `_run_playback`, and the checksums that decide which one fits. Keep the copy in the shape of the
  original and put everything that can be shared in `fades.py`.
- `scripts/port.py` makes the module for a new version of the server from the newest one.
- `tests/` checks the files and loads the plugin in a real server. `tests/server/` tests the fades
  and runs in the repository of the server.

## Rules

- A module in `versions/` only runs on the server code it was made from. Never loosen the checksums;
  add a module, and drop the oldest once three minor versions are supported.
- The plugin contacts no service, reads no user data, and never writes into its own folder. The
  [community catalog rules](https://github.com/music-assistant/.github/blob/main/COMMUNITY_CATALOG_RULES.md)
  apply to every release.
- Never block the event loop; wrap blocking calls in `asyncio.to_thread`.
- `uv run pytest`, `scripts/server_tests.sh`, `uv run ruff check .`, `uv run ruff format .`,
  `uv run mypy` and `uv run codespell` must pass.
- Follow the server's code style: Sphinx docstrings with `:param:`, the summary of a multi-line
  docstring on the line after the quotes, comments only where the code is not obvious.
- Change the server pin in `pyproject.toml` only with `scripts/server_pin.py`.
