#!/bin/sh
# Run the tests of the fades. They use the test helpers of the server's Sendspin provider, which
# only its repository holds, so this fetches the server version of pyproject.toml into .server.
set -eu
cd "$(dirname "$0")/.."
version=$(sed -nE 's|.*music-assistant/server@([^"]+)".*|\1|p' pyproject.toml)
if [ "$(cat .server/.version 2>/dev/null)" != "$version" ]; then
    rm -rf .server
    git clone --quiet --depth 1 --branch "$version" \
        https://github.com/music-assistant/server .server
    echo "$version" > .server/.version
fi
cp tests/server/test_*.py .server/tests/providers/sendspin/
repository=$PWD
cd .server
PYTHONPATH="$repository" exec uv run --project "$repository" --no-sync \
    python -m pytest tests/providers/sendspin/test_fades.py "$@"
