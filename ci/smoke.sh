#!/usr/bin/env sh
# Try an installed or downloaded `lady` the way a new user would: in an empty
# directory outside any checkout, with nothing configured.
# Usage: ci/smoke.sh <path-to-lady> [<program-dir>...]
#
# Each program directory has a Root.lady and an `expected` file, which holds what
# the program prints after its `##TC` line.
set -eu

lady="$(cd -- "$(dirname -- "$1")" && pwd)/$(basename -- "$1")"
shift

work="$(mktemp -d)"
trap 'rm -rf "$work"' EXIT
export MARMELADE_HOME="$work/home"
unset LADY_LIBRARY

"$lady" --version
"$lady" init "$work/hello"
"$lady" check "$work/hello"
"$lady" run "$work/hello" > "$work/output"
grep -q '^Hello from Marmelade$' "$work/output"

for program in "$@"; do
    name="$(basename -- "$program")"
    cp -R "$program" "$work/$name"
    "$lady" run "$work/$name" < /dev/null > "$work/output"
    if grep -q '^##TC' "$work/output"; then
        sed -n '/^##TC/,$p' "$work/output" | sed 1d
    else
        cat "$work/output"
    fi | diff "$program/expected" -
    echo "$name: ok"
done
