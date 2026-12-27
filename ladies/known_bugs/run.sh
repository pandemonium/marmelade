#!/usr/bin/env sh
# Survey the known-bug repros: each should FAIL (parse/type error or crash),
# except the *_ok boundary programs. Prints the status + first error line.
set -u

ROOT_DIR="$(CDPATH= cd -- "$(dirname -- "$0")/../.." && pwd)"
LADY="$ROOT_DIR/target/release/lady"

cargo build -q --release -p marmelade 2>/dev/null || { echo "build failed"; exit 1; }

for dir in "$ROOT_DIR"/ladies/known_bugs/*/; do
  [ -f "$dir/Root.lady" ] || continue
  name="$(basename "$dir")"

  out="$("$LADY" run "$dir" 2>&1)"
  code=$?
  prog="$(printf '%s\n' "$out" | sed -n '/^##TC$/,$p' | sed 1d)"

  if printf '%s\n' "$out" | grep -qiE 'panicked|overflowed'; then
    status="CRASH"; detail="$(printf '%s\n' "$out" | grep -oiE 'panicked at [^ ]*' | head -1)"
  elif printf '%s\n' "$out" | grep -q '^error: '; then
    status="ERR";   detail="$(printf '%s\n' "$out" | grep '^error: ' | head -1 | cut -c1-72)"
  elif [ "$code" -ne 0 ]; then
    status="CRASH"; detail="exit status $code"
  elif [ -n "$prog" ]; then
    status="ok";    detail="$(printf '%s' "$prog" | tr '\n' ' ')"
  else
    status="????";  detail=""
  fi

  printf '%-24s [%s]  %s\n' "$name" "$status" "$detail"
done
