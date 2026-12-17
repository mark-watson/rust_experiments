#!/bin/sh
# Executes make targets with a stub `cargo` (prints argv, one per line) and
# asserts the exact arguments the program would receive:
# - default TOPIC/MODEL (incl. literal $500)
# - MODEL defaults to $FIREWORKS_MODEL when set; MODEL= overrides both
# - TOPIC with apostrophe/$/? reaches the program intact
# - `make run` prompt-for-topic behaviour (no --topic passed)
set -eu

# Start clean: an outer `make test` exports TOPIC/MODEL to this script, and
# env-origin variables beat "?=" in the inner makes below.
unset TOPIC MODEL FIREWORKS_MODEL ROUNDS

ROOT=$(CDPATH= cd -- "$(dirname -- "$0")/.." && pwd)
STUB=$(mktemp -d)
trap 'rm -rf "$STUB"' EXIT INT TERM
printf '#!/bin/sh\nprintf "%%s\\n" "$@"\n' > "$STUB/cargo"
chmod +x "$STUB/cargo"

fail() {
    echo "FAIL: $1" >&2
    echo "--- cargo argv ---" >&2
    printf '%s\n' "$2" >&2
    exit 1
}

# $1 = exact argv line expected, $2 = captured argv output
check_arg() {
    if ! printf '%s\n' "$2" | grep -Fxq -- "$1"; then
        fail "expected argv line: $1" "$2"
    fi
}

check_no_arg() {
    if printf '%s\n' "$2" | grep -Fxq -- "$1"; then
        fail "unexpected argv line: $1" "$2"
    fi
}

run_make() {
    PATH="$STUB:$PATH" make -C "$ROOT" -s "$@"
}

out=$(run_make example)
check_arg "Let us plan a 3-day weekend trip together on a \$500 budget." "$out"
check_arg "accounts/fireworks/models/deepseek-v4p1-flash-1214" "$out"
check_arg "--no-interactive" "$out"

out=$(FIREWORKS_MODEL=env-model-xyz PATH="$STUB:$PATH" make -C "$ROOT" -s example)
check_arg "env-model-xyz" "$out"
check_no_arg "accounts/fireworks/models/deepseek-v4p1-flash-1214" "$out"

out=$(MODEL=cli-model FIREWORKS_MODEL=env-model-xyz PATH="$STUB:$PATH" make -C "$ROOT" -s example)
check_arg "cli-model" "$out"
check_no_arg "env-model-xyz" "$out"

out=$(run_make example TOPIC="It's a \$\$500 test?")
check_arg "It's a \$500 test?" "$out"

out=$(run_make run)
check_arg "--model" "$out"
check_no_arg "--topic" "$out"

echo "check_makefile: OK"
