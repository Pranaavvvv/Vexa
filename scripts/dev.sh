#!/usr/bin/env bash
# Run a command inside the Vexa dev container (D001).
#   scripts/dev.sh                     interactive shell
#   scripts/dev.sh scripts/check.sh    quality gate
# target/ and the cargo registry live in named volumes: a bind-mounted target
# directory on Windows/macOS is very slow and would mix host and Linux artifacts.
set -euo pipefail
root="$(cd "$(dirname "$0")/.." && pwd)"
docker image inspect vexa-dev >/dev/null 2>&1 || docker build -t vexa-dev -f "$root/docker/dev.Dockerfile" "$root/docker"
tty=(); [[ -t 0 && -t 1 ]] && tty=(-it)
exec docker run --rm "${tty[@]}" \
  -v "$root:/work" \
  -v vexa-target:/work/target \
  -v vexa-cargo-registry:/usr/local/cargo/registry \
  -w /work vexa-dev "${@:-bash}"
