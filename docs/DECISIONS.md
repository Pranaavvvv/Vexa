# Design decisions

Each entry: decision, alternatives considered, and why. Numbered in the order made.

## D001: Develop and verify in a Docker `rust:1-bookworm` container

- **Decision:** All builds, tests, Miri, fuzzing and benchmarks run in `vexa-dev`
  (`docker/dev.Dockerfile`: `rust:1-bookworm` + rustfmt, clippy, cargo-deny, cargo-audit),
  started through `scripts/dev.sh` / `scripts/dev.ps1`. `target/` and the cargo registry
  live in named Docker volumes, not the bind mount.
- **Alternatives:** an Ubuntu WSL2 distro; native Windows toolchain.
- **Why:** The host has Docker but no Rust toolchain and no general-purpose WSL distro. A
  container gives a reproducible Linux environment matching CI's Linux job. Keeping `target/`
  off the Windows bind mount avoids very slow builds and mixing Windows and Linux artifacts.
- **Cost:** Docker Desktop on Windows runs a VM. Benchmark results produced there are labelled
  as such; headline numbers should come from native Linux where possible.

## D002: Unsafe-code policy

- **Decision:** Workspace lint `unsafe_code = "deny"`. Every crate except `vexa-core` and
  `vexa-storage` also declares `#![forbid(unsafe_code)]` at its root, which cannot be
  overridden. In those two crates exactly one module each may opt in with
  `#[allow(unsafe_code)]`: `vexa-core::simd` (intrinsics behind runtime CPU detection) and
  `vexa-storage::mmap` (memory mapping). `clippy::undocumented_unsafe_blocks` and
  `clippy::multiple_unsafe_ops_per_block` are `deny`, so every unsafe operation sits in its own
  block with a `// SAFETY:` comment. `unsafe_op_in_unsafe_fn` is `deny`.
- **Alternatives:** `forbid` workspace-wide (then no module can opt in at all, because `forbid`
  cannot be relaxed by an inner `allow`); a separate tiny crate per unsafe module.
- **Why:** `deny` + module-level `allow` keeps the unsafe surface to two named modules that can be
  grepped, reviewed, differential-tested against safe code, and run under Miri. A reviewer can
  verify the policy with `grep -rn "allow(unsafe_code)" crates/`.

## D003: Layering enforced by clippy, not just convention

- **Decision:** `vexa-core` and `vexa-index` carry their own `clippy.toml` that disallows
  `std::fs`, `std::net` types and functions, and `SystemTime::now` / `Instant::now`.
- **Alternatives:** convention plus code review only.
- **Why:** The rule "core and index never do I/O, and core logic never reads the wall clock"
  is what makes the index deterministic and testable without a filesystem. A lint makes it a
  build failure instead of a review comment. (Clippy reads the `clippy.toml` nearest the crate,
  so those files repeat the workspace settings.)

## D004: Toolchain pin, edition, profiles

- **Decision:** `rust-toolchain.toml` pins `1.100.1` (the version in `rust:1-bookworm` at project
  start), edition 2024, resolver 3. Release profile: `lto = "thin"`, `codegen-units = 1`,
  `debug = "line-tables-only"` (symbols for flamegraphs without bloating the binary).
- **Alternatives:** floating `stable`.
- **Why:** Benchmarks and clippy results must be reproducible; a floating toolchain changes
  codegen and lints underneath stored results. Bumping is a deliberate commit.

## D005: No third-party dependencies in M0

- **Decision:** The M0 skeleton uses only path dependencies between workspace crates. Each external
  crate is added in the milestone that first needs it, after checking its latest version, and
  recorded here.
- **Why:** Rule 11 (few, well-known crates, each justified when added).

## D006: License

- **Decision:** MIT.
- **Why:** Simple and permissive for a portfolio project. Easy to change while there are no
  outside contributors.
