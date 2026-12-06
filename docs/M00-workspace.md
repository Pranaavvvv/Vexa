# M0: Workspace and CI

## Goal

A Cargo workspace that builds and tests on Linux, macOS and Windows; the quality gate and the
unsafe and layering rules encoded as configuration from the first commit.

## Design

- Eight crates under `crates/` with the dependency direction fixed now:
  `core <- index <- engine`, `storage -> core`, `engine -> index + storage`,
  `server / cli / bench / sim -> engine`.
- Lints in `[workspace.lints]`, inherited by every crate (`[lints] workspace = true`).
- Unsafe policy: D002. Layering lint: D003. Toolchain pin: D004.
- Dev environment: Docker image `vexa-dev` (D001), wrapped by `scripts/dev.sh` and `scripts/dev.ps1`.
- `scripts/check.sh` is the single definition of the quality gate; CI runs the same commands.

## Files

`Cargo.toml`, `rust-toolchain.toml`, `rustfmt.toml`, `clippy.toml`, `crates/vexa-{core,index}/clippy.toml`,
`deny.toml`, `.gitignore`, `.gitattributes`, `LICENSE`, `crates/*/`, `docker/dev.Dockerfile`,
`scripts/{check.sh,dev.sh,dev.ps1}`, `.github/workflows/{ci.yml,nightly.yml}`, `README.md`,
`PLAN.md`, `docs/{DECISIONS.md,BUGS-CAUGHT.md,M00-workspace.md}`.

## Tests

One smoke test per library crate (crate version constant is set). Real tests start in M1.

## How to verify

```sh
scripts/dev.sh scripts/check.sh --full
```

## Measured results

None; M0 has no performance-relevant code.

## Known limitations

- CI has not run yet: the repository is not pushed (rule 7). The workflows are checked only
  by reading them until the first push.
- The Linux job runs on the GitHub runner directly rather than in the `vexa-dev` image; both use
  the toolchain pinned in `rust-toolchain.toml`.
