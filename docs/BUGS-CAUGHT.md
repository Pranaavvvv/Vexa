# Bugs caught

Real bugs found during development, especially by the crash simulator, property tests, fuzzing
and Miri. Each entry: symptom, root cause, fix, and the test that now guards it.

## B001: Recovery refused to open after a crash while creating a WAL file (found in M4 by the crash simulator)

- **Symptom:** a 40-seed crash sweep (`VEXA_CRASH_SEEDS=40`) failed at seed 15, crash at
  filesystem op 8: `corrupt file /db/wal-0000000000000001.log: bad header`. The 6-seed default
  sweep had passed.
- **Root cause:** the crash hit the fsync of a new WAL file's header. The simulator kept a torn,
  garbled prefix of the unsynced header. Replay treated a short header in the last file as a
  torn write but a full-length garbled header as corruption, although both mean the same thing:
  the header is fsynced before any record is written, so no record in that file was ever
  acknowledged.
- **Fix:** replay removes the last WAL file when its header is short or invalid **and** no
  valid record follows it; a valid record after a bad header is still reported as corruption
  (bit rot, not a torn write). The file is removed rather than truncated to zero bytes, so a
  zero-length file can never end up in the middle of the log. (commit `m4: ...`)
- **Guarded by:** `wal::tests::header_only_and_torn_header` (both cases), and the crash sweeps
  in `crates/vexa-sim/tests/crash.rs`.

<!-- Template
## B001: <short title> (found in Mnn by <test / tool>)
- **Symptom:**
- **Root cause:**
- **Fix:** (commit)
- **Guarded by:**
-->
