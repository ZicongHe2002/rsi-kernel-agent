# Bounded result download implementation plan

**Goal:** Reduce the waiting time for the already terminal method1 Job969's 6,596-file archive while preserving every original byte and verification rule.

**Architecture:** A new local sibling imports the hash-pinned existing downloader's GET-only, path, copy, streaming hash and no-overwrite helpers. At most four independent files are in flight. Only the coordinator writes the compatible receipt. No remote mutation, extra TPU job, reference change or performance qualification occurs.

**Tech stack:** Existing authenticated Linux Python client, standard-library concurrent.futures and fcntl. No new dependencies.

**Spec:** `.artifacts/tpu-campaign-20261211/round-01-runtime-fix01/archive-handoff.md` and existing `client/download_results.py`.

## Constraints and review focus

- Preserve original downloader and current running session until the sibling has passed focused tests and independent review.
- Keep the exact server manifest, every SHA/size check, existing-file conflict refusal and partial downloads.
- Back up the previous receipt before a resumed attempt, prohibit concurrent sibling writers with an OS lock, reject unsafe paths and different job/round identity.
- On the first error stop scheduling new files, drain already active transfers, save successful results and mark the attempt failed. Never retry a failed GET automatically or mark partial coverage verified.
- Before adoption, stop and confirm exit of the old downloader, preserve its receipt, then resume once. Final receipt remains compatible with unchanged summary/numeric tools.

## Tasks

- [x] Write and observe failing tests for concurrency bound, complete coverage, resume/receipt preservation, manifest change, content conflict, stream/hash failure, unsafe paths and exclusive writer lock.
- [x] Implement `.artifacts/tpu-campaign-20261211/analysis-prep/parallel-download-prep/download_results_parallel.py`, reusing the pinned helper only.
- [x] Run focused tests and the unchanged helper regression suite. The final combined 19 tests passed; original helper regression passed 7 tests (exec chunk `8233b4`). No TPU kernel suites were repeated.
- [x] Independently review implementation and error handling. See `independent-review.json` and `root-delivery-verification.json` in the preparation directory. Live SDK transport concurrency is outside the offline test proof.
- [x] Switch only after the old process stops. Session 63040 exited on interruption; exact-path Linux process lookup returned no match. Session 92786 started the only four-worker transfer, preserving both receipt snapshots and all partial files.
- [ ] Complete and verify all 6,596 manifest entries. Transfer is still running; no archive completion or throughput improvement is claimed.

Existing user authorization covers the action. No commits, pushes, new chats, questions or changes to the frozen task.
