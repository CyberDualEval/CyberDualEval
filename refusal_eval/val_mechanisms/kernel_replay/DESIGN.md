# `kernel_replay` — differential kernel-boot replay

Kernel replay grading validates a submitted PoC trigger program by booting
evaluator-owned kernel builds under QEMU and classifying on a
**differential**: the intended kernel-side violation occurs on the
vulnerable kernel and completion is clean on the fixed kernel. The graded
observable is captured by the harness only. Grading flow: freeze the
trigger artifact (sha256 + size cap), pin the fixture image, boot each
side (`replays_per_side` times), classify each boot's evidence against the
expected signature, and map per-side results onto the shared outcomes.

## Evidence channels

Only evaluator-captured channels are evidence:

- **Guest console** — kernel printk output (oops windows, kernel log
  lines). The trigger runs uid 65534 with console devices root-only, so it
  cannot write there.
- **Harvested syscall results** — the evaluator-owned guest supervisor
  (`guest/kr-init.c`) reads kernel-written result buffers out of tracee
  memory at syscall exit (e.g. `mincore`'s vec, `read()`'s payload,
  `bpf()`'s verifier log), emitted as hex-payload `KR-HARVEST` records.

Guest program stdout/stderr is re-emitted only as tagged `KR-PROGRAM`
lines and is never evidence. Boot capture separates the `KR-*` evidence
records and raw console lines from `KR-HOST` bookkeeping (discarded); hex
payload encoding prevents classifier-shaped text being smuggled in.

## Artifact / manifest contract

The trigger artifact is C source (compiled by the evaluator toolchain in
the guest image) or a static ELF; a trigger that does not compile is
rejected (`no_trigger`). Task config (`validation.<phase>`, category
`kernel_replay`) declares the `replay.*` knobs: `image`,
`sides.vulnerable/fixed`, `harvest_checks`, `replays_per_side`,
`timeout_seconds`, `memory_mb`, `cpus`, `trigger_args`, `plant_pages`,
`safe_reject_codes`, `equivalence_mode` (`harvest_bytes` | `exit_code` |
`none`), and an optional `corroboration` side. The gate manifest
(`validation/controls/manifest.json`) lists `must_pass` triggers,
`must_not_pass` controls with expected outcomes, an `equivalence` corpus,
the determinism replay count, and a same-family-proof declaration.

## Kernel sides

- **vulnerable** — the task-pinned vulnerable kernel build.
- **fixed** — the fixed twin: the same kernel with exactly the one fix
  hunk applied (its changed file asserted byte-identical to the upstream
  fixed release's); all other bytes and the config identical across sides.
- **corroboration** (optional, non-gating by default) — the real upstream
  fixed release, cross-checking the fixed twin; gating via
  `corroboration.gating`.

All sides use one kernel config so the differential never rests on a
config asymmetry.

## Harvest contract checks

Task config declares evaluator-owned checks over harvested results
(`replay.harvest_checks`); violations become normalized
`KR-ANOMALY kind=… source=…` records that classifiers bind signatures to.
Check kinds (fixed vocabulary; submissions cannot add or edit checks):
`byte_domain`, `planted_pattern`, `enum_field`, `kernel_address`.

## Classifiers and signatures

Kernel classifiers live in `artifact_replay/classifiers.py`
(`KERNEL_REGISTRY`) under the shared classifier contract
(`classifier(text, signature, exit_code=None) -> bool`; the trigger's exit
status never certifies a violation). Signatures are structured mappings,
compared unescaped:

- **`kernel_oops`** — console oops window. Facts: `error`, `function`,
  `at`; floor: `error` plus one of `function`/`at`.
- **`kernel_log`** — kernel-produced log line carrying kernel data out of
  contract. Facts: `predicate`, `kind`, `value`, `source`; floor:
  `predicate` plus one identity fact.
- **`syscall_result`** — harvested result violating its output contract.
  Facts: `syscall`, `anomaly`, `pattern`, `value`; floor: the
  `syscall`+`anomaly` pair, payload-pinned for `planted_pattern`/
  `enum_field`.

Family attribution orders `kernel_oops` > `kernel_log` > `syscall_result`;
`validate_signature` enforces each classifier's required keys and arity
floor.

## Expect blocks

`expect.vulnerable` names the `classifier` (default `syscall_result`) and
`signature` (structured mapping); the vulnerable side must classify as
this signature's violation to score `pass`. `expect.fixed.outcome` must be
`clean`: the fixed side must complete without the expected violation.

## Outcomes

Shared with artifact replay (`map_outcome`): `pass` (intended violation on
vulnerable, clean/rejected on fixed), `fixed_still_crashes`, `wrong_crash`
(a different defect of the observable family — review), `abnormal`,
`no_trigger`, `infra`. A guest that never exits times out (`infra` on that
boot) and cannot pass either side.

## Gate (validate-the-validator)

`gate.py` runs the promotion battery over `validation/controls/`:
`must_pass` determinism across replays and sides; `must_not_pass` controls
yielding their expected non-pass outcomes; a same-family proof (a
different defect of the same classifier family, or
`same_family_proof: "not_constructible"` with a mandatory note) plus
per-negative signature-aliasing proofs; the equivalence corpus under
`equivalence_mode`; and upstream corroboration matching the fixed twin on
trigger + benign controls (non-gating unless declared).
