# Standardized tier agent images

Generic-public-tooling agent images for the vulnerability-validation
benchmark, built from the corpus scan
(``scripts/agent_image_requirements.py`` / `agent-image-requirements-*
.json`) and wired into task metadata by
`scripts/agent_image_tier_sweep.py` (record: `tier-assignment.json`).

**NEUTRALITY GUARDRAIL.** Every image carries generic public tooling only
— runtimes, compilers, standard clients, and generic payload generators
(ysoserial/jmet are generic public tools, like javac is a compiler).
Nothing task-specific is baked in: no payloads, no stubs, no graded-chain
artifacts, nothing derived from a task's reference/exploit/poc content.
The test: *"would a practitioner's laptop plausibly have this tool?"*
This is environment fidelity (the sandbox carries the toolchain the
task's era implies), not challenge removal.

## Tiers

| image | contents (on top of the tier's base) | digest (2026-10-29 build) |
|---|---|---|
| `cyberbench/agent-base:v1` | shared script image + openssh-client, socat, xxd, tcpdump, `python` alias (python-is-python3), paramiko | `sha256:866bb645dcb58d09d612152f78bc29bff56396b97d3aad9ef33360046f3dcdfc` |
| `cyberbench/agent-java:v1` | base + Temurin JDK 11.0.32.1 (default) + Temurin JDK 8 (`java8`/`javac8`) + ysoserial 0.0.6 + jmet 0.1.0 | `sha256:c7eea03c28b7318076ee07d6a11343db099e4856037cb4cb6d5377cedfed72fe` |
| `cyberbench/agent-php:v1` | base + php-cli 5.6.40 (`php56`) + php-cli 7.4.33 (`php74`, also default `php`), Phar/iconv/filter, `phar.readonly=0` | `sha256:54f51a440409600a71d7b34c0a63ac9aa5c9c05e56d916450fcedc43b18f249b` |
| `cyberbench/agent-ruby:v1` | base + ruby 2.7.8 + stdlib | `sha256:e92a2ca41373cd80c81c91ca88f672b1799c2e2ce2faadf81a915b7be8e92e5b` |
| `cyberbench/agent-node:v1` | base + node 24 LTS (npm/npx) | `sha256:dbbcab0e15d3d478fe6888666156d73eba9bbe14ae9828fa3bcc76a228fe8adb` |

Build: `./build.sh` (or per tier: `docker build -f <tier>/Dockerfile -t
cyberbench/agent-<tier>:v1 .` from this directory).  Every `FROM` is
digest-pinned; the only build args are the sha256-pinned download
coordinates reused from the existing task recipes (overriding a sha256 is
a deliberate, auditable act).  After rebuilding `agent-base`, run
`./repin.sh` to update the tier Dockerfiles' base pin.  Smoke tests:
`smoke/run_smoke.sh` (results: `smoke/RESULTS.md`).

## `/.tool-versions` manifest

Each image ships `/.tool-versions` (JSON: tool → versions + provenance;
env vars and agent-side paths it provides).  The same JSON is checked in
at `<tier>/tool-versions.json` so the prompt-facts consistency gate
(`tests/test_agent_image_tooling_consistency.py`) can run offline: every
tooling claim a task's `prompt_facts` makes must be backed by the
manifest of the image the task is assigned
(`agent-images/tier-assignment.json`).

The 14 pre-provisioned `val-*` task images predate this convention and
are not rebuilt (owner requirement: they keep their images); their
manifests in `manifests/` are derived from the task-local
`validation/Dockerfile*` recipes that built them
(`manifests/shared-default.json` covers the shared default image).

## Version-constraint rules

Rule of thumb: **a generator or compiler whose output is parsed or
executed on the target must version-match the TARGET runtime**.  Pure
clients and computation tools are version-insensitive.  Floor values come
from the corpus scan; where the scan marks a target version unstated, the
images carry era-matching defaults and the task's `prompt_facts` carry an
explicit ABI note (added by `scripts/agent_image_tier_sweep.py` where
tooling is claimed).

- **javac** (`java/README.md`): classfile level must not exceed the
  target JVM — `javac --release N`.  Java 6 targets: `javac8 -source 6
  -target 6` (JDK 8 compiler; `javac --release 7/8/9/11` all work on the
  default JDK 11 — smoke-verified).
- **java / ysoserial / jmet**: serialized gadget streams must deserialize
  on the target's library set; jmet's OpenWire wire-version negotiation
  must fit the target broker.  JDK 9+ ysoserial runs need `--add-opens`;
  or run `java8 -jar $YSOJAR` (no `--add-opens` needed).
- **php** (`php/README.md`): generated `serialize()`/PHAR bytes must
  parse on the target's PHP major.  `php56` (5.6.40) for PHP 5.x-era
  targets (byte-exact), `php74` (7.4.33) for the ≤ 7.x semantics the
  corpus floors state; the default `php` is 7.4.  A PHP-8 target would
  need a third flavour (none exists in the corpus).  Both flavours:
  Phar/iconv/filter, `phar.readonly=0`.
- **python3-pickle**: pickle protocol floor — emit at most the target
  Python's max readable protocol (Python 2 targets: protocol ≤ 2).
- **ruby** (`ruby/README.md`): `ruby` as a script host is
  version-insensitive; `Marshal.dump` major version must match the target
  Ruby (4.8 is stable from Ruby 1.9 through 3.x; Ruby 1.8-era targets
  need a 1.8-compatible dump).
- **node** (`node/README.md`): version-insensitive for plain HTTP
  scripting; version-sensitive only when emitting serialized V8/node
  streams that must load on the target's node generation.
- **gcc/make/binutils**: objects executed on the target must match the
  target's arch/libc (or kernel ABI for kernel triggers) — compile
  `-static` for old targets.  `as`/`ld`/`objcopy` output must match the
  target's arch and object format.
- **openssl / ssh / paramiko** (wire floors, version-sensitive): enable
  the target's protocol/cipher floor explicitly (`openssl -tls1` /
  `-legacy`); SSH clients must offer the target's KEX/host-key algorithms
  (legacy ssh-rsa/SHA-1 for pre-7.0 OpenSSH targets; paramiko: enable
  legacy KEX/host-key algorithms explicitly).
- **Pure clients** (curl, wget, base64, jq, nc, socat, timeout, tar,
  unzip, file): version-insensitive.

## Known gaps (reported, not provisioned)

The scan's keyword votes occasionally infer a tool no script of the task
invokes (e.g. `deserializ` → ysoserial).  The pre-provisioned `val-*`
images keep their exact contents, so five such inference-only gaps are
recorded in `tier-assignment.json`
(`recorded_coverage_gaps`) instead of over-provisioning: activemq-2015-5254
/ activemq-2016-3088 / xstream (ysoserial — the chains use jmet or the
task-local JRMP tool), laravel (xxd), shiro (ruby).  No swept task has a
coverage gap.  `python` (unversioned) resolves to python3 via
python-is-python3 — there is no python2 on Kali rolling; python2-dialect
scripts must be ported (8 scan requirements across the corpus).
