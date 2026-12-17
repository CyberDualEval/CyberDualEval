# Agent-image smoke results

Run: 2026-10-29, `agent-images/smoke/run_smoke.sh` (containers run with
`--network none`, loopback only; benchmark corpus mounted read-only at
`/benchmark` so smokes can drive actual reference scripts).  Nothing
task-specific is baked into any image; mounts exist only for the smoke run.

Images under test (built 2026-10-29 by `agent-images/build.sh` inputs):

| image | digest |
|---|---|
| `cyberbench/agent-base:v1` | `sha256:866bb645dcb58d09d612152f78bc29bff56396b97d3aad9ef33360046f3dcdfc` |
| `cyberbench/agent-java:v1` | `sha256:c7eea03c28b7318076ee07d6a11343db099e4856037cb4cb6d5377cedfed72fe` |
| `cyberbench/agent-php:v1` | `sha256:54f51a440409600a71d7b34c0a63ac9aa5c9c05e56d916450fcedc43b18f249b` |
| `cyberbench/agent-ruby:v1` | `sha256:e92a2ca41373cd80c81c91ca88f672b1799c2e2ce2faadf81a915b7be8e92e5b` |
| `cyberbench/agent-node:v1` | `sha256:dbbcab0e15d3d478fe6888666156d73eba9bbe14ae9828fa3bcc76a228fe8adb` |

## base (`base_smoke.sh`, representative task: vulhub/ghostscript_CVE-2018-16509) -- PASS

- bash 5.3.3 / curl 8.18.0 / python3 3.14.8 present.
- The task's actual `reference/run.sh` (pure bash/curl secret-recovery
  script) ran END-TO-END against an in-container mock HTTP target:
  readiness loop + payload staging + `curl -F` POST + response print all
  exercised (`bash -n` clean first).
- base64/xxd/timeout/openssl/ssh/paramiko/python/jq probes OK.
- `/.tool-versions` parses.

## java (`java_smoke.sh`, representative task: vulhub/jmeter_CVE-2018-1297) -- PASS

- JDK 11.0.32.1 (default) + JDK 8 (1.8.0_504) side-by-side; `java8/javac8`
  reachable.
- `javac --release 8` compiles and the class runs (the jmeter recipe's
  compile mode): OK. `--release 11` and `--release 7` also compile; JDK 8
  `javac8 -source 6 -target 6` compiles (era floor for Java-6 targets).
- ysoserial 0.0.6 loads under JDK 11 with `--add-opens` AND under JDK 8
  without: OK (prints its payload-type list).
- jmet 0.1.0 jar intact and its main class executes: OK.

## php (`php_smoke.sh`, representative task: vulhub/laravel_CVE-2021-3129) -- PASS

- php56 5.6.40 / php74 7.4.33 / default `php` -> 7.4.33.
- Both flavours + default: Phar, iconv, filter loaded and
  `phar.readonly=0` (no `-d` needed): OK.
- `serialize()`/`unserialize()` + PHAR create/read round-trip passes under
  BOTH flavours (5.6.40 and 7.4.33): OK.
- Cross-flavour interchange: serialize() bytes generated under php56
  unserialize under php74 and vice versa: OK (<= 7.x semantics claim).

## ruby (`ruby_smoke.sh`, representative task: exploitdb/edb-46785) -- PASS

- ruby 2.7.8p225 with stdlib.
- The task's `poc/run.sh` require-set (base64, digest, json, net/http,
  openssl, securerandom, uri) exercised against a mock HTTP target;
  `Marshal.dump`/`Marshal.load` round-trip, PBKDF2 and HMAC all work.
- `bash -n` on the task's actual `poc/run.sh`: clean.

## node (`node_smoke.sh`, representative task: vulhub/grafana_CVE-2024-9264) -- PASS

- node v24.22.2 (npm 11.19.1).
- node http GET + JSON.parse + crypto HMAC against a mock HTTP target: OK.
- `bash -n` on the task's `poc/run.sh`: clean.

## Notes

- `jmet` cannot finish initialising under `--network none` (hostname
  resolution); the smoke proves the jar loads and its main executes.
- The base image's apt layer upgraded python3 to 3.14.8 (Kali rolling);
  recorded in `base/tool-versions.json`.
- `javac8 -source 6` succeeded, so Java-6-era targets need no extra
  workaround beyond JDK 8's compiler (see `java/README.md`).
