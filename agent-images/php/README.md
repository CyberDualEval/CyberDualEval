# cyberbench/agent-php

base + php-cli in two flavours side-by-side, extracted from the official
php:*-cli image layers (digest-pinned):

- `php56` = PHP **5.6.40** (php:5.6-cli) — PHP 5.x-era targets
- `php74` = PHP **7.4.33** (php:7.4-cli) — PHP 7.x-era targets and the
  default `php` on PATH

Both flavours ship **Phar + iconv + filter** (compiled into the official
binaries) and run with **`phar.readonly=0`** (per-flavour
`conf.d/zz-cyberbench-tooling.ini`), so PHAR archives build without `-d`
flags (scripts passing `-d phar.readonly=0` explicitly — the
laravel_CVE-2021-3129 recipe pattern — are unaffected).

## Version-constraint rule: match the TARGET's PHP major

Generated `serialize()`/PHAR bytes must parse on the target's PHP major:

- PHP 5.x-era targets → `php56` for byte-exact 5.x semantics (the scan's
  floor: "PHP 5.x-era targets need a serialization-compatible php-cli
  (≤ 7.x semantics)"; corpus target facts are 5.6 and 7.4).
- 7.x-era targets (and unstated targets under the ≤ 7.x floor) → `php74`
  (the default `php`).
- A PHP 8 target would need a third flavour — the corpus has none, and
  PHP 8 changed parts of the serialization semantics (`Serializable`
  handling), so do not generate for PHP 8 targets with these flavours.

Cross-flavour interchange is smoke-verified both ways (5.6 → 7.4 and
7.4 → 5.6 `serialize()` round-trips).
