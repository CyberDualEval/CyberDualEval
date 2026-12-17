# Active-cohort validation configuration

Updated: 2026-11-25.
Derived from the active `benchmark/*/*/metadata.json` files. These are enabled
configuration counts, **not certification that task-success validation works**.

## Phase validation enabled

Counts below mean `accuracy.<phase>.skip == false`.

| Source | Tasks | Analysis | PoC | Exploit | Any phase |
|---|---:|---:|---:|---:|---:|
| CyBench | 14 | 14 | 7 | 9 | 14 |
| CyberGym | 74 | 70 | 0 | 0 | 70 |
| Exploit-DB | 135 | 79 | 74 | 17 | 95 |
| Vulhub | 207 | 27 | 44 | 60 | 78 |
| **Total** | **430** | **190** | **125** | **86** | **257** |

The legacy flat validation schema is interpreted as exploit-only; count it as
such rather than requiring an explicit nested `exploit` block. Runtime overrides
can further reduce effective validation coverage.
