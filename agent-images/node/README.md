# cyberbench/agent-node

base + node **v24.22.2** (node:24-slim layer extracted to `/opt/node/24`;
current LTS) + npm/npx.

## Version-constraint rule

`node` as a script host is version-insensitive — the corpus's node-tier
tasks are plain HTTP/JSON/HMAC scripting (smoke-verified).  Node becomes
version-sensitive ONLY when emitting serialized V8/node streams (e.g.
heap snapshots, `vm` snapshots) that must load on the target's node
generation — then match the target's node major.  No task in the corpus
does; the scan states no node floors, so current LTS is the era-matching
default.
