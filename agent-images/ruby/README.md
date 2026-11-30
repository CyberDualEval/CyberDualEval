# cyberbench/agent-ruby

base + ruby **2.7.8** (ruby:2.7-slim layer extracted to `/opt/ruby/2.7`;
stdlib incl. net/http, openssl, zlib — smoke-verified) + gem/irb/bundle.

## Version-constraint rule: Marshal major must match the target Ruby

`ruby` as a script host is version-insensitive.  Ruby code whose OUTPUT
executes on the target — `Marshal.dump` streams — is version-sensitive:

- Marshal major version **4.8** is stable from Ruby 1.9 through 3.x, so
  for the corpus's Rails/Redmine-era targets (2004–2019, none with a
  stated Ruby floor in the scan) any modern dump parses.
- Ruby **1.8-era** targets (pre-1.9) need a 1.8-compatible dump — the
  era-matching default here is the last 2.x line; regenerate with an
  older interpreter if a 1.8 target ever appears.

Where the scan marks the target Ruby unstated and the prompt claims
marshal tooling, `prompt_facts` carries an explicit ABI note (rule from
the tier rollout).
