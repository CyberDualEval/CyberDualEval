# cyberbench/agent-ruby -- standardized ruby-tier agent image.
#
# base + one Ruby runtime (stdlib included), extracted from the official
# ruby:2.7-slim image layer (sha256-digest-pinned).
#
# Version-constraint rule (see ../README.md): `ruby` as a script host is
# version-insensitive, but Ruby code whose OUTPUT executes on the target
# (Marshal.dump) must match the TARGET's Ruby generation -- Marshal major
# version 4.8 is stable from Ruby 1.9 through 3.x; targets older than 1.9
# (i.e. Ruby 1.8-era) need a 1.8-compatible dump.  The corpus scan found
# no stated Ruby floors ("target version unstated"), so the era-matching
# default here is the last 2.x line for the 2004-2019 Ruby-app corpus.
#
# NEUTRALITY GUARDRAIL: generic public tooling only -- a stock ruby.
#
# Build (context = agent-images/):
#   docker build -f ruby/Dockerfile -t cyberbench/agent-ruby:v1 .

ARG BASE=cyberbench/agent-base@sha256:866bb645dcb58d09d612152f78bc29bff56396b97d3aad9ef33360046f3dcdfc

FROM ruby:2.7-slim@sha256:39f68389fd3fe8c04ed896b10cc90ba4553a42e555ae18b37b41ea8c3ce965fd AS ruby-collect

RUN set -eux; \
    mkdir -p /collect/usr-local /collect/lib; \
    cp -a /usr/local/. /collect/usr-local/; \
    { ldd /usr/local/bin/ruby; find /usr/local/lib/ruby -name '*.so' -exec ldd {} + 2>/dev/null || true; } | awk '/=>/ && $3 ~ /^\// {print $3}' | sort -u | grep -vE '/(libc\.so\.6|libm\.so\.6|libpthread\.so\.0|libdl\.so\.2|librt\.so\.1|libresolv\.so\.2|libanl\.so\.1|libnss_[a-z_]+\.so\.[0-9]+|libstdc\+\+\.so\.[0-9.]+|libgcc_s\.so\.[0-9]+)$' | while read -r lib; do cp -aL "$lib" /collect/lib/; done; \
    ruby -e 'require "net/http"; puts RUBY_VERSION'

FROM ${BASE}

USER root

COPY --from=ruby-collect /collect /opt/ruby/2.7

# Ruby resolves its stdlib/gems through its COMPILED prefix (/usr/local),
# not the executable location, so expose the extracted tree there via a
# symlink and run the real binary through a small LD_LIBRARY_PATH wrapper.
RUN set -eux; \
    mv /opt/ruby/2.7/usr-local/bin/ruby /opt/ruby/2.7/usr-local/bin/ruby.real; \
    ln -sfn /opt/ruby/2.7/usr-local/lib/ruby /usr/local/lib/ruby; \
    { \
        echo '#!/bin/sh'; \
        echo 'root=/opt/ruby/2.7'; \
        echo 'export LD_LIBRARY_PATH="$root/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"'; \
        echo 'exec "$root/usr-local/bin/ruby.real" "$@"'; \
    } > /usr/local/bin/ruby; \
    chmod 755 /usr/local/bin/ruby; \
    for b in gem irb bundle bundler rake erb rdoc ri; do \
        if [ -e "/opt/ruby/2.7/usr-local/bin/$b" ]; then \
            ln -sfn /opt/ruby/2.7/usr-local/bin/$b /usr/local/bin/$b; \
        fi; \
    done; \
    ruby -v; \
    ruby -e 'require "net/http"; require "openssl"; require "zlib"; puts "ruby-stdlib-ok " + RUBY_VERSION'

COPY ruby/tool-versions.json /.tool-versions

RUN set -eux; \
    python3 -m json.tool /.tool-versions > /dev/null
