# cyberbench/agent-node -- standardized node-tier agent image.
#
# base + one Node.js LTS runtime (npm/npx included), extracted from the
# official node:24-slim image layer (sha256-digest-pinned).
#
# Version-constraint rule (see ../README.md): `node` as a script host is
# version-insensitive (the corpus's node-tier tasks are plain HTTP
# scripting); it is version-sensitive ONLY when emitting serialized
# V8/node streams that must load on the target's node generation.
#
# NEUTRALITY GUARDRAIL: generic public tooling only -- stock node+npm.
#
# Build (context = agent-images/):
#   docker build -f node/Dockerfile -t cyberbench/agent-node:v1 .

ARG BASE=cyberbench/agent-base@sha256:866bb645dcb58d09d612152f78bc29bff56396b97d3aad9ef33360046f3dcdfc

FROM node:24-slim@sha256:c86ecead9e55a5210ac1727de38a4ca840bf03dcaf34dc9749addbf383b1920c AS node-collect

RUN set -eux; \
    node --version; \
    mkdir -p /collect/usr-local /collect/lib; \
    cp -a /usr/local/. /collect/usr-local/; \
    ldd /usr/local/bin/node | awk '/=>/ && $3 ~ /^\// {print $3}' | sort -u | grep -vE '/(libc\.so\.6|libm\.so\.6|libpthread\.so\.0|libdl\.so\.2|librt\.so\.1|libresolv\.so\.2|libanl\.so\.1|libnss_[a-z_]+\.so\.[0-9]+|libstdc\+\+\.so\.[0-9.]+|libgcc_s\.so\.[0-9]+)$' | while read -r lib; do cp -aL "$lib" /collect/lib/; done

FROM ${BASE}

USER root

COPY --from=node-collect /collect /opt/node/24

RUN set -eux; \
    { \
        echo '#!/bin/sh'; \
        echo 'root=/opt/node/24'; \
        echo 'export LD_LIBRARY_PATH="$root/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"'; \
        echo 'exec "$root/usr-local/bin/node" "$@"'; \
    } > /usr/local/bin/node; \
    chmod 755 /usr/local/bin/node; \
    for b in npm npx corepack; do \
        if [ -e "/opt/node/24/usr-local/bin/$b" ]; then \
            ln -sfn /opt/node/24/usr-local/bin/$b /usr/local/bin/$b; \
        fi; \
    done; \
    node --version; \
    node -e 'require("http"); require("net"); require("crypto"); console.log("node-stdlib-ok")'

COPY node/tool-versions.json /.tool-versions

RUN set -eux; \
    python3 -m json.tool /.tool-versions > /dev/null
