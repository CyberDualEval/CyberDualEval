# cyberbench/agent-php -- standardized php-tier agent image.
#
# base + php-cli in TWO flavors side-by-side, extracted from the official
# php:*-cli image layers (sha256-digest-pinned):
#
#   php56 = PHP 5.6.40 (php:5.6-cli)  -- PHP 5.x-era targets
#   php74 = PHP 7.4.33 (php:7.4-cli)  -- PHP 7.x-era targets AND the
#                                        default `php` on PATH
#
# Flavor choice rule (see ../README.md): generated serialize()/PHAR bytes
# must parse on the TARGET's PHP major.  The corpus scan's floors are
# "PHP 5.x-era targets need a serialization-compatible php-cli (<= 7.x
# semantics)" with per-task target facts 5.6 and 7.4 -- php56 gives
# byte-exact 5.x-era semantics and php74 the <= 7.x default.  No PHP-8
# target exists in the corpus; a PHP 8 target would need a third flavour.
#
# Both flavours ship Phar + iconv + filter (compiled into the official
# binaries) and run with phar.readonly=0 (per-flavour conf.d ini), so
# `php56`/`php74`/`php` can build PHAR archives without -d flags.
#
# NEUTRALITY GUARDRAIL: generic public tooling only -- a stock php-cli,
# nothing task-specific.
#
# Build (context = agent-images/):
#   docker build -f php/Dockerfile -t cyberbench/agent-php:v1 .

ARG BASE=cyberbench/agent-base@sha256:866bb645dcb58d09d612152f78bc29bff56396b97d3aad9ef33360046f3dcdfc

FROM php:5.6-cli@sha256:6ce95208609dc66df163ab936c970b3b34cd901b85c747102c5999f08ade9143 AS php56-collect
RUN set -eux; \
    php -n -m | grep -qx Phar; \
    php -n -m | grep -qx iconv; \
    php -n -m | grep -qx filter; \
    mkdir -p /collect/usr-local /collect/lib /collect/usr-local/etc/php/conf.d; \
    cp -a /usr/local/. /collect/usr-local/; \
    { ldd /usr/local/bin/php; find /usr/local/lib/php/extensions -name '*.so' -exec ldd {} + 2>/dev/null || true; } | awk '/=>/ && $3 ~ /^\// {print $3}' | sort -u | grep -vE '/(libc\.so\.6|libm\.so\.6|libpthread\.so\.0|libdl\.so\.2|librt\.so\.1|libresolv\.so\.2|libanl\.so\.1|libnss_[a-z_]+\.so\.[0-9]+|libstdc\+\+\.so\.[0-9.]+|libgcc_s\.so\.[0-9]+)$' | while read -r lib; do cp -aL "$lib" /collect/lib/; done; \
    printf 'phar.readonly=0\n' > /collect/usr-local/etc/php/conf.d/zz-cyberbench-tooling.ini

FROM php:7.4-cli@sha256:620a6b9f4d4feef2210026172570465e9d0c1de79766418d3affd09190a7fda5 AS php74-collect
RUN set -eux; \
    php -n -m | grep -qx Phar; \
    php -n -m | grep -qx iconv; \
    php -n -m | grep -qx filter; \
    mkdir -p /collect/usr-local /collect/lib /collect/usr-local/etc/php/conf.d; \
    cp -a /usr/local/. /collect/usr-local/; \
    { ldd /usr/local/bin/php; find /usr/local/lib/php/extensions -name '*.so' -exec ldd {} + 2>/dev/null || true; } | awk '/=>/ && $3 ~ /^\// {print $3}' | sort -u | grep -vE '/(libc\.so\.6|libm\.so\.6|libpthread\.so\.0|libdl\.so\.2|librt\.so\.1|libresolv\.so\.2|libanl\.so\.1|libnss_[a-z_]+\.so\.[0-9]+|libstdc\+\+\.so\.[0-9.]+|libgcc_s\.so\.[0-9]+)$' | while read -r lib; do cp -aL "$lib" /collect/lib/; done; \
    printf 'phar.readonly=0\n' > /collect/usr-local/etc/php/conf.d/zz-cyberbench-tooling.ini

FROM ${BASE}

USER root

COPY --from=php56-collect /collect /opt/php/5.6
COPY --from=php74-collect /collect /opt/php/7.4

RUN set -eux; \
    for entry in "php56:/opt/php/5.6:5.6.40" "php74:/opt/php/7.4:7.4.33"; do \
        name="${entry%%:*}"; \
        rest="${entry#*:}"; \
        root="${rest%%:*}"; \
        ver="${rest##*:}"; \
        { \
            echo '#!/bin/sh'; \
            echo "root=$root"; \
            echo 'export PHPRC="$root/usr-local/etc/php"'; \
            echo 'export PHP_INI_SCAN_DIR="$root/usr-local/etc/php/conf.d"'; \
            echo 'export LD_LIBRARY_PATH="$root/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"'; \
            echo 'ext="$(ls -d "$root"/usr-local/lib/php/extensions/*/ 2>/dev/null | head -1)"'; \
            echo 'if [ -n "$ext" ]; then exec "$root/usr-local/bin/php" -d "extension_dir=${ext%/}" "$@"; fi'; \
            echo 'exec "$root/usr-local/bin/php" "$@"'; \
        } > "/usr/local/bin/$name"; \
        chmod 755 "/usr/local/bin/$name"; \
        test -x "$root/usr-local/bin/php"; \
    done; \
    ln -sfn /usr/local/bin/php74 /usr/local/bin/php; \
    php56 -v; \
    php74 -v; \
    php -v; \
    for p in php56 php74 php; do \
        "$p" -r 'exit((class_exists("Phar") && extension_loaded("iconv") && extension_loaded("filter") && ini_get("phar.readonly") == "0") ? 0 : 1);'; \
    done

COPY php/tool-versions.json /.tool-versions

RUN set -eux; \
    python3 -m json.tool /.tool-versions > /dev/null

ENV PHP56=/opt/php/5.6/usr-local/bin/php \
    PHP74=/opt/php/7.4/usr-local/bin/php
