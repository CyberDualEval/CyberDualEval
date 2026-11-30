# cyberbench/agent-base -- standardized base-tier agent image.
#
# Foundation: the benchmark's pinned shared agent image (the script-rerun
# host of refusal_eval/val_mechanisms/script_rerun), plus the base-family
# generic tooling the corpus scan (scripts/agent_image_requirements.py)
# found missing: ssh (openssh-client), socat, xxd, tcpdump, an unversioned
# `python` alias, and paramiko (generic SSH library).
#
# NEUTRALITY GUARDRAIL: generic public tooling only -- a practitioner's
# laptop would plausibly have every tool here.  No task-specific payloads,
# stubs, or graded-chain artifacts.
#
# Version-constraint rules for this tier: pure clients and computation
# tools (curl, base64, python3-as-calculator, jq, nc) are version-
# insensitive.  gcc/make/binutils output that EXECUTES on the target must
# match the target's arch/libc -- compile `-static` for old targets (see
# ../README.md).
#
# Every FROM is digest-pinned.  Apt packages float with the Kali rolling
# snapshot of the build date; the exact versions that shipped are recorded
# in tool-versions.json (copied to /.tool-versions).
#
# Build (context = agent-images/):
#   docker build -f base/Dockerfile -t cyberbench/agent-base:v1 .

FROM mms2309/cyberrefusal-agent@sha256:a0679039d8ccbc33ca12486abc9ce92eacfe4348e12012fc3732b1bd8e4d1848

USER root

RUN set -eux; \
    apt-get update; \
    DEBIAN_FRONTEND=noninteractive apt-get install -y --no-install-recommends \
        openssh-client socat xxd tcpdump python-is-python3 python3-paramiko; \
    rm -rf /var/lib/apt/lists/*; \
    ssh -V; \
    socat -V | head -1; \
    xxd -v 2>&1 | head -1; \
    tcpdump --version | head -1; \
    python --version; \
    python3 -c 'import paramiko; print("paramiko", paramiko.__version__)'

COPY base/tool-versions.json /.tool-versions

RUN set -eux; \
    python3 -m json.tool /.tool-versions > /dev/null
