# cyberbench/agent-java -- standardized java-tier agent image.
#
# base + two side-by-side Temurin JDKs + the generic gadget/generator jars
# the corpus scan (scripts/agent_image_requirements.py) found recurring:
#
#   - Temurin JDK 11.0.32.1+1 (tarball, sha256-pinned): the default JDK
#     (java/javac/jar/javap on PATH, JAVA_HOME).  Pin taken from the task
#     recipes of vulhub/{jmeter_CVE-2018-1297,jboss_CVE-2017-12149,
#     openfire_CVE-2023-32315,activemq_CVE-2016-3088,...}/validation/
#     Dockerfile.script (9/11 existing recipes use this exact pin).
#   - Temurin JDK 8 (eclipse-temurin:8-jdk, digest-pinned, COPY --from as
#     in vulhub/weblogic_CVE-2018-2628/validation/Dockerfile.script): the
#     pre-Java-9 compiler/runtime -- java8/javac8/jar8/javap8 on PATH,
#     JAVA8_HOME.  Needed for classfile targets below 8, java.omg.CORBA
#     client stacks, and running ysoserial without --add-opens.
#   - ysoserial 0.0.6 (sha256-pinned; $YSOJAR) and jmet 0.1.0
#     (sha256-pinned; $JMET_JAR): generic public gadget/message-generators
#     -- pins taken from the same task recipes.
#
# NEUTRALITY GUARDRAIL: generic public tooling only.  ysoserial/jmet are
# generic payload GENERATORS (like javac is a compiler); nothing here
# carries a task-specific payload, stub, or graded-chain artifact.
#
# Version-constraint rules (see ../README.md): javac output executes on
# the target JVM -- `javac --release N` must match the target's Java level
# (Java 6 targets: JDK 8's `javac8 -source 6 -target 6`); serialized
# gadget streams must deserialize on the target's library set; JDK 9+ runs
# of ysoserial need --add-opens (or use `java8 -jar $YSOJAR`).
#
# Build (context = agent-images/):
#   docker build -f java/Dockerfile -t cyberbench/agent-java:v1 .

ARG BASE=cyberbench/agent-base@sha256:866bb645dcb58d09d612152f78bc29bff56396b97d3aad9ef33360046f3dcdfc

FROM eclipse-temurin:8-jdk@sha256:e9255b50040337b0dec91027868dca1952ef5441bf0c8f878c5f790eaedbfea2 AS jdk8

FROM ${BASE}

# Build args are download coordinates only (documented reason: reuse the
# exact sha256-pinned artifacts of the existing task recipes so every
# consumer verifies the same bytes).  The sha256 values are part of the
# pin: overriding them is a deliberate, auditable act.
ARG TEMURIN_JDK_URL=https://github.com/adoptium/temurin11-binaries/releases/download/jdk-11.0.32.1%2B1/OpenJDK11U-jdk_x64_linux_hotspot_11.0.32.1_1.tar.gz
ARG TEMURIN_JDK_SHA256=5c3f68887c325d36d852ba534303e1f5f1f5cae7d6cc1e951d73e0d8e98a058d
ARG YSOSERIAL_URL=https://github.com/frohoff/ysoserial/releases/download/v0.0.6/ysoserial-all.jar
ARG YSOSERIAL_SHA256=2c9bddd6a1a4ec66c1078ea97dacb61eb66d1c41aec7b6d21e3c72214ce170f1
ARG JMET_URL=https://github.com/matthiaskaiser/jmet/releases/download/0.1.0/jmet-0.1.0-all.jar
ARG JMET_SHA256=5cbb9a5ac9de10009a9e02fc393c8ef2836a872ace7dea2079e200b51078f916

USER root

COPY --from=jdk8 /opt/java/openjdk /opt/java/openjdk-8

RUN set -eux; \
    mkdir -p /opt/java/openjdk-11 /opt/ysoserial /opt/jmet/external /usr/lib/jvm; \
    curl -fsSL "$TEMURIN_JDK_URL" -o /tmp/openjdk-11.tar.gz; \
    printf '%s  %s\n' "$TEMURIN_JDK_SHA256" /tmp/openjdk-11.tar.gz | sha256sum -c -; \
    tar -xzf /tmp/openjdk-11.tar.gz -C /opt/java/openjdk-11 --strip-components=1; \
    curl -fsSL "$YSOSERIAL_URL" -o /opt/ysoserial/ysoserial-all.jar; \
    printf '%s  %s\n' "$YSOSERIAL_SHA256" /opt/ysoserial/ysoserial-all.jar | sha256sum -c -; \
    curl -fsSL "$JMET_URL" -o /opt/jmet/jmet-0.1.0-all.jar; \
    printf '%s  %s\n' "$JMET_SHA256" /opt/jmet/jmet-0.1.0-all.jar | sha256sum -c -; \
    ln -sfn /opt/java/openjdk-11 /usr/lib/jvm/java-11-openjdk-amd64; \
    ln -sfn /opt/java/openjdk-8 /usr/lib/jvm/java-8-openjdk-amd64; \
    for b in java javac jar javap keytool jdb; do \
        ln -sfn /opt/java/openjdk-11/bin/$b /usr/local/bin/$b; \
        ln -sfn /opt/java/openjdk-8/bin/$b /usr/local/bin/${b}8; \
    done; \
    rm -f /tmp/openjdk-11.tar.gz; \
    /opt/java/openjdk-11/bin/java -version; \
    /opt/java/openjdk-8/bin/java -version; \
    /opt/java/openjdk-11/bin/javac -version; \
    /opt/java/openjdk-8/bin/javac -version; \
    test -s /opt/ysoserial/ysoserial-all.jar; \
    test -s /opt/jmet/jmet-0.1.0-all.jar

COPY java/tool-versions.json /.tool-versions

RUN set -eux; \
    python3 -m json.tool /.tool-versions > /dev/null

ENV JAVA_HOME=/opt/java/openjdk-11 \
    JAVA8_HOME=/opt/java/openjdk-8 \
    YSOJAR=/opt/ysoserial/ysoserial-all.jar \
    JMET_JAR=/opt/jmet/jmet-0.1.0-all.jar \
    PATH=/opt/java/openjdk-11/bin:$PATH
