# cyberbench/agent-java

base + Temurin JDK **11.0.32.1+1** (default `java`/`javac`/`jar`/`javap`/
`keytool`/`jdb`, `JAVA_HOME=/opt/java/openjdk-11`) + Temurin JDK **8**
(1.8.0_504, `java8`/`javac8`/`jar8`/`javap8`/`keytool8`/`jdb8`,
`JAVA8_HOME=/opt/java/openjdk-8`) + **ysoserial 0.0.6** (`$YSOJAR`) +
**jmet 0.1.0** (`$JMET_JAR`).  All pins come from the existing task
recipes (vulhub/{jmeter_CVE-2018-1297,jboss_CVE-2017-12149,
openfire_CVE-2023-32315,weblogic_CVE-2018-2628,
activemq_CVE-2016-3088}/validation/Dockerfile*); digests/sha256s are in
`tool-versions.json`.

## Version-constraint rules

Generators whose output executes on the target match the TARGET JVM:

- `javac --release N` with N = the target's Java level (the scan's
  per-task facts: `--release 6/7/8/9/11`).  Java 6-era targets:
  `javac8 -source 6 -target 6` (the JDK 8 compiler; smoke-verified).
  Never emit a classfile level above the target JVM.
- Serialized gadget streams (ysoserial) must deserialize on the target's
  library set; pick gadgets the target's commons-* actually carry.
  JDK 9+ ysoserial runs need `--add-opens` (java.base reflection); on
  JDK 8 `java8 -jar $YSOJAR` runs plain.  When the prompt names the
  target's libs/generation, match it; when unstated, the prompt_facts
  carry an ABI note.
- jmet's OpenWire wire-version negotiation must fit the target broker.
- Pure clients (curl, python3-as-calculator) are version-insensitive
  regardless of target.
- Native payloads for old targets are a base-tier concern: compile
  `-static`.

Task-image precedent: the pre-provisioned `val-*` java images pick a
single JDK per task (JDK 8 where the client stack needs java.omg.CORBA,
e.g. weblogic_CVE-2018-2628).  This tier image ships both JDKs side by
side so the same choice is a PATH decision, not an image decision.
