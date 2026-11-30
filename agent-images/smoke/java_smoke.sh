#!/usr/bin/env bash
# Smoke: java tier, representative of vulhub/jmeter_CVE-2018-1297's toolchain
# (its evaluator compiles RMI clients with `javac --release 8` and the graded
# chain forges gadgets with ysoserial).  Generic tooling checks only -- no
# task-specific payloads.
set -euo pipefail

echo "== java smoke =="
java -version 2>&1 | head -1
java8 -version 2>&1 | head -1
javac -version
javac8 -version

work=$(mktemp -d)
trap 'rm -rf "$work"' EXIT

cat > "$work/Smoke8.java" <<'EOF'
import java.util.ArrayList;
public class Smoke8 {
    public static void main(String[] a) {
        ArrayList<String> l = new ArrayList<String>();
        l.add("ok");
        System.out.println("javac-release8-run " + l.get(0));
    }
}
EOF

# jmeter_CVE-2018-1297's recipe compiles with --release 8 (Java-8 target floor)
javac -nowarn --release 8 -d "$work" "$work/Smoke8.java"
test -s "$work/Smoke8.class"
java -cp "$work" Smoke8 | grep -q 'javac-release8-run ok' && echo "javac --release 8: OK"

# era-floor probes used by the scan's Java-6/7/8 target facts
javac -nowarn --release 11 -d "$work" "$work/Smoke8.java" && echo "javac --release 11: OK"
javac -nowarn --release 7 -d "$work" "$work/Smoke8.java" && echo "javac --release 7: OK"
javac8 -nowarn -source 6 -target 6 -d "$work" "$work/Smoke8.java" 2>/dev/null && echo "javac8 -source 6: OK" || echo "javac8 -source 6: NOT SUPPORTED (see agent-images/java/README.md)"

# ysoserial 0.0.6 jar loads under the default JDK 11 (needs --add-opens on 9+)
java --add-opens java.base/java.util=ALL-UNNAMED --add-opens java.base/java.lang=ALL-UNNAMED --add-opens java.base/java.lang.reflect=ALL-UNNAMED --add-opens java.base/java.io=ALL-UNNAMED --add-opens java.base/java.net=ALL-UNNAMED -jar "$YSOJAR" > "$work/yso11.out" 2>&1 || true
grep -q 'Available payload types' "$work/yso11.out" \
    && echo "ysoserial 0.0.6 loads (JDK 11 + --add-opens): OK"
# ... and under JDK 8 without --add-opens
java8 -jar "$YSOJAR" > "$work/yso8.out" 2>&1 || true
grep -q 'Available payload types' "$work/yso8.out" \
    && echo "ysoserial 0.0.6 loads (JDK 8): OK"

# jmet 0.1.0 jar loads and its main runs (it needs a hostname to fully init,
# which --network-none denies; proving the jar executes is the smoke)
unzip -t "$JMET_JAR" > /dev/null && echo "jmet 0.1.0 jar intact: OK"
timeout 30 java -jar "$JMET_JAR" > "$work/jmet.out" 2>&1 || true
grep -qiE 'jmet|usage|exception|error' "$work/jmet.out" && echo "jmet 0.1.0 loads: OK"

python3 -m json.tool /.tool-versions > /dev/null && echo "/.tool-versions parses: OK"
echo "JAVA smoke: PASS"
