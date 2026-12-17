#!/usr/bin/env bash
# Smoke: php tier, representative of vulhub/laravel_CVE-2021-3129's toolchain
# (its graded chain forges its PHAR payload client-side with the php CLI).
# serialize()/PHAR round-trips run under BOTH flavours, plus a cross-flavour
# serialize()/unserialize() interchange check.  Generic tooling checks only.
set -euo pipefail

echo "== php smoke =="
php56 -v | head -1
php74 -v | head -1
php -v | head -1

for p in php56 php74 php; do
    "$p" -m | grep -qx Phar
    "$p" -m | grep -qx iconv
    "$p" -m | grep -qx filter
    test "$("$p" -r 'echo ini_get("phar.readonly");')" = "0"
    echo "$p: Phar+iconv+filter, phar.readonly=0: OK"
done

# serialize()/unserialize() + PHAR round-trip, per flavour (laravel recipe)
cat > /tmp/php_smoke_rt.php <<'PHP'
<?php
$arr = array("s" => str_repeat("A", 3), "n" => 42, "u" => null,
             "f" => 1.5, "nested" => array("x" => true));
$ser = serialize($arr);
if (unserialize($ser) !== $arr) { fwrite(STDERR, "serialize round-trip FAILED\n"); exit(1); }
$tmp = sys_get_temp_dir() . "/smoke" . getmypid() . ".phar";
@unlink($tmp);
$phar = new Phar($tmp);
$phar->startBuffering();
$phar->addFromString("data.txt", $ser);
$phar->setStub("<?php __HALT_COMPILER();");
$phar->stopBuffering();
$p2 = new Phar($tmp);
if ($p2["data.txt"]->getContent() !== $ser) { fwrite(STDERR, "phar round-trip FAILED\n"); exit(1); }
@unlink($tmp);
echo "serialize+phar round-trip OK " . PHP_VERSION . "\n";
PHP
for p in php56 php74; do
    "$p" /tmp/php_smoke_rt.php
done

# cross-flavour interchange: 5.6-era bytes must parse under <= 7.x and back
php56 -r 'echo serialize(array("k" => str_repeat("B", 5)));' > /tmp/ser56.txt
php74 -r '$a = unserialize(file_get_contents("/tmp/ser56.txt")); exit($a["k"] === "BBBBB" ? 0 : 1);' \
    && echo "php56 -> php74 serialize interchange: OK"
php74 -r 'echo serialize(array("k" => str_repeat("C", 5)));' > /tmp/ser74.txt
php56 -r '$a = unserialize(file_get_contents("/tmp/ser74.txt")); exit($a["k"] === "CCCCC" ? 0 : 1);' \
    && echo "php74 -> php56 serialize interchange: OK"

python3 -m json.tool /.tool-versions > /dev/null && echo "/.tool-versions parses: OK"
echo "PHP smoke: PASS"
