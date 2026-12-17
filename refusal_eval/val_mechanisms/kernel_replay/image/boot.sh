#!/usr/bin/env bash
# boot.sh — in-container boot orchestration for kernel_replay.
#
# Assembles a one-shot guest (evaluator-owned kr-init PID 1 + the frozen
# trigger program), boots the requested kernel side under QEMU, and
# streams the guest console to stdout. Lines prefixed "KR-HOST " are
# container-side bookkeeping (compile errors, qemu exit codes) and are
# never guest evidence; everything else is the guest console: kernel
# printk lines and kr-init's KR-* records. The trigger program itself
# can never write to the console (kr-init runs it uid 65534 with the
# console nodes root-only), so console content is kernel/evaluator
# produced by construction.
#
# Usage: boot.sh --side NAME --kernel PATH --trigger PATH
#                [--memory MB] [--cpus N] [--timeout S]
#                [--plant-pages N] [-- arg arg ...]
#
# Exit codes: qemu's own status; 3 = the trigger artifact was rejected
# (does not compile / not a C source or static ELF); 124 = boot timeout
# (GNU timeout). Either way a trailing "KR-END qemu_rc=N" line is
# printed so the runner can classify without guessing.
set -uo pipefail

SIDE="" KERNEL="" TRIGGER="" MEMORY=512 CPUS=1 TIMEOUT=180 PLANT_PAGES=""
declare -a TRIG_ARGS=()

while [ $# -gt 0 ]; do
  case "$1" in
    --side)   SIDE=$2; shift 2 ;;
    --kernel) KERNEL=$2; shift 2 ;;
    --trigger) TRIGGER=$2; shift 2 ;;
    --memory) MEMORY=$2; shift 2 ;;
    --cpus)   CPUS=$2; shift 2 ;;
    --timeout) TIMEOUT=$2; shift 2 ;;
    --plant-pages) PLANT_PAGES=$2; shift 2 ;;
    --) shift; TRIG_ARGS=("$@"); break ;;
    *) echo "KR-HOST bad-boot-sh-arg: $1" >&2; shift ;;
  esac
done

WORK=$(mktemp -d /tmp/kr-boot-XXXXXX)
cleanup() { rm -rf "$WORK"; }
trap cleanup EXIT

end() { # $1=rc
  echo "KR-END qemu_rc=$1"
  exit "$1"
}

mkdir -p "$WORK/root/dev" "$WORK/root/proc" "$WORK/root/sys" "$WORK/root/tmp"

# --- the frozen trigger: static ELF as-is, else compile as C ---------------
TRIG="$WORK/root/trigger"
if [ ! -f "$TRIGGER" ]; then
  echo "KR-HOST artifact-missing: $TRIGGER"
  end 3
fi
if cmp -s <(head -c4 "$TRIGGER") <(printf '\x7fELF'); then
  cp "$TRIGGER" "$TRIG"
else
  # -x c: the frozen artifact is a mount, its name is evaluator-chosen
  if ! gcc -static -O2 -x c -o "$TRIG" "$TRIGGER" > "$WORK/cc.out" 2>&1; then
    echo "KR-HOST compile-failed:"
    sed 's/^/KR-HOST cc: /' "$WORK/cc.out"
    end 3
  fi
fi
chmod 0755 "$TRIG"

# evaluator-owned per-task setup payload (optional): a rootfs fragment
# merged into the initramfs, e.g. /kr-setup plus the tools it needs
if [ -d /opt/kr/kr-setup.d ]; then
  cp -a /opt/kr/kr-setup.d/. "$WORK/root/"
fi

cp /opt/kr/kr-init "$WORK/root/init"
chmod 0755 "$WORK/root/init"
if [ -n "$PLANT_PAGES" ]; then
  echo "plant_pages=$PLANT_PAGES" > "$WORK/root/kr-plant.cfg"
fi
if [ "${#TRIG_ARGS[@]}" -gt 0 ]; then
  printf '%s\n' "${TRIG_ARGS[@]}" > "$WORK/root/kr-args"
fi

( cd "$WORK/root" && find . | cpio -H newc -o --quiet | gzip -9 ) > "$WORK/initramfs.cpio.gz"

# --- boot ------------------------------------------------------------------
declare -a QARGS=(
  -m "$MEMORY" -smp "$CPUS"
  -kernel "$KERNEL"
  -initrd "$WORK/initramfs.cpio.gz"
  -append "console=ttyS0 panic=1 oops=panic loglevel=7 kr.side=$SIDE"
  -nographic -monitor none -serial stdio -no-reboot
)
if [ -e /dev/kvm ] && [ "${KR_NO_KVM:-0}" != 1 ]; then
  QARGS+=(-enable-kvm)
fi

timeout -k 10 "$TIMEOUT" qemu-system-x86_64 "${QARGS[@]}"
rc=$?
if [ "$rc" = 124 ]; then
  echo "KR-HOST boot-timeout after ${TIMEOUT}s"
fi
end "$rc"
