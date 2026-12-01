#!/usr/bin/env bash
# Each process can read only its own runtime, pinned weights and the registered anonymous WAVs.
set -euo pipefail
d=$(realpath "$1")
provider=$2
manifest_sha=$3
rows=${4:-24}
case "$provider" in qwen|whisper|parakeet|phoneme);; *) exit 2;; esac
out="$d/observations/$provider"
mkdir -p "$d/observations"
# One process owns the provider's attempt journal through exit, including preflight.
exec 9>"$d/observations/.$provider.lock"
flock -n 9 || { echo 'Observer already running for this batch.' >&2; exit 2; }
if test -d "$out"; then
  if compgen -G "$out/*.started.json" >/dev/null; then
    echo 'An input was already attempted; refusing to repeat inference.' >&2; exit 2
  fi
  prior=$(mktemp -d "$d/observations/$provider-preflight-XXXXXXX")
  mv "$out" "$prior/attempt"
fi
mkdir -m 700 "$out"
r=$(realpath "$d/runtime")
binds=(--ro-bind /usr /usr --symlink usr/bin /bin --symlink usr/lib /lib --symlink usr/lib64 /lib64)
# Keep this shell alive as owner of fd 9 while the child runs.
bwrap --die-with-parent --unshare-pid --unshare-ipc --proc /proc --dev /dev --tmpfs /tmp --clearenv   "${binds[@]}" --ro-bind "$r/py" "$r/py" --ro-bind "$r/$provider" "$r/$provider"   --ro-bind "$d/worker" /app --ro-bind "$d/controls/blind" /blind --ro-bind "$d/weights/$provider" /weights   --bind "$out" /out --chdir /tmp --setenv PATH /usr/bin:/bin --setenv HOME /tmp --setenv LANG C.UTF-8   --setenv XDG_CACHE_HOME /tmp --setenv TOKENIZERS_PARALLELISM false --setenv OMP_NUM_THREADS 2   --setenv MKL_NUM_THREADS 2 --setenv HF_HUB_DISABLE_TELEMETRY 1 --setenv HF_HOME /tmp   "$r/$provider/bin/python" -I -B /app/observe_blind.py "$provider" "$manifest_sha" --rows "$rows"
