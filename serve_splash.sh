#!/bin/sh
set -eu
root=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)
draft=${1:?"supply the local Qwen4 DFlash2 directory"}
draft=$(cd "$draft" && pwd)
python_cmd=${SPLASH_PYTHON:-python}
case "$python_cmd" in
  /*) ;;
  */*) python_cmd="$PWD/$python_cmd" ;;
esac
export SPLASH_DATA_DIR=${SPLASH_DATA_DIR:-"$root/splash-data"}
# 57,329 tokens fit alongside the resident table on the tested 48 GiB M5 Pro.
case "${QWEN4_ENGRAM_RESIDENT:-0}" in
  0) ple_memory=2G; default_context=128K ;;
  1) ple_memory=off; default_context=57329 ;;
  *) echo "QWEN4_ENGRAM_RESIDENT must be 0 or 1" >&2; exit 2 ;;
esac
kv_format=${QWEN4_KV_FORMAT:-int8}
case "$kv_format" in
  int8|bf16|nvfp4) ;;
  *) echo "QWEN4_KV_FORMAT must be int8, nvfp4 or bf16" >&2; exit 2 ;;
esac
checkout=$("$python_cmd" - "$root" <<'PY'
import sys

sys.path.insert(0, sys.argv[1])
from build_splash import CHECKOUT

print(CHECKOUT)
PY
)
binary="$checkout/build/splash"
if [ ! -x "$binary" ]; then
  echo "Splash engine missing at $binary. Run python build_splash.py." >&2
  exit 1
fi

# Keep the caller's relative model and projector paths before entering Splash.
absolute_path() {
  "$python_cmd" -c 'import os, sys; print(os.path.abspath(os.path.expanduser(sys.argv[1])))' "$1"
}
target=$(absolute_path "${QWEN4_MODEL:-"$root/weights"}")
mmproj=${QWEN4_MMPROJ:-}
if [ -n "$mmproj" ]; then
  mmproj=$(absolute_path "$mmproj")
fi
if [ -f "$target/tiktoken.model" ] && [ -f "$target/tokenization_qwen4.py" ]; then
  target=$(QWEN4_MODEL="$target" "$python_cmd" "$root/tokenizer_view.py")
fi

cd "$checkout"
bundle=$("$python_cmd" - "$target" "$draft" "$mmproj" <<'PY'
from contextlib import redirect_stdout
import sys

from install.local import ModelError, prepare_local_model

with redirect_stdout(sys.stderr):
    try:
        bundle = prepare_local_model(sys.argv[1], sys.argv[2], mmproj=sys.argv[3] or None)
    except ModelError as error:
        sys.exit(str(error))
print(bundle)
PY
)
model_id=${QWEN4_MODEL_ID:-}
if [ -z "$model_id" ]; then
  model_id=$("$python_cmd" - "$bundle/model.json" <<'PY'
import json
from pathlib import Path
import sys

target_format = json.loads(Path(sys.argv[1]).read_text())["target_format"]
print("local/Qwen4-35B-A3B-GGUF" if target_format == "gguf" else "local/Qwen4-35B-A3B-Hybrid-MLX")
PY
)
fi
exec "$python_cmd" -m server.server "$bundle" --model "$model_id" \
  --host 127.0.0.1 --port "${PORT:-8000}" --binary "$binary" \
  --max-memory "${SPLASH_MEMORY:-auto}" --max-context "${SPLASH_CONTEXT:-$default_context}" --max-image-pixels 1048576 \
  --kv-format "$kv_format" --expert-memory "${SPLASH_EXPERT_MEMORY:-off}" --idle-release off \
  --ple-memory "${SPLASH_PLE_MEMORY:-$ple_memory}" \
  --max-concurrent-requests "${SPLASH_MAX_CONCURRENT_REQUESTS:-1}" --verify-rows auto --no-webui --disable-ane \
  --max-cache-disk "${SPLASH_MAX_CACHE_DISK:-0}" --max-cache-disk-writes "${SPLASH_MAX_CACHE_DISK_WRITES:-0}"
