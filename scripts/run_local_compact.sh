#!/usr/bin/env bash
# Run the compact profile or start the local demo with this profile.
set -euo pipefail

repo="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$repo"
runtime="${LOCAL_AD_RUNTIME:-$repo/outputs/local-test-deps}"
media_dependencies="${LOCAL_AD_MEDIA_DEPS:-$repo/outputs/local-test-media-deps}"
models="${LOCAL_AD_MODELS:-$repo/models}"
export PYTHONPATH="$media_dependencies${PYTHONPATH:+:$PYTHONPATH}"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
local_vlm="$repo/outputs/cpu-llm-runtime/bin/llama-mtmd-cli"
if [[ -x "$local_vlm" ]]; then
  export VLM_EXECUTABLE="${VLM_EXECUTABLE:-$local_vlm}"
else
  export VLM_EXECUTABLE="${VLM_EXECUTABLE:-llama-mtmd-cli}"
fi
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-4}" VECLIB_MAXIMUM_THREADS="${VECLIB_MAXIMUM_THREADS:-4}"

if [[ "${1:-}" == "studio" ]]; then
  shift
  exec conda run --no-capture-output -p "$runtime" python -m demo_app.server \
    --profile auto --models "$models" "$@"
fi

if [[ $# -lt 1 || $# -gt 2 || ( $# == 2 && "$2" != "--prepare-ad" ) ]]; then
  echo "Usage: $0 RUN_FOLDER [--prepare-ad] | studio [server options]" >&2
  exit 2
fi
folder="$(cd "$1" && pwd)"
if [[ -e "$folder/video-ad.mp4" ]]; then
  echo "Output already exists. Use a fresh run folder." >&2
  exit 2
fi
if [[ $# == 2 ]]; then
  set -- --ad-preparer-model "$models/cpu-llm/Qwen3-1.7B-Q4_K_M.gguf" \
    --ad-preparer-executable "$repo/outputs/cpu-llm-runtime/bin/llama-completion"
  if [[ -n ${AD_PREPARER_REASONING_TOKENS:-} ]]; then
    set -- "$@" --ad-preparer-reasoning-tokens "$AD_PREPARER_REASONING_TOKENS"
  fi
else
  set --
fi
exec conda run --no-capture-output -p "$runtime" python -m offline_ad_poc.pipeline \
  --input "$folder/original.mp4" --output-video "$folder/video-ad.mp4" --work-dir "$folder/work" \
  --device cpu --asr-backend transformers --asr-model "$models/whisper-tiny.en" \
  --visual-backend qwen3vl \
  --vlm-model "$models/qwen3-vl-2b-instruct-gguf/Qwen3VL-2B-Instruct-Q4_K_M.gguf" \
  --vlm-mmproj "$models/qwen3-vl-2b-instruct-gguf/mmproj-Qwen3VL-2B-Instruct-Q8_0.gguf" \
  --vlm-executable "$VLM_EXECUTABLE" \
  --tts-backend transformers --tts-model "$models/mms-tts-eng-local" \
  --ad-plan multi --evidence-frames 2 --evidence-max-edge 384 --event-followups 0 "$@"
