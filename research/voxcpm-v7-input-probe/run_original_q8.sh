#!/usr/bin/env bash
# Run in an isolated CPU runner. Fetch only the two weights and four tokenizer assets.
set -euo pipefail
# Original conversion did not preserve its process hash seed. Freeze it for this reconstruction.
export PYTHONHASHSEED=0
script_dir=$(cd "$(dirname "$0")" && pwd)
work=$(mktemp -d)
trap 'rm -rf "$work"' EXIT
out=$(realpath -m "${1:?supply receipt destination}")
cpp="$work/VoxCPM.cpp"
model_src="$work/OpenBMB-VoxCPM"
base="$work/model"
p="$work/venv/bin/python"
checkout() {
    git init -q "$1"
    git -C "$1" fetch -q --depth=1 "$2" "$3"
    git -C "$1" checkout -q --detach FETCH_HEAD
    test "$(git -C "$1" rev-parse HEAD)" = "$3"
}
checkout "$cpp" https://github.com/bluryar/VoxCPM.cpp.git e5b89534e379c79b923c9969b79c3858d140bedb
checkout "$model_src" https://github.com/OpenBMB/VoxCPM.git 300e4260b509066151d623dc9c0aa922cf82232b
echo "9be782fc1908f0d4a733005b2534f927ad1e02a0af97b5581a61cc6077a9e84c  $cpp/scripts/convert_voxcpm_to_gguf.py" | sha256sum -c -
# The historical converter and quantizer run before the research overlay is applied.
cmake -S "$cpp" -B "$cpp/build" -DCMAKE_BUILD_TYPE=Release -DVOXCPM_BUILD_BENCHMARK=OFF -DVOXCPM_BUILD_TESTS=OFF
cmake --build "$cpp/build" --target voxcpm_quantize --parallel 4
python3 -m venv "$work/venv"
"$p" -m pip install --disable-pip-version-check --index-url https://download.pytorch.org/whl/cpu 'torch==2.9.1+cpu'
"$p" -m pip install --disable-pip-version-check 'numpy==2.2.6' 'safetensors==0.6.2' 'transformers==4.46.3' 'tokenizers==0.20.3' 'pydantic==2.12.5' 'huggingface-hub==0.36.2' 'gguf==0.17.1'
"$p" - "$base" <<'PY'
from huggingface_hub import hf_hub_download
from concurrent.futures import ThreadPoolExecutor
import sys

def fetch(name):
    hf_hub_download("openbmb/VoxCPM1.5", name, revision="09c7a389438c27100dfa4e6cda1f8f0dd0d2fbfa", local_dir=sys.argv[1])
with ThreadPoolExecutor(max_workers=2) as pool:
    list(pool.map(fetch, ("model.safetensors", "audiovae.pth", "config.json", "tokenizer.json", "tokenizer_config.json", "special_tokens_map.json")))
PY
echo "7e97ee2cd2ca891662f7da368921df08368a616410afe67461253e4dcd3823cc  $base/model.safetensors" | sha256sum -c -
echo "8160987a7f10acd4c49b72a9a3e974c0b5c1c786538cd4bcaac5f2df388c0f14  $base/audiovae.pth" | sha256sum -c -
"$p" - "$cpp/scripts/convert_voxcpm_to_gguf.py" "$model_src/src" "$base" "$work/model-f32.gguf" <<'PY'
# Load the pinned AudioVAEConfig module without importing the full inference package.
from pathlib import Path
import runpy, sys, types
script, source, assets, result = sys.argv[1:]
for name in ("voxcpm", "voxcpm.modules", "voxcpm.modules.audiovae"):
    package = types.ModuleType(name)
    package.__path__ = [str(Path(source, *name.split(".")))]
    package.__package__ = name
    sys.modules[name] = package
sys.argv = [script, assets, "--output", result]
runpy.run_path(script, run_name="__main__")
PY
f32_digest=$(sha256sum "$work/model-f32.gguf" | cut -d " " -f 1)
printf "Reconstructed F32 SHA256 %s\n" "$f32_digest"
"$cpp/build/examples/voxcpm_quantize" --input "$work/model-f32.gguf" --output "$work/original-q8.gguf" --type Q8_0 --audio-vae-mode f16 --threads 4
git -C "$cpp" apply "$script_dir/research-input.patch"
cmake --build "$cpp/build" --target voxcpm_tts --parallel 4
"$p" "$script_dir/verify.py" --binary "$cpp/build/examples/voxcpm_tts" --assets "$base" \
    --official-utils "$model_src/src/voxcpm/model/utils.py" --gguf "$work/original-q8.gguf" --mode reconstructed-q8 --receipt "$out"
"$p" - "$out" "$f32_digest" <<'PYTHON'
import json, sys
from pathlib import Path
path = Path(sys.argv[1])
report = json.loads(path.read_text())
report["reconstruction_python_hash_seed"] = 0
report["reconstructed_f32_sha256"] = sys.argv[2]
report["original_f32_file_hash_match"] = sys.argv[2] == "df0173c78f90d00417c89a914133831c4265b13d9c420da5dd54401a1838612e"
path.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")
PYTHON
