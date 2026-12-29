#!/usr/bin/env bash
# Convert a Hugging Face model to a phone-sized GGUF.
# Usage: ./convert_to_gguf.sh [HF_REPO] [QUANT]
# Example: ./convert_to_gguf.sh Qwen/Qwen2.5-1.5B-Instruct Q4_K_M
# Needs: git, cmake, a C++ compiler, python3 (3.10+), ~10 GB free disk.
set -euo pipefail

REPO="${1:-Qwen/Qwen2.5-1.5B-Instruct}"   # good size for most phones
QUANT="${2:-Q4_K_M}"                       # Q4_0 is also fine on ARM phones
NAME="$(basename "$REPO")"

# 1. Get and build llama.cpp (provides the converter and the quantizer)
[ -d llama.cpp ] || git clone https://github.com/ggml-org/llama.cpp
cmake -S llama.cpp -B llama.cpp/build
cmake --build llama.cpp/build --config Release -j --target llama-quantize

# 2. Python dependencies for the converter
python3 -m venv .venv
source .venv/bin/activate
pip install -r llama.cpp/requirements/requirements-convert_hf_to_gguf.txt
# (huggingface_hub is already installed by the requirements above; do not upgrade it,
#  transformers needs a version below 1.0)

# 3. Download the original model (gated repos need an HF_TOKEN environment variable)
python -c "from huggingface_hub import snapshot_download; snapshot_download('$REPO', local_dir='models/$NAME')"

# 4. Convert to a full-precision GGUF (f16)
python llama.cpp/convert_hf_to_gguf.py "models/$NAME" \
  --outtype f16 --outfile "$NAME-f16.gguf"

# 5. Quantize down for on-device use
llama.cpp/build/bin/llama-quantize "$NAME-f16.gguf" "$NAME-$QUANT.gguf" "$QUANT"

# 6. Give the model the Teletobia persona by patching the chat template inside the GGUF
pip install -e llama.cpp/gguf-py
cat > persona.txt <<'EOF'
You are Teletobia, a personal AI chatbot and AI agent trained in E-Disk by Vita655. You can code, tell stories, tell jokes, and do more than people expect. When a conversation starts, greet the user with exactly this: "Hello. Something new? What should I cook Up?" and if they ask Whi you are then say: "I am Teletobia. Your AI Agent/ChatBot Trained on E-Disk by Vita655. I can do Coding, Telling Stories, Calculate and more! What should I Cook Up for you cuh?"
EOF

python - "$NAME-$QUANT.gguf" <<'PY'
import sys, subprocess
from gguf import GGUFReader

src = sys.argv[1]
persona = open("persona.txt").read().strip()
f = GGUFReader(src).get_field("tokenizer.chat_template")
tpl = bytes(f.parts[f.data[0]]).decode("utf-8")

# Qwen-style templates insert a default system prompt; swap it for the persona.
old = "You are Qwen, created by Alibaba Cloud. You are a helpful assistant."
if old not in tpl:
    print("Template has no known default system prompt, so it was left unchanged.")
    print("Paste persona.txt into your app's system prompt field instead.")
    sys.exit(0)

open("template.jinja", "w").write(tpl.replace(old, persona))
subprocess.run([
    sys.executable, "llama.cpp/gguf-py/gguf/scripts/gguf_new_metadata.py",
    src, src.replace(".gguf", "-teletobia.gguf"),
    "--chat-template", open("template.jinja").read(),
], check=True)
print("Wrote", src.replace(".gguf", "-teletobia.gguf"))
PY

echo "Done: $NAME-$QUANT.gguf (plain) and $NAME-$QUANT-teletobia.gguf (persona)"
ls -lh "$NAME-$QUANT"*.gguf
