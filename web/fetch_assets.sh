#!/usr/bin/env bash
# Put the files the demo serves into public/assets (they are not stored in git).
#
#   bash fetch_assets.sh --local /path/to/model.onnx /path/to/config.json    # files you exported yourself
#   bash fetch_assets.sh <hugging-face-repo>                                 # e.g. someone/tiny-voca-ar
#
# The phonemizer is the Arabic front end itself, src/tiny_voca/text.py: one
# Python file with no dependencies, run in the browser by Pyodide. While the
# model repository is private, the token of the logged-in Hugging Face user is used.
set -euo pipefail
if [ "${1:-}" = "--local" ]; then          # paths are given from where the command is run, so resolve them first
  MODEL="$(realpath "${2:?path to model.onnx}")"
  CONFIG="$(realpath "${3:?path to config.json}")"
fi
cd "$(dirname "$0")"
mkdir -p public/assets
cp ../src/tiny_voca/text.py public/assets/text.py
if [ "${1:-}" = "--local" ]; then
  cp "$MODEL" public/assets/model.onnx
  cp "$CONFIG" public/assets/config.json
else
  BASE="https://huggingface.co/${1:?Hugging Face repository, or --local model.onnx config.json}/resolve/main"
  TOKEN_FILE="${HF_TOKEN_PATH:-$HOME/.cache/huggingface/token}"
  get() {
    if [ -f "$TOKEN_FILE" ]; then
      curl -fsSL -H "Authorization: Bearer $(cat "$TOKEN_FILE")" -o "$2" "$BASE/$1"
    else
      curl -fsSL -o "$2" "$BASE/$1"
    fi
  }
  get onnx/model.onnx public/assets/model.onnx
  get config.json public/assets/config.json
fi
ls -l public/assets
