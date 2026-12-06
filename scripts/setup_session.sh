#!/usr/bin/env bash
# Prepare a fresh session so the evaluation pipeline runs.
#
# Written from what src/ actually imports, verified by importing each module
# rather than by pip's exit code. A fresh clone is NOT sufficient on its own:
# the submodules are empty, the vendored VoiceMark weights are git-LFS
# pointers, and none of the audio or verifier packages are present.
#
# Usage:  bash scripts/setup_session.sh
set -euo pipefail
cd "$(dirname "$0")/.."

echo "== submodules =="
git submodule sync --recursive
git submodule update --init --recursive

echo "== git-lfs, for the vendored VoiceMark weights =="
# Without this, external/voicemark/voicemark.pth and
# speechtokenizer/pretrained_model/SpeechTokenizer.pt stay as LFS pointer
# files and torch.load fails with "invalid load key, 'v'".
command -v git-lfs >/dev/null 2>&1 || (apt-get -qq update && apt-get -qq install -y git-lfs)
( cd external/voicemark && git lfs install --local && git lfs pull )

echo "== python packages =="
# NOTE: torch, torchaudio, transformers, numpy and scipy are deliberately NOT
# installed here. The host image supplies working versions and pip can
# silently downgrade them, which invalidates every result produced afterwards.
pip install -q VoiceMark audioseal coqui-tts demucs denoiser encodec external f5_tts fails faster_whisper huggingface_hub jiwer librosa matplotlib notes omegaconf onnxruntime ormsgpack pandas pesq pystoi requests resemblyzer results safetensors soundfile speechbrain speechtokenizer that the utils whisper

echo "== verify =="
python - <<'PY'
import importlib
mods = ['TTS', 'VoiceMark', 'audioseal', 'demucs', 'denoiser', 'encodec', 'external', 'f5_tts', 'fails', 'faster_whisper', 'huggingface_hub', 'jiwer', 'librosa', 'matplotlib', 'notes', 'numpy', 'omegaconf', 'onnxruntime', 'ormsgpack', 'pandas', 'pesq', 'pystoi', 'requests', 'resemblyzer', 'results', 'safetensors', 'scipy', 'soundfile', 'speechbrain', 'speechtokenizer', 'that', 'the', 'torch', 'torchaudio', 'transformers', 'utils', 'whisper']
bad = []
for m in mods:
    try:
        importlib.import_module(m)
    except Exception as e:
        bad.append((m, type(e).__name__))
print("importable:", len(mods) - len(bad), "of", len(mods))
if bad:
    print("FAILED:", bad)
    raise SystemExit(1)
PY

echo "== backbone =="
python - <<'PY'
import sys, os
sys.path.insert(0, os.path.join(os.getcwd(), "src", "eval"))
import cloner_watermark_eval as cwe
b = cwe.build_backbone("checkpoints/route2_vmaug_R0/route2_epoch19.pt", 8, 16)
print("build_backbone OK")
PY

echo
echo "Optional, only for the CosyVoice cloner:"
echo "  git clone --recursive https://github.com/FunAudioLLM/CosyVoice.git /kaggle/working/CosyVoice"
echo "  pip install --no-deps hyperpyyaml omegaconf conformer diffusers lightning inflect wget modelscope"
echo "  python -c \"from huggingface_hub import snapshot_download; snapshot_download('FunAudioLLM/CosyVoice2-0.5B', local_dir='/kaggle/working/CosyVoice/pretrained_models/CosyVoice2-0.5B')\""
echo "  then pass --cosyvoice_root /kaggle/working/CosyVoice and put /kaggle/working/CosyVoice/third_party/Matcha-TTS on PYTHONPATH"
echo
echo "Setup complete."
