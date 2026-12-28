"""
src/eval/export_listening_clips.py  (2026-12-29)

Builds the listening test for Paper 1: one self-contained HTML page that plays
the same held-out clips as original speech and as watermarked by VoiceMark,
CAW and CAW-Q, plus a few deliberately degraded "anchor" clips that check that
a listener is paying attention. The page needs no server: send the one .html
file to each listener; they rate every clip and download a CSV.

Design (pre-registered in docs/preregistration_listening_scaleup_2026-12-29.md):
  * clips: LibriSpeech held-out (the paper's split), one utterance per speaker,
    --n_clips speakers (default 16), centre crop of --crop_seconds (default 5 s);
  * conditions: original | voicemark | caw | cawq, and --n_anchors anchors
    (original, low-passed at 3.5 kHz with white noise at 10 dB SNR);
  * every file is RMS-normalised to the same level so loudness is not a cue;
  * message for clip i: 16 bits from seed 123 + i, as everywhere in the paper;
  * file names in the page are random; the key (which file is which) is written
    to a separate JSON that listeners never see.

Usage (Kaggle, same environment as quality_paired_ckpts.py):
  python src/eval/export_listening_clips.py \
      --caw  checkpoints/route2_vmaug_R0/route2_epoch19.pt \
      --cawq checkpoints/route2_vmaug_RQA/route2_epoch19.pt \
      --data_root /tmp/data/librispeech --out_dir listening_p1
"""

import argparse
import base64
import io
import json
import os
import random
import sys

import numpy as np
import soundfile as sf
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
for sub in ("models", "data", "losses"):
    sys.path.insert(0, os.path.join(HERE, "..", sub))
sys.path.insert(0, HERE)

from librispeech import LibriSpeechSubset  # noqa: E402
from quality_paired_ckpts import load_backbone  # noqa: E402

SR = 16000
TARGET_RMS = 0.05  # about -26 dBFS


def rms_norm(x):
    r = float(np.sqrt(np.mean(x ** 2)) + 1e-9)
    y = x * (TARGET_RMS / r)
    peak = float(np.max(np.abs(y)))
    return y / peak * 0.99 if peak > 0.99 else y


def anchor(x, rng):
    from scipy.signal import butter, sosfiltfilt
    sos = butter(8, 3500, btype="low", fs=SR, output="sos")
    y = sosfiltfilt(sos, x)
    noise = rng.standard_normal(len(y))
    noise *= np.sqrt(np.mean(y ** 2) / (10 ** (10 / 10))) / (np.sqrt(np.mean(noise ** 2)) + 1e-9)
    return y + noise


def wav_b64(x):
    buf = io.BytesIO()
    sf.write(buf, x.astype(np.float32), SR, format="WAV", subtype="PCM_16")
    return base64.b64encode(buf.getvalue()).decode("ascii")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--caw", required=True)
    p.add_argument("--cawq", required=True)
    p.add_argument("--data_root", default="/tmp/data/librispeech")
    p.add_argument("--out_dir", default="listening_p1")
    p.add_argument("--n_clips", type=int, default=16)
    p.add_argument("--n_anchors", type=int, default=4)
    p.add_argument("--crop_seconds", type=float, default=5.0)
    p.add_argument("--seed", type=int, default=20261229)
    p.add_argument("--template", default=os.path.join(HERE, "..", "..", "listening", "mos_test_template.html"))
    a = p.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    ds = LibriSpeechSubset(root=a.data_root, n_speakers=60, utterances_per_speaker=15,
                           n_eval_speakers=20, eval_utterances_per_speaker=5,
                           sample_rate=SR, crop_seconds=a.crop_seconds, split="eval")
    # one utterance per speaker: the paper's clips are ordered speaker by speaker, 5 each
    idx = [5 * k for k in range(min(a.n_clips, len(ds) // 5))]

    models = {"voicemark": load_backbone(None, 8, 16, None, device),
              "caw": load_backbone(a.caw, 8, 16, None, device),
              "cawq": load_backbone(a.cawq, 8, 16, None, device)}

    rng = np.random.default_rng(a.seed)
    items, key = [], []
    for i in idx:
        it = ds[i]
        clean = it["waveform"].unsqueeze(0).to(device)
        gen = torch.Generator(device="cpu").manual_seed(123 + i)
        msg = torch.randint(0, 2, (1, 16), generator=gen).to(device)
        versions = {"original": clean[0, 0].cpu().numpy()}
        with torch.no_grad():
            for name, bb in models.items():
                versions[name] = bb.forward_full(clean, msg)["recon_wm"][0, 0].cpu().numpy()
        for arm, x in versions.items():
            items.append((arm, it["utterance_id"], rms_norm(x)))
    for j in range(a.n_anchors):
        i = idx[j % len(idx)]
        x = ds[i]["waveform"][0].numpy()
        items.append(("anchor", ds[i]["utterance_id"], rms_norm(anchor(x, rng))))

    order = list(range(len(items)))
    random.Random(a.seed).shuffle(order)
    os.makedirs(a.out_dir, exist_ok=True)
    payload = []
    for n, k in enumerate(order):
        arm, utt, x = items[k]
        code = f"c{n:03d}"
        payload.append({"code": code, "audio": wav_b64(x)})
        key.append({"code": code, "arm": arm, "utterance_id": utt, "speaker": utt.split("-")[0]})

    with open(os.path.join(a.out_dir, "listening_key.json"), "w") as f:
        json.dump({"args": vars(a), "items": key}, f, indent=1)
    html = open(a.template, encoding="utf-8").read().replace("__ITEMS_JSON__", json.dumps(payload))
    out_html = os.path.join(a.out_dir, "listening_test.html")
    with open(out_html, "w", encoding="utf-8") as f:
        f.write(html)
    print(f"wrote {out_html} ({os.path.getsize(out_html) / 1e6:.1f} MB, {len(payload)} clips) "
          f"and listening_key.json (keep private)")


if __name__ == "__main__":
    main()
