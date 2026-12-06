"""Score saved clone audio with an independent ResNet speaker verifier.

Admitted as an independent held-out verifier in n13. Its threshold is
frozen in results/n13_gates.json and is never recalibrated here.

The reference is the speaker's clean FULL utterance, trim_padding applied,
which is the reference every clone comparison in this project uses. The
probe is the saved cloned wav.

Usage:
    python src/eval/resnet_score.py --clone_json <ce_*.json> \
        --audio_dir <dir holding p3_unseen/sample*_clone_f5tts.wav> \
        --out <out.json> [--data_root /kaggle/working/ls_root]
"""
import os, sys, json, glob, argparse
import numpy as np
import torch, soundfile as sf

MODEL = "speechbrain/spkrec-resnet-voxceleb"
THRESHOLD = 0.29624481856823          # frozen, n13_gates.json
SR = 16000

def _here():
    return os.path.dirname(os.path.abspath(__file__))

def load_verifier(device):
    from speechbrain.inference.speaker import EncoderClassifier
    return EncoderClassifier.from_hparams(
        source=MODEL, savedir="/kaggle/working/_sb_resnet",
        run_opts={"device": device})

def embed(model, wav, device):
    x = torch.from_numpy(np.asarray(wav, dtype=np.float32)).reshape(1, -1)
    with torch.no_grad():
        e = model.encode_batch(x.to(device)).reshape(-1)
    return (e / e.norm()).cpu().numpy()

def cosine(a, b):
    return float(np.dot(a, b))

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--clone_json", required=True)
    ap.add_argument("--audio_dir", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--data_root", default="/kaggle/working/ls_root")
    ap.add_argument("--text_mode", default="unseen")
    a = ap.parse_args()

    sys.path.insert(0, _here())
    import clone_eval_v2 as ce
    import types
    d = json.load(open(a.clone_json))
    st = dict(d.get("settings") or d.get("args") or {})
    ns = types.SimpleNamespace(**st)
    ns.data_root = a.data_root
    ds = ce.load_dataset(ns, crop=float(getattr(ns, "max_full_seconds", 20.0)))

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = load_verifier(device)

    recs = [r for r in d["records"] if r.get("text_mode") == a.text_mode
            and r.get("status") == "ok"]
    out, miss = [], 0
    for r in recs:
        i = r["index"]
        cand = sorted(glob.glob(os.path.join(a.audio_dir, "**",
                                      "sample%d_clone_*.wav" % i),
                         recursive=True))
        if not cand:
            miss += 1
            continue
        clone, sr = sf.read(cand[0], dtype="float64")
        assert sr == SR, (cand[0], sr)
        full = ce.trim_padding(ds[i]["waveform"].reshape(-1))
        ref = np.asarray(full, dtype=np.float64).reshape(-1)
        s = cosine(embed(model, ref, device),
                   embed(model, np.asarray(clone).reshape(-1), device))
        out.append({"index": i, "speaker": r["speaker"],
                    "sim_resnet": s,
                    "accept_resnet": bool(s >= THRESHOLD),
                    "wav": os.path.relpath(cand[0])})
    acc = float(np.mean([o["accept_resnet"] for o in out])) if out else None
    res = {"model": MODEL, "threshold": THRESHOLD, "frozen": True,
           "n": len(out), "missing_wav": miss,
           "text_mode": a.text_mode,
           "accept_rate": acc,
           "sim_mean": float(np.mean([o["sim_resnet"] for o in out])) if out else None,
           "source_json": a.clone_json, "audio_dir": a.audio_dir,
           "records": out,
           "note": "Reference is the clean full utterance (trim_padding), "
                   "identical to clone_eval_v2's convention. Threshold "
                   "frozen from n13_gates.json, not recalibrated."}
    json.dump(res, open(a.out, "w"), indent=1)
    print("%s  n=%d  missing=%d  sim_mean=%.4f  accept=%.3f"
          % (os.path.basename(a.clone_json), len(out), miss,
             res["sim_mean"] or float("nan"), acc or float("nan")))

if __name__ == "__main__":
    main()
