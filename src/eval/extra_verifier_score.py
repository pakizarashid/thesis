"""Score saved clone audio with x-vector or CAM++ at a frozen threshold.

Companion to resnet_score.py, same conventions: the reference is the
speaker's clean FULL utterance with trim_padding applied, the probe is
the saved cloned wav, and the threshold is read from results/e9_gates.json
rather than recomputed. Embedders are shared with verifier_calib.py so a
threshold and the scores judged against it come from identical code.

Known limitation, recorded not corrected: the thresholds are calibrated on
3 s prompt pairs but applied here to clone-vs-full-utterance comparisons.

Usage:
    python src/eval/extra_verifier_score.py --verifier xvect \
        --clone_json <ce_*.json> --audio_dir <dir> --out <out.json>
"""
import os, sys, json, glob, argparse, types
import numpy as np
import torch, soundfile as sf

SR = 16000

def _here():
    return os.path.dirname(os.path.abspath(__file__))

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--verifier", required=True,
                    choices=["xvect", "campplus"])
    ap.add_argument("--clone_json", required=True)
    ap.add_argument("--audio_dir", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--gates", default="results/e9_gates.json")
    ap.add_argument("--data_root", default="/kaggle/working/ls_root")
    ap.add_argument("--onnx",
                    default="/kaggle/working/_verifiers/campplus.onnx")
    ap.add_argument("--text_mode", default="unseen")
    a = ap.parse_args()

    sys.path.insert(0, _here())
    import clone_eval_v2 as ce
    import verifier_calib as vc

    g = json.load(open(a.gates))["new"][a.verifier]
    THR = float(g["threshold"])

    d = json.load(open(a.clone_json))
    st = dict(d.get("settings") or d.get("args") or {})
    ns = types.SimpleNamespace(**st)
    ns.data_root = a.data_root
    ds = ce.load_dataset(ns, crop=float(getattr(ns, "max_full_seconds", 20.0)))

    device = "cuda" if torch.cuda.is_available() else "cpu"
    emb = vc.build(a.verifier, device, a.onnx)

    recs = [r for r in d["records"]
            if r.get("text_mode") == a.text_mode and r.get("status") == "ok"]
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
        ref = ce.trim_padding(ds[i]["waveform"].reshape(-1))
        ref = np.asarray(ref.detach().cpu().numpy()
                         if hasattr(ref, "detach") else ref,
                         dtype=np.float64).reshape(-1)
        s = float(np.dot(emb(ref), emb(np.asarray(clone).reshape(-1))))
        out.append({"index": i, "speaker": r["speaker"],
                    "sim": s, "accept": bool(s >= THR),
                    "wav": os.path.relpath(cand[0])})
    acc = float(np.mean([o["accept"] for o in out])) if out else None
    res = {"verifier": a.verifier, "model": g["model"],
           "threshold": THR, "frozen": True,
           "threshold_source": a.gates,
           "n": len(out), "missing_wav": miss,
           "text_mode": a.text_mode, "accept_rate": acc,
           "sim_mean": float(np.mean([o["sim"] for o in out])) if out else None,
           "source_json": a.clone_json, "audio_dir": a.audio_dir,
           "records": out,
           "note": "Reference is the clean full utterance (trim_padding), "
                   "identical to resnet_score.py and clone_eval_v2. "
                   "Threshold frozen in e9_gates.json, not recalibrated."}
    json.dump(res, open(a.out, "w"), indent=1)
    print("%-9s %-30s n=%d miss=%d sim_mean=%.4f accept=%.3f"
          % (a.verifier, os.path.basename(a.clone_json), len(out), miss,
             res["sim_mean"] or float("nan"), acc or float("nan")))

if __name__ == "__main__":
    main()
