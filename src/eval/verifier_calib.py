"""Calibrate a speaker verifier at a fixed false-accept rate.

The procedure is n13's and is not changed here: take the clean evaluation
clips from the held-out speakers, score ALL pairs among them, call
within-speaker pairs genuine and across-speaker pairs impostor, and set
the threshold to the (1-far) quantile of the IMPOSTOR scores. Genuine
scores never enter the threshold - they are computed only to report class
separation and EER as a sanity check.

E9 established that n13 calibrated on the 3 s PROMPTS, not the full
utterances: the prompt construction reproduces n13's committed ResNet
threshold of 0.29624481856823 to 3.819e-09 (0.128 float32 ULP) while the
full-utterance construction differs by 3.138e-02. The measured GPU-vs-CPU
floor for this calibration is 1.0971e-08.

Waveforms and speaker labels are obtained exactly as resnet_score.py
obtains them: the waveform from load_dataset (kept as a torch tensor so
trim_padding can take it), the speaker from the clone json's records.

Usage:
    python src/eval/verifier_calib.py --verifier resnet --clip prompt \
        --settings_json <manifest> --labels_json <ce_*.json> --out <o.json>
"""
import os, sys, json, argparse, types
import numpy as np
import torch

SR = 16000
SB = {"resnet": "speechbrain/spkrec-resnet-voxceleb",
      "ecapa":  "speechbrain/spkrec-ecapa-voxceleb",
      "xvect":  "speechbrain/spkrec-xvect-voxceleb"}
REQ = ("dataset", "libri_subset", "n_speakers", "utterances_per_speaker",
       "n_eval_speakers", "eval_utterances_per_speaker")

def _here():
    return os.path.dirname(os.path.abspath(__file__))

def read_settings(path):
    """Accept whichever key this file uses. Never guess silently."""
    d = json.load(open(path))
    for k in ("settings", "args", "config"):
        if isinstance(d.get(k), dict) and all(r in d[k] for r in REQ):
            return dict(d[k])
    if all(r in d for r in REQ):
        return dict(d)
    raise KeyError("no settings block with %s in %s; top-level keys %s"
                   % (list(REQ), path, sorted(d.keys())))

# ---------------------------------------------------------- embedders
class SBEmbed:
    def __init__(self, key, device):
        from speechbrain.inference.speaker import EncoderClassifier
        self.name = SB[key]
        self.m = EncoderClassifier.from_hparams(
            source=self.name, savedir="/kaggle/working/_sb_" + key,
            run_opts={"device": device})
        self.device = device

    def __call__(self, wav):
        x = torch.from_numpy(np.asarray(wav, dtype=np.float32)).reshape(1, -1)
        with torch.no_grad():
            e = self.m.encode_batch(x.to(self.device)).reshape(-1)
        return (e / e.norm()).cpu().numpy().astype(np.float64)

class CampEmbed:
    """CAM++ via ONNX - E2E-VGuard's own encoder_5, which their
    build_encoders() converts to Torch so gradients flow through it.
    Feature pipeline is the CosyVoice recipe this checkpoint ships with:
    80-bin Kaldi fbank, no dither, per-utterance mean subtraction."""
    def __init__(self, onnx_path):
        import onnxruntime as ort
        so = ort.SessionOptions()
        so.log_severity_level = 3
        self.s = ort.InferenceSession(onnx_path, sess_options=so,
                                      providers=["CPUExecutionProvider"])
        self.inp = self.s.get_inputs()[0].name
        self.name = "campplus.onnx (CosyVoice-300M)"

    def __call__(self, wav):
        import torchaudio.compliance.kaldi as kaldi
        x = torch.from_numpy(
            np.asarray(wav, dtype=np.float32)).reshape(1, -1)
        f = kaldi.fbank(x, num_mel_bins=80, dither=0.0,
                        sample_frequency=SR)
        f = f - f.mean(dim=0, keepdim=True)
        e = self.s.run(None, {self.inp: f.unsqueeze(0).numpy()})[0]
        e = np.asarray(e, dtype=np.float64).reshape(-1)
        return e / (np.linalg.norm(e) + 1e-12)

class ResemEmbed:
    """Resemblyzer GE2E d-vector. The standing held-out judge: it is in
    no loss, in no optimisation, and in no method's construction."""
    def __init__(self, device):
        from resemblyzer import VoiceEncoder
        self.e = VoiceEncoder(device=device)
        self.name = "resemblyzer GE2E"

    def __call__(self, wav):
        from resemblyzer import preprocess_wav
        v = self.e.embed_utterance(preprocess_wav(
            np.asarray(wav, dtype=np.float64), source_sr=SR))
        return np.asarray(v, dtype=np.float64).reshape(-1)

def build(verifier, device, onnx_path=None):
    if verifier == "campplus":
        return CampEmbed(onnx_path)
    if verifier == "resemblyzer":
        return ResemEmbed(device)
    return SBEmbed(verifier, device)

# ------------------------------------------------------------- clips
def load_clips(settings_json, labels_json, data_root, clip, prompt_dir,
               text_mode="unseen"):
    sys.path.insert(0, _here())
    import clone_eval_v2 as ce
    import soundfile as sf
    ns = types.SimpleNamespace(**read_settings(settings_json))
    ns.data_root = data_root
    ds = ce.load_dataset(ns, crop=float(getattr(ns, "max_full_seconds", 20.0)))

    lab = json.load(open(labels_json))
    spk = {r["index"]: str(r["speaker"]) for r in lab["records"]
           if r.get("text_mode") == text_mode}
    if not spk:
        raise SystemExit("no %s records in %s" % (text_mode, labels_json))

    out = []
    for i in sorted(spk):
        if clip == "full":
            # the waveform stays a torch tensor: trim_padding calls .abs()
            w = ce.trim_padding(ds[i]["waveform"].reshape(-1))
            w = np.asarray(w.detach().cpu().numpy()
                           if hasattr(w, "detach") else w,
                           dtype=np.float64).reshape(-1)
        else:
            p = os.path.join(prompt_dir, "%d.flac" % i)
            if not os.path.exists(p):
                raise SystemExit("missing prompt file %s" % p)
            w, sr = sf.read(p, dtype="float64")
            assert sr == SR, (p, sr)
            w = np.asarray(w).reshape(-1)
        out.append((i, spk[i], w))
    return out

def eer(gen, imp):
    gen = np.asarray(gen); imp = np.asarray(imp)
    ts = np.unique(np.concatenate([gen, imp]))
    best = (2.0, (float("nan"), float("nan")))
    for t in ts:
        far = float(np.mean(imp >= t)); frr = float(np.mean(gen < t))
        if abs(far - frr) < best[0]:
            best = (abs(far - frr), (float(t), 0.5 * (far + frr)))
    return best[1]

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--verifier", required=True,
                    choices=["resnet", "ecapa", "xvect", "campplus",
                             "resemblyzer"])
    ap.add_argument("--clip", default="prompt", choices=["full", "prompt"])
    ap.add_argument("--settings_json", required=True)
    ap.add_argument("--labels_json", required=True)
    ap.add_argument("--data_root", default="/kaggle/working/ls_root")
    ap.add_argument("--prompt_dir", default="/kaggle/working/e1a_clean")
    ap.add_argument("--onnx",
                    default="/kaggle/working/_verifiers/campplus.onnx")
    ap.add_argument("--far", type=float, default=0.01)
    ap.add_argument("--device", default="auto",
                    choices=["auto", "cpu", "cuda"])
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    device = (("cuda" if torch.cuda.is_available() else "cpu")
              if a.device == "auto" else a.device)
    clips = load_clips(a.settings_json, a.labels_json, a.data_root,
                       a.clip, a.prompt_dir)
    emb = build(a.verifier, device, a.onnx)
    E = np.stack([emb(w) for _, _, w in clips])
    spk = [s for _, s, _ in clips]
    n = len(clips)

    gen, imp = [], []
    for i in range(n):
        for j in range(i + 1, n):
            s = float(np.dot(E[i], E[j]))
            (gen if spk[i] == spk[j] else imp).append(s)
    gen = np.asarray(gen); imp = np.asarray(imp)
    thr = float(np.quantile(imp, 1.0 - a.far))
    t_eer, v_eer = eer(gen, imp)

    res = {"verifier": a.verifier, "model": getattr(emb, "name", a.verifier),
           "clip": a.clip, "n_clips": n, "n_speakers": len(set(spk)),
           "n_genuine": int(gen.size), "n_impostor": int(imp.size),
           "far_target": a.far, "threshold_far": thr,
           "genuine_mean": float(gen.mean()),
           "impostor_mean": float(imp.mean()),
           "impostor_max": float(imp.max()),
           "eer": float(v_eer), "eer_threshold": float(t_eer),
           "settings_json": a.settings_json, "labels_json": a.labels_json,
           "device": device,
           "procedure": "n13: all pairs among the clean eval clips; "
                        "threshold = (1-far) quantile of impostor scores; "
                        "genuine scores never used for the threshold."}
    json.dump(res, open(a.out, "w"), indent=1)
    print("%-11s clip=%-6s n=%d spk=%d gen=%d imp=%d  thr@%.0f%%FAR=%.14f  "
          "gen_mean=%.4f imp_mean=%.4f  EER=%.4f"
          % (a.verifier, a.clip, n, res["n_speakers"], gen.size, imp.size,
             100 * a.far, thr, gen.mean(), imp.mean(), v_eer))

if __name__ == "__main__":
    main()
