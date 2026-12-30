"""
src/eval/selfvc_eval.py -- self voice conversion attack (Ozer et al. 2026, arXiv:2601.20432)

Adds a 'selfvc' backend to clone_eval_v2 and runs its main(), so the protocol, records,
FAR, ECAPA and provenance are exactly those of the cloning evaluation. The watermarked audio
is converted back to its own speaker with kNN-VC (Baas et al. 2023, bshall/knn-vc via
torch.hub, prematched HiFi-GAN): every WavLM frame is replaced by the mean of its k nearest
frames in the matching set, here the watermarked clip itself (all audio the attacker can
download is watermarked). The text argument of the cloning protocol is ignored: content is
kept. Use --texts fixed and no --wer (WER against a target text is meaningless here).

    python src/eval/selfvc_eval.py --cloner selfvc --checkpoint CKPT --prompts 3,full \
        --texts fixed --ecapa --output results/ce_libri_selfvc_<tag>_p3.json ...
"""
import os, sys
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import torch
import clone_eval_v2 as ce
import cloner_watermark_eval as cwe

TOPK = int(os.environ.get("SELFVC_TOPK", "4"))


def load_selfvc(device, args):
    m = torch.hub.load("bshall/knn-vc", "knn_vc", prematched=True, trust_repo=True,
                       pretrained=True, device=device)
    print(f"[selfvc] kNN-VC loaded (prematched, topk={TOPK})")
    return m


def clone_selfvc(model, speaker_audio_16k, gen_text, tmp_dir, tag, ref_text, args):
    path = cwe.write_ref_wav(speaker_audio_16k, tmp_dir, f"svc_{tag}")
    query = model.get_features(path)
    matching = model.get_matching_set([path])
    out = model.match(query, matching, topk=TOPK)
    return out.reshape(1, 1, -1).float()


ce.BACKENDS["selfvc"] = (load_selfvc, clone_selfvc, "kNN-VC self conversion", None)

if __name__ == "__main__":
    ce.main()
