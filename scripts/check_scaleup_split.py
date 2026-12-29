"""
scripts/check_scaleup_split.py  (2026-12-29)

Gate for the training scale-up. Run BEFORE any scale-up training. It exits with
status 1, and nothing may be trained, unless every check passes:

  G1  the published LibriSpeech held-out split (n_speakers=60, 20 x 5) rebuilt now
      matches, clip for clip, the 100 utterance_ids stored in a committed result
      file (default results/ce_libri_f5tts_pretrained_p3.json);
  G2  the scale-up training set starts with exactly the published 900 training
      utterances, in the same order;
  G3  no extra speaker appears in the published training set, in the 20- or the
      100-speaker evaluation split;
  G4  the number of added utterances is what was asked for.

Usage (Kaggle):
  python scripts/check_scaleup_split.py --data_root /tmp/data/librispeech \
      --extra_train_speakers 90 --extra_utterances_per_speaker 15 \
      --output results/scaleup_gates/split_check_2026-12-29.json
"""

import argparse
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "src", "data"))

from librispeech import LibriSpeechSubset  # noqa: E402
from librispeech_extended import LibriSpeechExtendedTrain  # noqa: E402


def ids(ds):
    return [ds._full_dataset._walker[i] for i in ds._subset_indices]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data_root", default="/tmp/data/librispeech")
    p.add_argument("--reference", default="results/ce_libri_f5tts_pretrained_p3.json")
    p.add_argument("--extra_train_speakers", type=int, default=90)
    p.add_argument("--extra_utterances_per_speaker", type=int, default=15)
    p.add_argument("--output", default="results/scaleup_gates/split_check_2026-12-29.json")
    a = p.parse_args()

    common = dict(root=a.data_root, n_speakers=60, utterances_per_speaker=15,
                  sample_rate=16000, crop_seconds=3.0)
    out = {}

    ev20 = LibriSpeechSubset(n_eval_speakers=20, eval_utterances_per_speaker=5, split="eval", **common)
    ref = json.load(open(a.reference))
    ref_ids = []
    for r in ref["records"]:
        if r.get("utterance_id") not in ref_ids:
            ref_ids.append(r.get("utterance_id"))
    now = ids(ev20)
    out["G1_eval_split_matches_committed"] = (now == ref_ids)
    out["G1_detail"] = dict(n_now=len(now), n_ref=len(ref_ids),
                            n_equal=sum(x == y for x, y in zip(now, ref_ids)))

    base_tr = LibriSpeechSubset(n_eval_speakers=20, eval_utterances_per_speaker=5, split="train", **common)
    ext = LibriSpeechExtendedTrain(extra_speakers=a.extra_train_speakers,
                                   extra_utterances_per_speaker=a.extra_utterances_per_speaker,
                                   n_eval_speakers=20, eval_utterances_per_speaker=5, **common)
    b, e = ids(base_tr), ids(ext)
    out["G2_base_training_set_unchanged"] = (e[:len(b)] == b)
    out["G2_detail"] = dict(n_base=len(b), n_total=len(e))

    extra = set(ext.extra_speaker_ids)
    ev100 = LibriSpeechSubset(n_eval_speakers=100, eval_utterances_per_speaker=5, split="eval", **common)
    spk = lambda L: {x.split("-")[0] for x in L}
    out["G3_disjoint"] = (extra.isdisjoint(spk(b)) and extra.isdisjoint(spk(now))
                          and extra.isdisjoint(spk(ids(ev100))))
    out["G3_detail"] = dict(n_extra_speakers=len(extra),
                            overlap_train=len(extra & spk(b)), overlap_eval20=len(extra & spk(now)),
                            overlap_eval100=len(extra & spk(ids(ev100))))

    want = a.extra_train_speakers * a.extra_utterances_per_speaker
    out["G4_added_count"] = (len(e) - len(b) == want)
    out["G4_detail"] = dict(added=len(e) - len(b), wanted=want)

    out["ALL_PASS"] = all(v for k, v in out.items() if k.startswith("G") and not k.endswith("detail"))
    os.makedirs(os.path.dirname(a.output) or ".", exist_ok=True)
    json.dump(out, open(a.output, "w"), indent=2)
    for k, v in out.items():
        print(f"{k}: {v}")
    if not out["ALL_PASS"]:
        print("\n*** GATE FAILED: do not train. ***")
        sys.exit(1)
    print("\nAll gates pass.")


if __name__ == "__main__":
    main()
