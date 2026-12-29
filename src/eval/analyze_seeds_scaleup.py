"""
src/eval/analyze_seeds_scaleup.py  (2026-12-29)

Speaker-level comparison of several clone-aware checkpoints with VoiceMark over
the 15 cloner x test-set cells, as pre-registered in
docs/preregistration_listening_scaleup_2026-12-29.md. Same method as Paper 1:
per-clip paired differences in bit accuracy, averaged within speaker, Wilcoxon
over speaker means, Holm over the cells that exist, 95% speaker-cluster
bootstrap intervals.

  python src/eval/analyze_seeds_scaleup.py \
      --group seeds=route2vmaug_R0,route2vmaug_R0s1,route2vmaug_R0s2 \
      --group scaleup=route2vmaug_S0,route2vmaug_S1,route2vmaug_S2 \
      --output results/seeds_scaleup_summary.json

A label L is read from results/ce_{set}_{cloner}_{L}_p3.json; a missing file is
reported as missing, never filled in.
"""

import argparse
import json
import os

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

SETS = ["libri", "ltc", "vctk"]
CLONERS = ["cosyvoice", "maskgct", "f5tts", "yourtts", "xtts"]


def load(results, s, c, label):
    f = os.path.join(results, f"ce_{s}_{c}_{label}_p3.json")
    if not os.path.exists(f):
        return None
    d = json.load(open(f))
    r = pd.DataFrame([x for x in d["records"] if x.get("status") == "ok" and x.get("text_mode") == "unseen"])
    r["traced"] = r["traced"].astype(str).str.lower().isin(["true", "1"])
    return r[["utterance_id", "speaker", "acc_clone", "traced"]]


def holm(ps):
    order = np.argsort(ps)
    out, m, run = [0.0] * len(ps), len(ps), 0.0
    for r, i in enumerate(order):
        run = max(run, min(1.0, (m - r) * ps[i]))
        out[i] = run
    return out


def speaker_test(a, b, B=10000, seed=11):
    m = a.merge(b, on=["utterance_id", "speaker"], suffixes=("_x", "_b"))
    m["d"] = m["acc_clone_x"].astype(float) - m["acc_clone_b"].astype(float)
    spk = m.groupby("speaker")["d"].mean()
    p = float(wilcoxon(spk).pvalue) if np.any(spk != 0) else 1.0
    groups = [g.values for _, g in m.groupby("speaker")["d"]]
    rng = np.random.default_rng(seed)
    boot = [np.concatenate([groups[i] for i in rng.integers(0, len(groups), len(groups))]).mean()
            for _ in range(B)]
    return dict(n_clips=int(len(m)), n_speakers=int(len(spk)), diff=float(m["d"].mean()),
                ci95=[float(x) for x in np.percentile(boot, [2.5, 97.5])], p=p,
                acc=float(m["acc_clone_x"].mean()), acc_vm=float(m["acc_clone_b"].mean()),
                traced=float(m["traced_x"].mean()), traced_vm=float(m["traced_b"].mean()))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--group", action="append", required=True, help="NAME=label1,label2,...")
    p.add_argument("--baseline", default="pretrained")
    p.add_argument("--results", default="results")
    p.add_argument("--output", required=True)
    a = p.parse_args()

    out = {"baseline": a.baseline, "groups": {}}
    for g in a.group:
        name, labels = g.split("=", 1)
        labels = labels.split(",")
        cells, missing = {}, []
        for s in SETS:
            for c in CLONERS:
                base = load(a.results, s, c, a.baseline)
                for L in labels:
                    x = load(a.results, s, c, L)
                    if x is None or base is None:
                        missing.append(f"{s}/{c}/{L}")
                        continue
                    cells[(s, c, L)] = speaker_test(x, base)
        for L in labels:
            keys = [k for k in cells if k[2] == L]
            for k, pa in zip(keys, holm([cells[k]["p"] for k in keys])):
                cells[k]["p_holm"] = pa
        per_cell = {}
        for s in SETS:
            for c in CLONERS:
                got = [cells[(s, c, L)] for L in labels if (s, c, L) in cells]
                if not got:
                    continue
                diffs = [x["diff"] for x in got]
                per_cell[f"{s}/{c}"] = dict(
                    n_seeds=len(got), diff_mean=float(np.mean(diffs)),
                    diff_min=float(np.min(diffs)), diff_max=float(np.max(diffs)),
                    acc_mean=float(np.mean([x["acc"] for x in got])), acc_vm=got[0]["acc_vm"],
                    n_significant=int(sum(x["p_holm"] < 0.05 for x in got)),
                    n_positive=int(sum(x["diff"] > 0 for x in got)))
        out["groups"][name] = dict(labels=labels, missing=missing, per_cell=per_cell,
                                   per_label={f"{k[0]}/{k[1]}/{k[2]}": v for k, v in cells.items()})
        print(f"\n== {name}: {labels}  (missing: {len(missing)})")
        for k, v in per_cell.items():
            print(f"  {k:16s} seeds={v['n_seeds']}  diff mean {v['diff_mean']:+.3f} "
                  f"[{v['diff_min']:+.3f}, {v['diff_max']:+.3f}]  significant {v['n_significant']}/{v['n_seeds']}")
    json.dump(out, open(a.output, "w"), indent=2)


if __name__ == "__main__":
    main()
