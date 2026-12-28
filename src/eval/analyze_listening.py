"""
src/eval/analyze_listening.py  (2026-12-29)

Scores the Paper 1 listening test exactly as pre-registered in
docs/preregistration_listening_scaleup_2026-12-29.md.

Inputs: the private key from export_listening_clips.py and the CSV files that
listeners downloaded from the page.

  python src/eval/analyze_listening.py --key listening_p1/listening_key.json \
      --csv "listening_p1/answers/*.csv" --output results/listening_p1.json

Rules (fixed before any rating is seen):
  * a listener is VALID if their mean anchor score is <= 2.0 and their mean
    original score is at least 1.0 above their mean anchor score;
  * only valid listeners enter the results; invalid ones are counted and listed;
  * MOS per condition with a 95% interval from 5,000 two-way bootstrap
    resamples (listeners and clips resampled independently);
  * primary comparisons: CAW - VoiceMark and CAW-Q - VoiceMark, as the mean of
    each listener's mean paired difference over clips, Wilcoxon signed-rank over
    listeners, Holm over the two;
  * secondary: each watermark - original, reported with intervals, no claim of
    "imperceptible" from a non-significant difference.
"""

import argparse
import glob
import json

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

ARMS = ["original", "voicemark", "caw", "cawq"]


def holm(ps):
    order = np.argsort(ps)
    out, m, run = [0.0] * len(ps), len(ps), 0.0
    for r, i in enumerate(order):
        run = max(run, min(1.0, (m - r) * ps[i]))
        out[i] = run
    return out


def two_way_boot(table, B=5000, seed=7):
    """table: listeners x clips array (NaN allowed). Returns 2.5/97.5 percentiles of the mean."""
    rng = np.random.default_rng(seed)
    L, C = table.shape
    vals = []
    for _ in range(B):
        li = rng.integers(0, L, L)
        ci = rng.integers(0, C, C)
        vals.append(np.nanmean(table[np.ix_(li, ci)]))
    return [float(x) for x in np.percentile(vals, [2.5, 97.5])]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--key", required=True)
    p.add_argument("--csv", required=True, help="glob of answer files")
    p.add_argument("--output", required=True)
    a = p.parse_args()

    key = pd.DataFrame(json.load(open(a.key))["items"])
    files = sorted(glob.glob(a.csv))
    ans = pd.concat([pd.read_csv(f, dtype={"listener": str}) for f in files], ignore_index=True)
    ans = ans.drop_duplicates(["listener", "code"], keep="last")
    df = ans.merge(key, on="code", how="inner")
    df["score"] = df["score"].astype(float)

    lst = df.groupby(["listener", "arm"])["score"].mean().unstack()
    valid = lst[(lst["anchor"] <= 2.0) & (lst["original"] - lst["anchor"] >= 1.0)].index.tolist()
    invalid = sorted(set(lst.index) - set(valid))
    d = df[df.listener.isin(valid)]

    out = {"files": len(files), "listeners_total": int(lst.shape[0]),
           "listeners_valid": len(valid), "listeners_invalid": invalid,
           "headphones": d.groupby("headphones")["listener"].nunique().to_dict(),
           "mos": {}, "primary": {}, "secondary": {}}
    if len(valid) < 2:
        out["note"] = "fewer than 2 valid listeners: nothing is reported"
        json.dump(out, open(a.output, "w"), indent=2)
        print(json.dumps(out, indent=2))
        return

    piv = {arm: d[d.arm == arm].pivot_table(index="listener", columns="utterance_id", values="score")
           for arm in ARMS + ["anchor"]}
    for arm, t in piv.items():
        out["mos"][arm] = dict(mean=float(np.nanmean(t.values)), ci95=two_way_boot(t.values),
                               n_ratings=int(np.isfinite(t.values).sum()))

    def compare(x, y):
        tx, ty = piv[x].align(piv[y], join="inner", axis=None)
        diff = tx.values - ty.values
        per_listener = np.nanmean(diff, axis=1)
        p = float(wilcoxon(per_listener).pvalue) if np.any(per_listener != 0) else 1.0
        return dict(mean_diff=float(np.nanmean(diff)), ci95=two_way_boot(diff),
                    n_listeners=int(len(per_listener)), p_wilcoxon=p)

    prim = {"caw_minus_voicemark": compare("caw", "voicemark"),
            "cawq_minus_voicemark": compare("cawq", "voicemark")}
    adj = holm([v["p_wilcoxon"] for v in prim.values()])
    for (k, v), pa in zip(prim.items(), adj):
        v["p_holm"] = pa
    out["primary"] = prim
    for arm in ["voicemark", "caw", "cawq"]:
        out["secondary"][f"{arm}_minus_original"] = compare(arm, "original")

    json.dump(out, open(a.output, "w"), indent=2)
    print(f"valid listeners: {len(valid)} of {lst.shape[0]} (invalid: {invalid})")
    for arm, v in out["mos"].items():
        print(f"  MOS {arm:9s} {v['mean']:.2f}  [{v['ci95'][0]:.2f}, {v['ci95'][1]:.2f}]")
    for k, v in {**out["primary"], **out["secondary"]}.items():
        print(f"  {k:24s} {v['mean_diff']:+.2f}  [{v['ci95'][0]:+.2f}, {v['ci95'][1]:+.2f}]  "
              f"p={v['p_wilcoxon']:.3g}" + (f"  holm={v['p_holm']:.3g}" if "p_holm" in v else ""))


if __name__ == "__main__":
    main()
