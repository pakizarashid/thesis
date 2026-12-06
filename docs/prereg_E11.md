# Pre-registration E11

================================================================================
E11 - PRE-REGISTRATION: does the encoder-specificity contrast replicate on a
third cloning system?
================================================================================

Registered 2026-12-07T20:40Z (2026-12-07 01:40 PKT).

STATUS OF THE DATA AT REGISTRATION TIME. The CosyVoice three-arm run was
started at approximately 01:31 PKT and is in progress. No CosyVoice clone
audio had been generated, scored or inspected at the time of writing.

WHAT IS POST-HOC. The analysis in results/generalisation_table.json is
POST-HOC. Its statistic was chosen after inspecting mean-similarity tables.
It is labelled post-hoc wherever it is reported. E11 does not retroactively
legitimise it.

THE FINDING UNDER TEST. In mean cosine similarity - the baseline's own
reported metric, no verifier threshold entering the computation - define per
method

    D = (reduction on the held-out verifier)
      - (reduction on the baseline's own encoder)

each reduction relative to that series' own unprotected control, both means
over speaker-level means. contrast = D(ours) - D(baseline).

Observed, speaker-level bootstrap, 10,000 draws, 2.5/97.5 percentiles:

  series                 D(ours)                 D(baseline)             contrast
  F5-TTS clean      +0.040 [+0.012,+0.068]  -0.196 [-0.226,-0.168]  +0.237 [+0.197,+0.276]
  XTTS clean        -0.075 [-0.106,-0.045]  -0.142 [-0.181,-0.105]  +0.067 [+0.015,+0.124]
  F5-TTS watermarked +0.011 [-0.010,+0.032] -0.135 [-0.160,-0.111]  +0.146 [+0.118,+0.175]

ARMS. CosyVoice2-0.5B, three arms from results/anticlone/prompts/E1A/<arm>/
<arm>: clean_ctrl (unprotected control), clean_lev60 (ours), clean_vguard
(the baseline, our execution of their released code at published settings).
Identical prompts, 100 clips, 20 held-out speakers, unseen text mode.

ANALYSIS - FROZEN. Existing generalisation cell with one SERIES entry added.
Same metrics (sim_ecapa as own encoder, sim_resemblyzer as held-out), same
reduction definition, same speaker-level bootstrap, NBOOT = 10000, seed
20261207, same percentiles, same primary statistic. No verifier threshold
enters. No metric substituted, no arm swapped, statistic not reselected
after seeing output.

PREDICTIONS.
  P1. D(baseline) < 0 with its 95% CI excluding zero.
  P2. contrast > 0 with its 95% CI excluding zero.
  P3. contrast > +0.06, the standing verdict threshold of this thesis.
P1 and P2 are the test. P3 is the effect-size requirement; positive and
significant but below +0.06 counts as replication in direction only.

FALSIFICATION. If P2 fails, the encoder-specificity claim does NOT replicate
on a third cloning system and is reported as holding on two and failing on a
third, with the CosyVoice numbers printed in full. It will not be re-analysed
with a different statistic, a different held-out verifier or a different arm,
and this registration will not be amended after the fact to accommodate it.
If P1 fails while P2 holds, the contrast arises some other way and is
reported as unexplained rather than as support. Fewer than 20 usable records
on any arm means the series is reported unusable and no contrast computed -
the same floor already applied to the YourTTS failure.

MULTIPLE COMPARISONS. Four series, Holm within the family of contrasts. The
CIs above are uncorrected and labelled as such.

WHAT THIS CANNOT ESTABLISH. E11 tests replication of a generalisation
contrast. It does not establish better protection overall - on the baseline's
own encoder the baseline is stronger on F5-TTS, reported unchanged. It does
not establish equal perceptual cost: our arm is not an eps-bounded
perturbation (measured L-inf 0.364 against the baseline's 0.03137, which is
exactly 1.00x the published eps = 8/255), so the two methods are in different
constraint classes and a matched-distortion control remains owed.

A FOURTH SERIES IS NOT A FOURTH INDEPENDENT TEST. All four share one corpus
(LibriSpeech), one held-out verifier (Resemblyzer), one protected-prompt set
and one checkpoint. Replication across cloning systems is replication across
the attack, not across the evaluation. Stated as a limitation.

--------------------------------------------------------------------------------
E11 - ERRATUM 1: file paths, recorded 2026-12-07T20:45Z (01:45 PKT)
--------------------------------------------------------------------------------

Still before any CosyVoice data existed. The registration described the
analysis as reading three jsons under results/cosy5/. The clone cell writes
clone jsons to results/xcloner/ce_{arm}_cosyvoice_100.json; results/cosy5/
holds only supplementary verifier score files. The analysis paths were
corrected to the former.

This changes WHICH FILE IS READ, not what is computed from it. Metrics,
reduction definition, primary statistic, bootstrap (10,000 draws, seed
20261207), percentiles, the three predictions and the 20-record usability
floor are unchanged. No CosyVoice value had been computed or seen.
