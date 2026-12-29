"""
src/data/librispeech_extended.py

Training-set scale-up that leaves every evaluation split unchanged.

Why this file exists: in LibriSpeechSubset the evaluation speakers are the
slice all_speakers[n_speakers : n_speakers + n_eval_speakers] of one seeded
shuffle, so raising n_speakers moves the whole evaluation set (measured on
2026-11-12: 0 of 100 clips survive going from 60 to 150 training speakers).

This wrapper keeps n_speakers = 60, so the base class builds exactly the
published 900-utterance training set and the published evaluation split, and
then APPENDS utterances from extra speakers taken from the far end of the same
shuffle: all_speakers[extra_offset : extra_offset + extra_speakers].
With extra_offset = 160 the extra speakers can never overlap an evaluation set
of up to 100 speakers (slots 60..159). train-clean-100 has 251 speakers, so at
most 91 extra speakers are available.

The extra utterances are chosen with their own RNG, so the base split, and
therefore every published result, is untouched. scripts/check_scaleup_split.py
verifies this against the committed result files before any training.
"""

import random

from librispeech import LibriSpeechSubset


class LibriSpeechExtendedTrain(LibriSpeechSubset):
    def __init__(self, extra_speakers=0, extra_utterances_per_speaker=15,
                 extra_offset=160, extra_seed=20261229, **kwargs):
        kwargs = dict(kwargs)
        kwargs["split"] = "train"
        super().__init__(**kwargs)
        self.base_train_count = len(self._subset_indices)
        self.extra_speaker_ids = []
        if extra_speakers <= 0:
            return

        spk_to_idx = {}
        for idx, fileid in enumerate(self._full_dataset._walker):
            spk_to_idx.setdefault(fileid.split("-")[0], []).append(idx)
        all_speakers = sorted(spk_to_idx)
        random.Random(self.seed).shuffle(all_speakers)  # same first draw as the base class

        n_base = kwargs.get("n_speakers", 30)
        n_eval_max = extra_offset - n_base
        if n_eval_max < 100:
            raise ValueError(f"extra_offset={extra_offset} leaves room for only {n_eval_max} "
                             f"evaluation speakers; use at least {n_base + 100}")
        pool = all_speakers[extra_offset:]
        if extra_speakers > len(pool):
            raise ValueError(f"asked for {extra_speakers} extra speakers, only {len(pool)} "
                             f"remain after slot {extra_offset}")
        extra = pool[:extra_speakers]
        protected = set(all_speakers[:extra_offset])
        assert protected.isdisjoint(extra), "BUG: extra speakers overlap the train/eval slots"

        rng = random.Random(extra_seed)
        added = []
        for spk in extra:
            idx = list(spk_to_idx[spk])
            rng.shuffle(idx)
            added.extend(idx[:extra_utterances_per_speaker])
        self._subset_indices = list(self._subset_indices) + added
        self.extra_speaker_ids = extra
        print(f"[LibriSpeechExtendedTrain] base {self.base_train_count} utterances "
              f"(n_speakers={n_base}) + {len(added)} from {len(extra)} extra speakers "
              f"(slots {extra_offset}..{extra_offset + len(extra) - 1}) = {len(self._subset_indices)}")
