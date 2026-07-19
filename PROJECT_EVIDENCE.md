# Project evidence

This file records the claims that are safe to reuse in a CV.

## Verified implementation claim

Implemented Chinese word segmentation from scratch using BMES tagging,
smoothed HMM probabilities, constrained log-space Viterbi decoding,
unknown-character handling, a command-line interface, and
character-preservation checks.

Evidence:

- `chinese_word_segmentation.py`
- `test_chinese_word_segmentation.py`

## Verified evaluation claim

Reached 0.9778 boundary F1 and 0.7333 exact-sentence accuracy on the included
small held-out coursework set; 7 unit tests pass.

Verification performed on 2026-07-19 with Python 3.12.10:

```bash
python chinese_word_segmentation.py
python -m unittest -v test_chinese_word_segmentation.py
```

## Required qualification

The dataset contains 99 training sentences and 15 held-out sentences and is
not a standard benchmark. Any CV, portfolio, or interview description must
retain that limitation.

