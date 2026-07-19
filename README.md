# BMES HMM Chinese Word Segmentation

A dependency-free Chinese word segmenter implemented from scratch with a
first-order Hidden Markov Model (HMM) and BMES tags.

## What it implements

- BMES conversion for whitespace-segmented training sentences
- additive smoothing for start, transition, and emission probabilities
- legal-transition constraints in log-space Viterbi decoding
- unknown-character handling
- boundary precision, recall, F1, and exact-sentence evaluation
- input-character preservation checks
- a command-line interface and unit tests

## Requirements

- Python 3.10 or later
- no third-party packages

## Run the experiment

```bash
python chinese_word_segmentation.py --input "南京市长江大桥"
```

With the included small coursework corpus, the default run reports:

- 99 training sentences
- 15 held-out sentences
- 427-character training vocabulary
- 0.9778 boundary F1
- 0.7333 exact-sentence accuracy

Run the tests:

```bash
python -m unittest -v test_chinese_word_segmentation.py
```

## Data format

Each UTF-8 line contains one sentence with spaces marking gold word
boundaries. Blank lines are ignored.

```text
南京市 长江大桥
```

## Repository structure

```text
.
├── chinese_word_segmentation.py
├── test_chinese_word_segmentation.py
├── data/
│   ├── train.txt
│   └── test.txt
└── PROJECT_EVIDENCE.md
```

## Limitations

The included data is a small constructed coursework corpus, not a standard
Chinese word-segmentation benchmark. The reported metrics describe only the
included 15-sentence held-out set and should not be interpreted as general
state-of-the-art performance.

