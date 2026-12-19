# Stereo key accuracy

The release CLI default matched the previous explicit stereo JSON for all 240
MP3s. Each of the 24 keys has 10 examples. The index supplies the reference
labels. Each relative pair counts as one correct answer, so C major and A
minor both count for either reference. Enharmonic spellings also match.
An unknown result counts as a miss.

## What failed

Of 240 tracks, 126 matched exactly and 22 matched the relative key, for
**148 correct (61.7%)**. Major references scored 66/120 and minor references
82/120. Of the 92 misses, 41 were one step away on the circle of fifths after
mapping each pair to its major tonic. Of those 41, the detector chose the
fifth above 30 times and the fifth below 11 times. Another 17 were unknown
and 34 fell elsewhere.

The analysis ranks each pair by its stronger member's cosine similarity.
Before rejection, the correct pair ranked first on 158 tracks and second on
44 more. This puts it in the top two on 202/240 (84.2%). This is candidate
coverage, not the accuracy of a working selection rule.

* On 001546, the detector chose E over the reference A major. The A/F♯m
  pair ranked second and the experimental model recovered it.
* On 018715, G minor and B♭ major nearly tied. Both count for the B♭ major
  reference. The gap to the best distinct pair was 1.43%, well above the
  current 0.1% cutoff, yet the CLI returned Unknown.
* On 083330, the two leaders were D minor and F major. The same change
  would have produced a wrong answer for C major instead of Unknown.

## Experiments

| Rule | Correct | Accuracy | Recovered | Lost |
|---|---:|---:|---:|---:|
| Current CLI | 148 | 61.7% | — | — |
| Compare the winner with the next distinct pair | 152 | 63.3% | 4 | 0 |
| Skip the margin check | 157 | 65.4% | 9 | 0 |
| Rerank and keep all current abstentions | 157 | 65.4% | 17 | 8 |
| Rerank and use the distinct-pair margin | 161 | 67.1% | 21 | 8 |
| Rerank without a margin check | 163 | 67.9% | 23 | 8 |

Sixteen unknowns fell below the margin cutoff. One had low tonal strength.
The pair-margin rule alone releases five unknowns and gets four of them
right. Simply disabling the margin would release 16 and get nine right.
The simulations retain the 0.2 tonal-strength floor. The CLI does not export
the retained-energy fraction, so these are offline simulations.

The reranker uses the pattern of all 12 pair scores relative to each
candidate. One regularized logistic model shares weights across transpositions.
Each prediction is made by a model fitted to the other four folds. Each fold
has 48 tracks, two per key. The pair-margin variant scored 33, 33, 33, 31
and 31 correct against 30, 30, 28, 31 and 29 for the CLI. It recovered 11
of the fifth errors, four unknowns and six other misses. Eight previously
correct answers regressed, including 082919 (A to the D/Bm pair).

These estimates are exploratory. Several scoring rules were examined on this
same subset, and the split does not separate artists. Test the reranker on
fresh labeled audio before changing production classification or automatic
renaming. Prefer comparing distinct pairs as the first change. Keep a
separate measure of major/minor ambiguity for the actual filename tag.

## Reproduce

Run from the repository root with Python 3 and NumPy available.

```sh
cargo build --release --locked
python3 audio-eval/evaluate.py --jobs 10
```

[Per-track results](stereo_diagnostics.csv) include the CLI prediction,
reference pair rank, gap between the top two distinct pairs, validation fold
and the experimental reranked pair after the pair-margin check. Trial labels
identify each pair by its major tonic. No experimental model is loaded by
the CLI.
