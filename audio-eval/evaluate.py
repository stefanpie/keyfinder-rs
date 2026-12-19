"""Evaluate exact-or-relative stereo accuracy. Run from the repo root with NumPy."""

import argparse
import csv
import hashlib
import json
from pathlib import Path
import subprocess

import numpy as np


NOTES = "C Db D Eb E F Gb G Ab A Bb B".split()
FLATS = {"C#": "Db", "D#": "Eb", "F#": "Gb", "G#": "Ab", "A#": "Bb"}
ROOT = Path("audio-eval")


def family(tag):
    """Represent a relative pair by its major tonic, e.g. C and Am both map to 0."""
    if tag in ("Silence", "Unknown"):
        return -1
    note = tag.removesuffix("m")
    tonic = NOTES.index(FLATS.get(note, note))
    return (tonic + 3 * tag.endswith("m")) % 12


def rerank(scores, truth, folds):
    # One shared 12-weight model: rotate the scores so each candidate
    # occupies position zero, avoiding a learned preference for specific keys.
    centered = scores - scores.mean(axis=1, keepdims=True)
    normalized = centered / np.maximum(centered.std(axis=1, keepdims=True), 1e-12)
    x = np.stack([np.roll(normalized, -i, axis=1) for i in range(12)], axis=1)
    predictions = np.empty_like(truth)
    for fold in range(5):
        train = folds != fold
        features = x[train]
        target = x[train, truth[train]]
        # Newton updates for regularized multinomial logistic regression.
        w = np.zeros(12)
        for _ in range(28):
            logits = features @ w
            p = np.exp(logits - logits.max(axis=1, keepdims=True))
            p /= p.sum(axis=1, keepdims=True)
            mean = (p[:, :, None] * features).sum(axis=1)
            gradient = (mean - target).mean(axis=0) + 0.1 * w
            if np.linalg.norm(gradient) < 1e-6:
                break
            delta = features - mean[:, None, :]
            hessian = np.einsum("ij,ijk,ijl->kl", p, delta, delta) / len(features)
            w -= np.linalg.solve(hessian + 0.1 * np.eye(12), gradient)
        predictions[~train] = (x[~train] @ w).argmax(axis=1)
    return predictions


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--binary", default="target/release/keyfinder-rs")
    parser.add_argument("--jobs", type=int, default=4)
    args = parser.parse_args()
    with (ROOT / "subset.csv").open() as stream:
        index = list(csv.DictReader(stream))
    paths = [str(ROOT / "audio" / f"{int(r['track_id']):06}.mp3") for r in index]
    if len(set(paths)) != len(paths):
        raise ValueError("Duplicate track IDs")
    labels = [r["key_and_mode"] for r in index]
    truth = np.array([family(k + "m" * (mode.lower() == "minor"))
                      for k, mode in (label.split() for label in labels)])
    folds = np.empty(len(paths), dtype=int)
    for label in set(labels):
        ids = [i for i, name in enumerate(labels) if name == label]
        for j, i in enumerate(sorted(ids, key=lambda i: hashlib.sha256(paths[i].encode()).digest())):
            folds[i] = j % 5

    cmd = [args.binary, "--json", "--jobs", str(args.jobs), "--", *paths]
    rows = json.loads(subprocess.check_output(cmd))
    if [r["file"] for r in rows] != paths or any(r["status"] != "ok" for r in rows):
        raise ValueError("Incomplete analysis or failed tracks")
    predicted = np.array([family(r["key_tag"]) for r in rows])
    scores = np.zeros((len(rows), 12))
    for i, row in enumerate(rows):
        candidates = [(row["key_tag"], row["similarity"])]
        candidates.extend((a["key"], a["similarity"]) for a in row["alternatives"])
        for tag, score in candidates:
            group = family(tag)
            if group >= 0:
                scores[i, group] = max(scores[i, group], score)

    ranking = np.argsort(-scores, axis=1, kind="stable")
    rank = np.argmax(ranking == truth[:, None], axis=1) + 1
    ordered = np.sort(scores, axis=1)
    margin = (ordered[:, -1] - ordered[:, -2]) / np.maximum(ordered[:, -1], 1e-12)
    # Simulations only. The CLI does not report the retained energy fraction.
    tonal = np.array([r["tonal_strength"] >= 0.2 for r in rows])
    accepted = tonal & (margin >= 0.001)
    trial = rerank(scores, truth, folds)
    for name, result in [
        ("Default", predicted),
        ("Compare distinct relative pairs", np.where(accepted, ranking[:, 0], -1)),
        ("Ignore margin", np.where(tonal, ranking[:, 0], -1)),
        ("Rerank with current abstentions", np.where(predicted >= 0, trial, -1)),
        ("Rerank with pair margin", np.where(accepted, trial, -1)),
        ("Rerank without margin", np.where(tonal, trial, -1)),
    ]:
        ok = result == truth
        wins = np.sum(ok & (predicted != truth))
        losses = np.sum(~ok & (predicted == truth))
        print(f"{name:36} {ok.sum()}/{len(rows)} ({ok.mean():.1%})  +{wins} -{losses}")

    with (ROOT / "stereo_diagnostics.csv").open("w", newline="") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(["track_id", "reference", "prediction", "outcome", "reference_pair_rank",
                         "confidence", "pair_margin", "fold", "trial_major_tonic", "trial_correct"])
        for i, row in enumerate(rows):
            if predicted[i] < 0:
                outcome = row["key_tag"]
            elif predicted[i] == truth[i]:
                outcome = "correct"
            else:
                outcome = {7: "fifth above", 5: "fifth below"}.get(
                    (predicted[i] - truth[i]) % 12, "other miss")
            writer.writerow([index[i]["track_id"], labels[i], row["key_tag"], outcome, rank[i],
                             row["confidence"], margin[i], folds[i] + 1,
                             NOTES[trial[i]] if accepted[i] else "Unknown",
                             int(accepted[i] and trial[i] == truth[i])])


if __name__ == "__main__":
    main()
