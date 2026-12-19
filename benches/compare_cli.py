"""Time two release binaries and require byte-identical successful JSON output."""

import argparse
import json
from pathlib import Path
from statistics import median
import subprocess
from time import perf_counter


def compare(args, stereo):
    flags = ["--json", "--jobs", str(args.jobs)]
    commands = []
    for binary in (args.baseline, args.candidate):
        binary = binary.resolve()
        # Releases predating --mono already downmix by default.
        help_text = subprocess.check_output([binary, "--help"])
        mode_flags = ["--stereo"] if stereo else (["--mono"] if b"--mono " in help_text else [])
        commands.append([binary, *flags, *mode_flags, "--", *args.files])
    if args.pipeline:
        commands[1].insert(1, "--pipeline")
    timings = [[], []]
    reference = None
    for run in range(args.runs):
        # Alternate order to distribute file cache and thermal effects.
        for index in ([0, 1] if run % 2 == 0 else [1, 0]):
            start = perf_counter()
            output = subprocess.check_output(commands[index])
            timings[index].append(perf_counter() - start)
            if reference is None:
                rows = json.loads(output)
                if len(rows) != len(args.files) or any(row["status"] != "ok" for row in rows):
                    raise SystemExit("Baseline failed to analyze all files")
                reference = output
            elif output != reference:
                raise SystemExit(f"Output mismatch for {commands[index][0]} with {flags}")
    old, new = map(median, timings)
    mode = "stereo" if stereo else "mono"
    print(f"{mode}: {old:.3f}s -> {new:.3f}s ({old / new:.2f}x), identical JSON")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("baseline", type=Path)
    parser.add_argument("candidate", type=Path)
    parser.add_argument("files", nargs="+")
    parser.add_argument("--pipeline", action="store_true",
                        help="Enable pipelined decoding on the candidate only")
    parser.add_argument("--jobs", type=int, default=1)
    parser.add_argument("--runs", type=int, default=3)
    options = parser.parse_args()
    if min(options.jobs, options.runs) < 1:
        parser.error("--jobs and --runs must be positive")
    for use_stereo in (False, True):
        compare(options, use_stereo)
