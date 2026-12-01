"""Recover all nine trial records from the runner's stdout or Cloud Run logs."""
import argparse
import base64
import gzip
import json
import subprocess
from collections import defaultdict
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--log-file", type=Path)
    source.add_argument("--execution", help="Cloud Run execution name")
    parser.add_argument("--project", help="Google Cloud project used for the execution")
    parser.add_argument("--job", help="Cloud Run job name")
    parser.add_argument("--output", type=Path, default=Path("hanoi32b_cloud_records.json"))
    args = parser.parse_args()
    if args.log_file:
        lines = args.log_file.read_text(encoding="utf-8", errors="replace").splitlines()
    else:
        if not args.project or not args.job:
            parser.error("--execution requires --project and --job")
        query = (
            f'resource.type="cloud_run_job" AND resource.labels.job_name="{args.job}" '
            f'AND labels."run.googleapis.com/execution_name"="{args.execution}" '
            'AND textPayload:"HANOIDATA|"'
        )
        entries = json.loads(subprocess.check_output([
            "gcloud", "logging", "read", query, "--project", args.project,
            "--limit=1500", "--format=json",
        ], encoding="utf-8"))
        lines = [entry.get("textPayload", "") for entry in entries]

    chunks = defaultdict(dict)
    for line in lines:
        line = line.strip()
        if line.startswith("HANOIDATA|"):
            _, name, offset, part = line.split("|", 3)
            index = int(offset)
            if index in chunks[name] and chunks[name][index] != part:
                raise ValueError(f"Conflicting payload for {name} chunk {index}")
            chunks[name][index] = part
    expected = {"settings", *(f"n{n:02d}_t{t:02d}" for n in (3, 5, 6) for t in range(1, 4))}
    if set(chunks) != expected:
        raise SystemExit(f"Wrong record set. Missing {sorted(expected - chunks.keys())}. "
                         f"Unexpected {sorted(chunks.keys() - expected)}.")
    records = {}
    for name, parts in sorted(chunks.items()):
        payload = "".join(parts[i] for i in range(len(parts)))
        records[name] = json.loads(gzip.decompress(base64.b64decode(payload, validate=True)))
    args.output.write_text(json.dumps(records, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"Recovered {len(records) - 1} trial records and settings")


if __name__ == "__main__":
    main()
