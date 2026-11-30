"""Run the fixed-seed local DeepSeek 7B Tower of Hanoi experiment."""

import argparse
import csv
import json
import os
import subprocess
import sys
from pathlib import Path
from urllib.request import urlopen

from hanoi import prepare, score


CODE = Path(__file__).resolve().parent
DISK_COUNTS = (2, 3, 5, 6, 7, 9)
MODEL = "deepseek-r1:7b"
CONTEXT_TOKENS = 16384
GENERATION_CAP = 12288
TRIALS_PER_SIZE = 3


def api(port, route):
    with urlopen(f"http://127.0.0.1:{port}/api/{route}", timeout=30) as response:
        return json.load(response)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("destination", type=Path)
    parser.add_argument("--port", type=int, default=11434)
    parser.add_argument("--jobs", type=int, default=1)
    args = parser.parse_args()
    destination = args.destination.resolve()
    if not destination.exists():
        prepare(destination, min(DISK_COUNTS), max(DISK_COUNTS), TRIALS_PER_SIZE)
        manifest = destination / "trials.csv"
        with manifest.open(newline="", encoding="utf-8") as handle:
            rows = list(csv.DictReader(handle))
        with manifest.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, list(rows[0]))
            writer.writeheader()
            writer.writerows(row for row in rows if int(row["disks"]) in DISK_COUNTS)

    image = next(row for row in api(args.port, "tags")["models"] if row["name"] == MODEL)
    gpu = subprocess.check_output(["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"],
                                  text=True).splitlines()[0].strip()
    config = dict(model=MODEL, digest=image["digest"], ollama=api(args.port, "version")["version"],
                  gpu=gpu, quantization=image["details"]["quantization_level"],
                  kv_cache=os.environ.get("OLLAMA_KV_CACHE_TYPE", "server default"),
                  flash_attention=os.environ.get("OLLAMA_FLASH_ATTENTION", "server default"),
                  planned_disk_counts=list(DISK_COUNTS), trials_per_size=TRIALS_PER_SIZE,
                  options=dict(temperature=0.6, num_ctx=CONTEXT_TOKENS, num_predict=GENERATION_CAP))
    config_path = destination / "local_config.json"
    if config_path.exists() and config != json.loads(config_path.read_text(encoding="utf-8")):
        raise ValueError("The existing trial folder was created with another configuration.")
    config_path.write_text(json.dumps(config, indent=2) + "\n", encoding="utf-8")

    command = [sys.executable, "-u", str(CODE / "run_ollama.py"), str(destination),
               "--port", str(args.port), "--model", MODEL, "--max-tokens", str(GENERATION_CAP),
               "--context-tokens", str(CONTEXT_TOKENS), "--jobs", str(args.jobs)]
    subprocess.run([*command, "--disks", "2", "3", "5", "--through-trial", "2"], check=True)
    score(destination)
    subprocess.run(command, check=True)
    score(destination)
    subprocess.run([sys.executable, str(CODE / "hanoi.py"), "plot", str(destination),
                    "--model", "DeepSeek-R1 Distill Qwen 7B"], check=True)


if __name__ == "__main__":
    main()
