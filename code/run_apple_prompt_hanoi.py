"""Collect nine hosted Hanoi responses with the published Apple prompt."""
import argparse
import concurrent.futures
import csv
import json
import subprocess
import time
from pathlib import Path
from urllib.error import HTTPError
from urllib.request import Request, urlopen

MODEL = "deepseek-ai/deepseek-v4.1-flash-1017-maas"
TEMPERATURE = 1.0
CAP = 64_000
DISKS = (3, 5, 6)
SOURCE = "https://arxiv.org/abs/2506.06941v2"


def write_json(path, value):
    pending = path.with_suffix(".tmp")
    pending.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    pending.replace(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path, help="Run directory containing the Apple prompt files")
    parser.add_argument("--project", required=True)
    args = parser.parse_args()
    run = args.run
    stages = run / "prompts"
    system = (stages / "system.txt").read_text(encoding="utf-8").rstrip("\n")
    template = (stages / "user_template.txt").read_text(encoding="utf-8").rstrip("\n")
    (run / "responses").mkdir(exist_ok=True)
    trials = [(n, t, f"prompts/n{n:02d}.txt", f"responses/n{n:02d}_t{t:02d}.txt")
              for n in DISKS for t in range(1, 4)]
    for n in DISKS:
        (stages / f"n{n:02d}.txt").write_text(template.replace("{N}", str(n)), encoding="utf-8")
    with (run / "trials.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(("disks", "trial", "prompt_file", "response_file"))
        writer.writerows(trials)
    write_json(run / "run_settings.json", {
        "model": MODEL, "provider": "Google Cloud Model Garden", "location": "global",
        "temperature": TEMPERATURE, "generation_cap": CAP, "seed": "managed API default",
        "trials": len(trials), "disk_counts": DISKS, "prompt_source": SOURCE,
        "prompt_section": "Appendix A.2.1, pp. 20–21", "prompt_roles": ["system", "user"],
    })
    token = subprocess.check_output(["gcloud", "auth", "print-access-token"], text=True).strip()
    url = (f"https://aiplatform.googleapis.com/v1/projects/{args.project}/locations/global/"
           "endpoints/openapi/chat/completions")

    def collect(row):
        disks, trial, prompt, output = row
        answer = run / output
        raw = answer.with_suffix(".json")
        if raw.exists():
            payload = json.loads(raw.read_text(encoding="utf-8"))
        else:
            request = Request(url, json.dumps({
                "model": MODEL, "max_tokens": CAP, "temperature": TEMPERATURE,
                "messages": [{"role": "system", "content": system},
                             {"role": "user", "content": (run / prompt).read_text(encoding="utf-8")}],
            }).encode(), {"Authorization": f"Bearer {token}", "Content-Type": "application/json"})
            for attempt in range(3):
                try:
                    with urlopen(request, timeout=540) as response:
                        payload = json.load(response)
                    break
                except HTTPError as error:
                    if error.code not in (429, 503) or attempt == 2:
                        raise RuntimeError(f"Vertex HTTP {error.code}: "
                                           f"{error.read(1600).decode(errors='replace')}") from None
                    time.sleep(5 * (attempt + 1))
            write_json(raw, payload)
        choice = payload["choices"][0]
        answer.write_text(choice["message"].get("content") or "", encoding="utf-8")
        print(f"{disks} disks / trial {trial}: {choice.get('finish_reason')}, "
              f"{payload.get('usage', {}).get('completion_tokens')} completion tokens", flush=True)

    collect(trials[0])
    with concurrent.futures.ThreadPoolExecutor(max_workers=3) as pool:
        list(pool.map(collect, trials[1:]))
    print("ALL_NINE_FINISHED", flush=True)


if __name__ == "__main__":
    main()
