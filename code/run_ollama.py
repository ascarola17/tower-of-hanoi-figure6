"""Collect independent trials from a locally installed Ollama model."""

import argparse
import csv
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.request import Request, urlopen

MODEL = "qwen3.5:4b"
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("--model", default=MODEL, help="Installed Ollama model tag")
    parser.add_argument("--port", type=int, default=11434)
    parser.add_argument("--disks", type=int, nargs="+")
    parser.add_argument("--through-trial", type=int)
    parser.add_argument("--max-tokens", type=int, default=4096)
    parser.add_argument("--context-tokens", type=int, default=8192)
    parser.add_argument("--jobs", type=int, default=1)
    args = parser.parse_args()
    if not 1 <= args.max_tokens < args.context_tokens:
        parser.error("Generation budget must be positive and smaller than the context size.")
    if args.jobs < 1:
        parser.error("At least one worker is required.")
    base_options = {
        "temperature": 0.6, "num_ctx": args.context_tokens, "num_predict": args.max_tokens
    }
    with (args.run / "trials.csv").open(encoding="utf-8", newline="") as handle:
        trials = list(csv.DictReader(handle))

    for trial in trials:
        answer = args.run / trial["response_file"]
        if not answer.exists():
            continue
        trace = answer.with_suffix(".json")
        if not trace.is_file():
            parser.error(f"Existing answer {answer.name} has no settings. Use a new run.")
        recorded = json.loads(trace.read_text(encoding="utf-8"))
        if (recorded.get("requested_model", MODEL) != args.model
                or any(recorded["options"].get(key) != value
                       for key, value in base_options.items())):
            parser.error(f"Settings differ from {answer.name}. Use a new run.")

    def collect(trial):
        disks, sample = int(trial["disks"]), int(trial["trial"])
        answer_path = args.run / trial["response_file"]

        options = {**base_options, "seed": disks * 1000 + sample}
        prompt = (args.run / trial["prompt_file"]).read_text(encoding="utf-8")
        request = Request(
            f"http://127.0.0.1:{args.port}/api/chat",
            data=json.dumps({
                "model": args.model, "think": True, "stream": False, "options": options,
                "messages": [{"role": "user", "content": prompt}],
            }).encode("utf-8"),
            headers={"Content-Type": "application/json"},
        )
        print(f"Running {answer_path.name}", flush=True)
        with urlopen(request, timeout=1200) as connection:
            reply = json.load(connection)
        answer = reply["message"]["content"]
        metadata = {key: reply.get(key) for key in (
            "model", "created_at", "done_reason", "prompt_eval_count", "eval_count", "eval_duration"
        )}
        metadata.update(requested_model=args.model, think=True, options=options,
                        parallel_requests=args.jobs,
                        answer_characters=len(answer),
                        thinking_characters=len(reply["message"].get("thinking") or ""))
        answer_path.with_suffix(".json").write_text(
            json.dumps(metadata, indent=2) + "\n", encoding="utf-8"
        )
        answer_path.write_text(answer, encoding="utf-8")
        print(f"Saved {answer_path.name} ({metadata['done_reason']})", flush=True)

    pending = [trial for trial in trials
               if (not args.disks or int(trial["disks"]) in args.disks)
               and (args.through_trial is None or int(trial["trial"]) <= args.through_trial)
               and not (args.run / trial["response_file"]).exists()]
    with ThreadPoolExecutor(max_workers=args.jobs) as workers:
        for _ in workers.map(collect, pending):
            pass


if __name__ == "__main__":
    main()
