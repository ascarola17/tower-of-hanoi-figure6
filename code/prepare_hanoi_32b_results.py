"""Verify Cloud Run trial records, reconstruct the run archive, and score final answers."""
import argparse
import csv
import json
import shutil
from pathlib import Path

from hanoi import score


def write_json(path, data):
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("records", type=Path)
    parser.add_argument("destination", type=Path)
    parser.add_argument("--prompts", type=Path, required=True,
                        help="Directory containing the archived Apple system and user prompts")
    args = parser.parse_args()
    records = json.loads(args.records.read_text(encoding="utf-8"))
    settings = records.pop("settings")
    sizes = (3, 5, 6)
    ids = {(n, t): f"n{n:02d}_t{t:02d}" for n in sizes for t in range(1, 4)}
    assert set(records) == set(ids.values())
    assert settings["checkpoint"] == "deepseek-ai/DeepSeek-R1-Distill-Qwen-32B"
    assert settings["revision"] == "711ad2ea6aa40cfca18895e8aca02ab92df1a746"
    assert settings["dtype"] == "bfloat16" and settings["quantization"] is None
    assert settings["temperature"] == 1.0 and settings["generation_cap"] == 64_000
    assert settings["sizes"] == list(sizes) and settings["trials_per_size"] == 3
    assert len({record["seed"] for record in records.values()}) == 9
    run = args.destination
    run.mkdir(parents=True, exist_ok=False)
    (run / "responses").mkdir()
    shutil.copytree(args.prompts, run / "prompts")
    write_json(run / "run_settings.json", settings)
    with (run / "trials.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(("disks", "trial", "prompt_file", "response_file"))
        for (disks, trial), key in ids.items():
            item = records[key]
            assert (item["disks"], item["trial"]) == (disks, trial)
            assert 0 < item["completion_tokens"] <= 64_000
            assert item["finish_reason"] in {"stop", "length"}
            raw = item["text"]
            _, separator, final = raw.rpartition("</think>")
            # The pinned chat template already opens <think> before decoding.
            # Without a closing marker all generated text belongs to the trace.
            item["final_answer_boundary"] = "end_think_marker" if separator else "unterminated_think"
            final = final if separator else ""
            path = Path("responses") / f"{key}.txt"
            (run / path).write_text(final.lstrip(), encoding="utf-8")
            write_json((run / path).with_suffix(".json"), item)
            writer.writerow((disks, trial, f"prompts/n{disks:02d}.txt", path.as_posix()))
    score(run)
    with (run / "results/trial_scores.csv").open(encoding="utf-8", newline="") as handle:
        scored = list(csv.DictReader(handle))
    groups = {}
    for n in sizes:
        selected = [row for row in scored if int(row["disks"]) == n]
        details = [records[Path(row["response_file"]).stem] for row in selected]
        groups[n] = dict(solves=sum(row["status"] == "solved" for row in selected),
                         tokens=[item["completion_tokens"] for item in details],
                         finish=[item["finish_reason"] for item in details],
                         status=[row["status"] for row in selected],
                         first_failure=[int(row["first_failure"]) if row["first_failure"] else None
                                        for row in selected],
                         boundaries=[item["final_answer_boundary"] for item in details])
    summary = dict(groups=groups, solves=sum(g["solves"] for g in groups.values()),
                   tokens=sum(sum(g["tokens"]) for g in groups.values()))
    write_json(run / "results/observed.json", summary)
    print(json.dumps(summary))


if __name__ == "__main__":
    main()
