"""Verify a rerun and regenerate the report, poster and reproducibility bundle."""

import argparse
import csv
import json
import os
import re
import shutil
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont

import build_final as layout
from hanoi import extract_embedded_moves, extract_moves, plot, score_trial, validate, write_csv


ALTERNATE_MOVE_FORMS = (
    r"^\s*\d+\.\s+Move disk (\d+) from peg (\d+) to peg (\d+)\.?\s*$",
    r"^\s*\[\s*(\d+)\s*,\s*(\d+)\s*,\s*(\d+)\s*\]\s*(?:\\+)?\s*$",
)


def replay(text, disks):
    try:
        moves = extract_moves(text)
    except ValueError:
        try:
            moves = extract_embedded_moves(text)
        except ValueError:
            return "unparseable"
    return validate(disks, moves)[0]


def diagnostic_replay(text, disks):
    candidates = [re.findall(pattern, text, re.M | re.I) for pattern in ALTERNATE_MOVE_FORMS]
    outcomes = {validate(disks, [list(map(int, move)) for move in moves])
                for moves in candidates if len(moves) >= 2**disks - 1}
    if len(outcomes) == 1:
        return outcomes.pop()
    return "", ""


def load_records(folder):
    if (folder / "run_manifest.json").exists():
        config = json.loads((folder / "run_manifest.json").read_text(encoding="utf-8"))
        records = []
        for score_path in sorted(folder.glob("n[0-9][0-9]_t[0-9][0-9].json")):
            row = json.loads(score_path.read_text(encoding="utf-8"))
            text = (folder / f"{score_path.stem}_final.txt").read_text(encoding="utf-8")
            assert replay(text, row["disks"]) == row["status"], score_path
            records.append(row)
        return config, records
    records = []
    for path in sorted((folder / "responses").glob("n*_t*.json")):
        metadata = json.loads(path.read_text(encoding="utf-8"))
        disks, trial = map(int, re.findall(r"\d+", path.stem))
        final = path.with_suffix(".txt")
        if not final.is_file():
            raise ValueError(f"Missing final answer text for {path.stem}")
        status, first_failure, moves, extraction = score_trial(
            folder, dict(disks=disks, response_file=final.relative_to(folder)))
        diagnostic_status, diagnostic_failure = (diagnostic_replay(final.read_text(encoding="utf-8"), disks)
                                                 if status == "unparseable" else ("", ""))
        records.append(dict(disks=disks, trial=trial, seed=metadata["options"]["seed"],
                            status=status, finish=metadata["done_reason"], extraction=extraction,
                            first_failure_move=first_failure, parsed_moves=moves,
                            diagnostic_status=diagnostic_status, diagnostic_first_failure=diagnostic_failure,
                            parallel_requests=metadata.get("parallel_requests", 1),
                            generation_tokens=metadata["eval_count"]))
    if not records:
        raise ValueError("No completed trials found.")
    local = folder / "local_config.json"
    config = (json.loads(local.read_text(encoding="utf-8")) if local.exists() else
              dict(model=metadata["model"], options=metadata["options"], gpu="local RTX 4060",
                   quantization="Q4_K_M"))
    return config, records


def summarize(records):
    assert len({(r["disks"], r["trial"]) for r in records}) == len(records)
    sizes = sorted({r["disks"] for r in records})
    summary = []
    for n in sizes:
        group = [row for row in records if row["disks"] == n]
        total = len(group)
        solved = sum(row["status"] == "solved" for row in group)
        valid = sum(row["status"] not in {"unparseable", "invalid_move_format"} for row in group)
        summary.append(dict(disks=n, min_moves=2**n-1, trials=total, returned=total, planned=total,
                            solved=solved, format_valid=valid, accuracy=solved/total,
                            format_valid_accuracy=solved/valid if valid else "",
                            token_limit=sum(row["finish"] == "length" for row in group),
                            illegal=sum(row["status"] in {"invalid_peg", "disk_not_on_top",
                                                           "larger_on_smaller"} for row in group),
                            incomplete=sum(row["status"] == "goal_not_reached" for row in group)))
    return summary


def render(root, rows, records, config, group):
    model_id = config["model"]
    size = "32B" if "32b" in model_id else "14B" if "14b" in model_id else "7B"
    model = f"DeepSeek-R1-Distill-Qwen-{size}"
    options = config.get("options", {})
    tokens = config.get("max_generation_tokens", options.get("num_predict"))
    temperature = config.get("temperature", options.get("temperature"))
    quant = config.get("quantization", "4-bit AWQ")
    gpu = str(config["gpu"]).split(",")[0]
    total = sum(row["trials"] for row in rows)
    solved = sum(row["solved"] for row in rows)
    valid = sum(row["format_valid"] for row in rows)
    caps = sum(row["token_limit"] for row in rows)
    illegal = sum(row["illegal"] for row in rows)
    unfinished = sum(row["incomplete"] for row in rows)
    first, last = rows[0], rows[-1]
    by_size = {row["disks"]: row for row in rows}
    sizes = ", ".join(str(row["disks"]) for row in rows)
    planned_sizes = config.get("planned_disk_counts")
    planned_trials = config.get("trials_per_size")
    complete = ((planned_sizes is None or {row["disks"] for row in rows} == set(planned_sizes))
                and (planned_trials is None or all(row["trials"] == planned_trials for row in rows)))
    resources = (
        "Even at four bits per weight, a 32B model needs about 16 GB for the weights alone. "
        "The 4-bit 7B checkpoint from the same DeepSeek-R1 Qwen distillation family fit our 8 GB GPU."
        if size == "7B" else "The run used a quantized checkpoint to fit the available GPU."
    )
    endpoints = (f'{first["solved"]}/{first["trials"]} solved at {first["disks"]} disks and '
                 f'{last["solved"]}/{last["trials"]} at {last["disks"]} disks. Overall, {solved}/{total} solved.')
    if first["accuracy"] > last["accuracy"]:
        pattern = "Accuracy was lower at the largest size, matching the direction of the change in Figure 6."
    elif solved == 0:
        pattern = "The run yielded zero observed successes, so the accuracy drop in Figure 6 was not reproduced."
    else:
        pattern = "The endpoints do not show the decline reported in Figure 6."
    if complete and planned_trials == 3:
        pattern += " Three trials per size leave substantial uncertainty about where accuracy falls."
    if not complete:
        pattern += " The recorded run covers only part of the planned trials."
    layout.ROOT = root
    layout.MODEL = model
    layout.GROUP = group
    layout.CHART = root / "results/accuracy.png"
    layout.TRIAL_TOTAL = total
    layout.CHOSEN = (
        "We adapt the Tower of Hanoi accuracy panel in Figure 6. Adding disks leaves the rules "
        "fixed and raises the minimum solution length to 2<super>N</super> − 1 for N disks."
    )
    layout.SETUP = (f"We ran {total} fresh requests with {model} ({quant}) on {gpu}. "
                    f"We tested {sizes} disks at temperature {temperature} and a {tokens:,}-token "
                    "generation cap. "
                    + (f"Each size had {planned_trials} trials. " if complete and planned_trials else "")
                    + "Thinking was enabled, the prompts varied only by disk count, "
                    "and requests used distinct seeds. "
                    + resources)
    layout.PROCEDURE = (
        "We used one prompt with a one-disk example. Apple's system and user prompts used a "
        "three-disk example and asked for move lists during thinking. Our Python checker "
        "extracted complete move lists, including uniquely identifiable lists embedded in prose. "
        "It replayed the [disk, source, destination] triples and required a legal sequence ending "
        "on peg 2. We checked it at each size against a known solution, an incomplete solution "
        "and an illegal move."
    )
    layout.MEASURE = (
        "The main denominator includes every returned trial, including missing move lists. "
        "We also report accuracy among responses with a parseable move list. Error bars are 95% "
        "Wilson intervals. Token-limit stops are tracked separately."
    )
    layout.TABLE_NOTE = f"Table 1. Results of the {total}-trial rerun. The two diagnostic columns may overlap."
    normal_unparseable = sum(row["status"] == "unparseable" and row["finish"] == "stop"
                             for row in records)
    layout.EXAMPLE = (
        (f"The API stopped normally without a parseable move list in {normal_unparseable} trials. "
         if normal_unparseable else "The API finish reason distinguished generation limits from move errors. ")
        + "A token-limit stop leaves open whether a longer budget would have produced a valid sequence."
    )
    diagnostic_failures = [str(row["diagnostic_first_failure"]) for row in records
                           if row["disks"] == 5 and row.get("diagnostic_status") == "disk_not_on_top"]
    if len(diagnostic_failures) == 2:
        layout.EXAMPLE += (" Two five-disk answers supplied moves in alternate formats. A diagnostic replay "
                           f"found that each tried to move a disk away from a peg where it was not on top, "
                           f"at steps {' and '.join(diagnostic_failures)}, respectively.")
    layout.PILOT = (
        "The original 1.5B pilot solved 0 of 20 trials. Seventeen hit the 4,096-token cap. "
        "The rerun used a larger model and budget, so the pilot is reported separately. "
        "The joint change prevents attributing differences to model size alone."
    )
    layout.LIMITS = (
        "Apple analyzed 25 samples per setting and ran its DeepSeek models at temperature 1.0 with "
        "up to 64,000 generated tokens. We used fewer samples, quantized weights and a lower budget. "
        "We included format failures in the main denominator and also report a final-answer format-valid "
        "rate. Apple's filtering also checked the requested reasoning format. A follow-up could "
        "hold the prompt fixed and vary model size and generation budget independently."
    )
    layout.POSTER_DESIGN = f"{total} fresh trials across {len(rows)} puzzle sizes with a {tokens:,}-token limit."
    layout.POSTER_RESOURCES = (
        "Quantized weights fit the 8 GB GPU. Apple ran a 32B model and analyzed 25 replies per size."
        if size == "7B" else "Quantized weights fit the available GPU. Apple analyzed 25 replies per size."
    )
    overlap = [f'{by_size[n]["solved"]}/{by_size[n]["trials"]} at {n} disks'
               for n in (3, 5, 6) if n in by_size]
    layout.PAPER_REFERENCE_NOTE = (f"Our overlapping points were {', '.join(overlap)}. " if overlap else "") + (
        "Apple's 32B Qwen distillation scores about 95% at three disks, about 20% at five, and "
        "zero from six onward. The published percentages are read from Figure 6."
    )
    layout.POSTER_COMPARISON = "Apple's 32B Qwen distillation reaches zero at six disks in Figure 6."
    layout.REFS[1] = (f'DeepSeek AI. (2025). <link href="https://huggingface.co/deepseek-ai/{model}" '
                      f'color="#06746E">{model} model card</link>.')
    fonts = Path(os.environ.get("WINDIR", "C:/Windows")) / "Fonts"
    pdfmetrics.registerFont(TTFont("Body", str(fonts / "arial.ttf")))
    pdfmetrics.registerFont(TTFont("Bold", str(fonts / "arialbd.ttf")))
    details = (f"{valid} of {total} answers included a parseable move list, with {illegal} illegal "
               f"sequences and {unfinished} legal sequences ending in the wrong state. "
               f"Format-valid accuracy was {solved}/{valid}. Across all trials, {caps} reached the cap."
               if valid else f"No answers contained a parseable move list and {caps} reached the generation limit.")
    embedded_solves = sum(row.get("extraction") == "embedded" and row["status"] == "solved"
                          for row in records)
    if embedded_solves:
        details += f" The checker recovered {embedded_solves} successful move lists embedded in surrounding text."
    layout.make_report(rows, endpoints, details, pattern)
    layout.make_poster(endpoints, pattern, caps)
    return model, endpoints, details, pattern


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("evidence", type=Path)
    parser.add_argument("project", type=Path)
    parser.add_argument("--notebook", type=Path)
    parser.add_argument("--publish-local", type=Path, help="Directory for final local files")
    parser.add_argument("--group", default=layout.GROUP)
    args = parser.parse_args()
    root = args.project.resolve()
    for directory in ("code", "data/rerun", "results", "poster", "report"):
        (root / directory).mkdir(parents=True, exist_ok=True)

    evidence = root / "data/rerun"
    if args.evidence.suffix.lower() == ".zip":
        with ZipFile(args.evidence) as archive:
            assert archive.testzip() is None
            for item in archive.infolist():
                name = Path(item.filename)
                if name.is_absolute() or ".." in name.parts:
                    raise ValueError(f"Unsafe archive member: {item.filename}")
            archive.extractall(evidence)
    elif args.evidence.resolve() != evidence.resolve():
        shutil.copytree(args.evidence, evidence, dirs_exist_ok=True)
    config, records = load_records(evidence)
    if not records:
        raise ValueError("No completed trials in the evidence folder.")
    rows = summarize(records)
    write_csv(root / "results/trials.csv", list(records[0]), records)
    write_csv(root / "results/accuracy.csv", list(rows[0]), rows)
    plot(root, config["model"].split("/")[-1].replace("deepseek-r1-distill-qwen-", "DeepSeek R1 "))
    model, endpoints, details, pattern = render(root, rows, records, config, args.group)

    original = Path(__file__).resolve().parents[1]
    pilot = original / "data/main"
    if pilot.is_dir():
        shutil.copytree(pilot, root / "data/pilot-1.5b", dirs_exist_ok=True)
    for name in ("hanoi.py", "run_ollama.py", "run_local_sweep.py", "build_rerun.py", "build_final.py"):
        source = Path(__file__).resolve().parent / name
        target = root / "code" / name
        if source != target:
            shutil.copyfile(source, target)
    for name in ("LICENSE", ".gitignore", "requirements.txt"):
        if (original / name).exists() and original.resolve() != root:
            shutil.copyfile(original / name, root / name)
    if args.notebook:
        target = root / args.notebook.name
        if args.notebook.resolve() != target.resolve():
            shutil.copyfile(args.notebook, target)
    inference = (
        "\nTo collect fresh model answers on Windows, start Ollama in a PowerShell window:\n\n"
        "```powershell\n"
        "$env:OLLAMA_FLASH_ATTENTION = 'true'\n"
        "$env:OLLAMA_KV_CACHE_TYPE = 'q8_0'\n"
        "$env:OLLAMA_NUM_PARALLEL = '3'\n"
        "ollama serve\n"
        "```\n\n"
        "Then run these commands from a separate PowerShell window in the repository folder:\n\n"
        "```powershell\n"
        "ollama pull deepseek-r1:7b\n"
        "python code/run_local_sweep.py data/repeat --jobs 3\n"
        "```\n\n"
        "The run needs several GB of disk space for the model and was tested on an 8 GB RTX 4060. "
        "Use one server slot and omit `--jobs 3` if GPU memory is limited. The score summary "
        "records an initial batch of six trials before the full sweep finishes. The saved "
        "settings include the model digest and GPU. The verified trial table records concurrency.\n"
        if config["model"] == "deepseek-r1:7b" else ""
    )
    notebook_note = f"- `{args.notebook.name}` runs inference and exports a results archive.\n" if args.notebook else ""
    (root / "README.md").write_text(
        f"""# Tower of Hanoi accuracy by puzzle size

This class project adapts Figure 6 of Shojaee et al., *The Illusion of Thinking*,
using {model}. [Paper and Figure 6](https://arxiv.org/html/2506.06941v2#S4.F6)
The paper uses rule-based puzzle simulators to measure how reasoning model accuracy
and generation change as problems grow. We reproduce the Tower of Hanoi accuracy sweep.

## Result

{endpoints} {details} {pattern}

Apple's 32B Qwen distillation was about 95% at three disks and zero from six onward.
This run keeps the same puzzle and full-solution scoring criterion. It changes the
checkpoint, quantization, prompt example, temperature, generation cap, sample count
and handling of format failures. The 7B checkpoint was chosen to fit the 8 GB RTX 4060.

## Reproduce and inspect

{notebook_note}- `data/rerun/` contains raw answers, scores and run settings. `results/` contains the
  verified trial table, summary and accuracy figure.
- The trial table includes diagnostic replay of complete sequences written as numbered prose or
  one triplet per line. Diagnostics are separate from the main answer-format criterion.
- `data/pilot-1.5b/` preserves the original 20-trial pilot where available.
- `report/` contains the two-page report and `poster/` contains the print-ready poster.

Run `python -m pip install -r requirements.txt` on Windows, then
`python code/build_rerun.py data/rerun . --group "Your group members"` to re-score
the saved answers and regenerate both PDFs.
{inference}

Prepared for the Fall 2026 final project taught by Nan Jiang.
""", encoding="utf-8")
    counts = ", ".join(f'{row["disks"]} disks ({row["solved"]}/{row["trials"]})' for row in rows)
    (root / "poster/presentation_notes.md").write_text(
        f"""# Poster presentation notes

## Question

Shojaee and colleagues varied the size of planning puzzles to test reasoning models. We focused on
Tower of Hanoi from Figure 6. Adding disks leaves the rules fixed and increases the minimum number
of moves from three at two disks to 511 at nine.

## Method

We used {model} on the available hardware. Each request started fresh, and the prompt held the
rules and move format fixed. The checker replayed each answer, enforcing legal moves and requiring
the entire stack on the target peg. We recorded token-limit stops alongside accuracy.

## Results and interpretation

{endpoints} The counts by size were {counts}. {details} {pattern}

Our earlier 1.5B run was useful for spotting a budget problem. It hit the token cap in 17 of
20 trials. This rerun used a larger model and a larger generation budget, which means we
cannot use the comparison to isolate the effect of either change. The report also explains how
the sample size and scoring denominator differ from Apple's.

When asked why the comparison is useful, point to the same puzzle, the same difficulty variable,
and the same full-solution criterion. When asked about the largest source of uncertainty, point
to the small number of trials per size and the wide intervals.
""", encoding="utf-8")

    if args.publish_local:
        output = args.publish_local
        output.mkdir(parents=True, exist_ok=True)
        for relative in ("report/group_tower_of_hanoi_2page_report.pdf", "poster/tower_of_hanoi_poster.pdf"):
            source = root / relative
            shutil.copyfile(source, output / source.name)
        package = output / "tower_of_hanoi_project_rerun.zip"
        with ZipFile(package, "w", ZIP_DEFLATED) as archive:
            for path in sorted(root.rglob("*")):
                if path.is_file() and "__pycache__" not in path.parts:
                    archive.write(path, Path("tower_of_hanoi_project") / path.relative_to(root))
        with ZipFile(package) as archive:
            assert archive.testzip() is None
    print(json.dumps(dict(model=model, endpoints=endpoints, details=details, pattern=pattern)))


if __name__ == "__main__":
    main()
