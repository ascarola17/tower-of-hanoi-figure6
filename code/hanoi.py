"""Prepare and score a Tower of Hanoi accuracy experiment."""

import argparse
import csv
import json
import math
import re
from pathlib import Path


def prompt(disks):
    stack = list(range(disks, 0, -1))
    return f"""Solve this Tower of Hanoi puzzle. The pegs are numbered 0, 1, and 2.
Disk 1 is the smallest. Each stack is listed from bottom to top.
Move one disk at a time. You may move only the top disk of a peg.
Never put a larger disk on a smaller disk.

Example: For [[1], [], []] to [[], [], [1]], the solution is
moves = [[1, 0, 2]]
Each move is [disk, source peg, destination peg].

Initial configuration: {[stack, [], []]}
Goal configuration: {[[], [], stack]}

Return the full list as moves = [[disk, source, destination], ...].
Use integer disk and peg numbers, and include every move explicitly."""


def prepare(run, min_disks, max_disks, trials):
    run.mkdir(parents=True, exist_ok=False)
    (run / "prompts").mkdir()
    (run / "responses").mkdir()
    with (run / "trials.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(["disks", "trial", "prompt_file", "response_file"])
        for disks in range(min_disks, max_disks + 1):
            prompt_file = f"prompts/n{disks:02}.txt"
            (run / prompt_file).write_text(prompt(disks) + "\n", encoding="utf-8")
            for trial in range(1, trials + 1):
                writer.writerow([
                    disks, trial, prompt_file, f"responses/n{disks:02}_t{trial:02}.txt"
                ])
    print(f"Created {(max_disks - min_disks + 1) * trials} trial slots in {run}.")


def extract_moves(answer):
    # Some replies bold the opening and closing lines around a JSON move list.
    answer, bold_open = re.subn(
        r"(?im)^([ \t]*)\*\*(moves[ \t]*=[ \t]*\[)\*\*[ \t]*$",
        r"\1\2", answer,
    )
    if bold_open:
        answer = re.sub(r"(?m)^([ \t]*)\*\*\]\*\*[ \t]*$", r"\1]", answer)
    markers = list(re.finditer(r"(?im)^\s*moves\s*=\s*", answer))
    if markers:
        candidate = answer[markers[-1].end():]
    else:
        candidate = re.sub(r"^\s*```(?:json|python)?\s*", "", answer, flags=re.I)
    candidate = candidate.lstrip()
    if not candidate.startswith("["):
        raise ValueError("No final move array found")
    moves, end = json.JSONDecoder().raw_decode(candidate)
    trailer = candidate[end:].lstrip(" \t\r")
    if trailer and not trailer.startswith(("\n", "```")):
        raise ValueError("Unexpected text after the final move array")
    return moves


def extract_embedded_moves(answer):
    """Accept a unique complete move list embedded in final-answer prose."""
    candidates = {}
    decoder = json.JSONDecoder()
    for start in re.finditer(r"\[\s*\[", answer):
        try:
            moves, _ = decoder.raw_decode(answer, start.start())
        except ValueError:
            continue
        if moves and all(isinstance(move, list) and len(move) == 3
                         and all(type(value) is int for value in move) for move in moves):
            candidates[tuple(map(tuple, moves))] = moves
    if len(candidates) != 1:
        raise ValueError("Missing or ambiguous embedded move list")
    return next(iter(candidates.values()))


def validate(disks, moves):
    stack = list(range(disks, 0, -1))
    pegs = [stack.copy(), [], []]
    for index, move in enumerate(moves, 1):
        if (not isinstance(move, list) or len(move) != 3
                or any(type(value) is not int for value in move)):
            return "invalid_move_format", index
        disk, source, target = move
        if source == target or source not in range(3) or target not in range(3):
            return "invalid_peg", index
        if not pegs[source] or pegs[source][-1] != disk:
            return "disk_not_on_top", index
        if pegs[target] and pegs[target][-1] < disk:
            return "larger_on_smaller", index
        pegs[target].append(pegs[source].pop())
    if pegs == [[], [], stack]:
        return "solved", ""
    return "goal_not_reached", ""


def score_trial(run, trial):
    response = run / trial["response_file"]
    if not response.is_file():
        return "missing", "", "", ""
    answer = response.read_text(encoding="utf-8-sig")
    extraction = "direct"
    try:
        moves = extract_moves(answer)
    except ValueError:
        try:
            moves = extract_embedded_moves(answer)
            extraction = "embedded"
        except ValueError:
            return "unparseable", "", "", ""
    status, first_failure = validate(int(trial["disks"]), moves)
    return status, first_failure, len(moves), extraction


def write_csv(path, fieldnames, rows):
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def score(run):
    with (run / "trials.csv").open(newline="", encoding="utf-8") as file:
        trials = list(csv.DictReader(file))
    for trial in trials:
        status, first_failure, move_count, extraction = score_trial(run, trial)
        trial.update(status=status, first_failure=first_failure, move_count=move_count,
                     extraction=extraction)

    summary = []
    for disks in sorted({int(trial["disks"]) for trial in trials}):
        statuses = [trial["status"] for trial in trials if int(trial["disks"]) == disks]
        returned = len(statuses) - statuses.count("missing")
        solved = statuses.count("solved")
        format_failures = statuses.count("unparseable") + statuses.count("invalid_move_format")
        format_valid = returned - format_failures
        summary.append(dict(
            disks=disks, min_moves=2**disks - 1, planned=len(statuses), returned=returned,
            solved=solved, format_failures=format_failures,
            accuracy=solved / returned if returned else "",
            format_valid_accuracy=solved / format_valid if format_valid else "",
        ))
        print(f"{disks} disks: {solved}/{returned} solved, {returned}/{len(statuses)} returned")

    results = run / "results"
    results.mkdir(exist_ok=True)
    write_csv(results / "trial_scores.csv", list(trials[0]), trials)
    write_csv(results / "accuracy.csv", list(summary[0]), summary)


def plot(run, model):
    with (run / "results" / "accuracy.csv").open(newline="", encoding="utf-8") as file:
        summary = list(csv.DictReader(file))
    if any(row["returned"] != row["planned"] for row in summary):
        raise SystemExit("Complete the planned trials and run score before plotting.")
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import PercentFormatter

    disks = [int(row["disks"]) for row in summary]
    accuracy = [float(row["accuracy"]) for row in summary]
    lower_errors, upper_errors = [], []
    z = 1.96
    for row, proportion in zip(summary, accuracy):
        count = int(row["returned"])
        denominator = 1 + z**2 / count
        center = (proportion + z**2 / (2 * count)) / denominator
        half_width = z * math.sqrt(
            proportion * (1 - proportion) / count + z**2 / (4 * count**2)
        ) / denominator
        lower_errors.append(max(0, proportion - (center - half_width)))
        upper_errors.append(max(0, center + half_width - proportion))

    fig, axis = plt.subplots(figsize=(7, 4.3), layout="constrained")
    axis.errorbar(disks, accuracy, yerr=[lower_errors, upper_errors],
                  fmt="o-", color="#224ba3", capsize=4, linewidth=2)
    axis.set(xticks=disks, ylim=(-0.05, 1.05))
    axis.set_title(f"Tower of Hanoi | {model}", fontsize=13, loc="left", pad=11)
    axis.set_xlabel("Number of disks", fontsize=12)
    axis.set_ylabel("Full-solution accuracy", fontsize=12)
    axis.tick_params(labelsize=11)
    axis.yaxis.set_major_formatter(PercentFormatter(1))
    axis.grid(axis="y", alpha=0.25)
    fig.supxlabel(f"{summary[0]['planned']} trials per disk count · 95% Wilson intervals",
                  fontsize=11, color="#4c515a")
    for extension in ("pdf", "png"):
        fig.savefig(run / "results" / f"accuracy.{extension}", dpi=200)
    plt.close(fig)
    print(f"Wrote the accuracy figure to {run / 'results'}.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    setup = commands.add_parser("prepare")
    setup.add_argument("--min-disks", type=int, default=3)
    setup.add_argument("--max-disks", type=int, default=9)
    setup.add_argument("--trials", type=int, default=10)
    scoring = commands.add_parser("score")
    chart = commands.add_parser("plot")
    chart.add_argument("--model", required=True, help="Model and reasoning mode for the figure")
    for command in (setup, scoring, chart):
        command.add_argument("run", type=Path, help="Directory for one model and setting")

    args = parser.parse_args()
    if args.command == "prepare":
        if not (1 <= args.min_disks <= args.max_disks and args.trials >= 1):
            parser.error("Require 1 <= min-disks <= max-disks and at least one trial.")
        try:
            prepare(args.run, args.min_disks, args.max_disks, args.trials)
        except FileExistsError:
            parser.error(f"{args.run} already exists. Choose a fresh run directory.")
    elif args.command == "score":
        score(args.run)
    else:
        plot(args.run, args.model)


if __name__ == "__main__":
    main()
