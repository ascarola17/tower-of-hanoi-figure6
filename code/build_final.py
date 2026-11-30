"""Render the course report and poster from the completed experiment."""

import argparse
import csv
import os
from pathlib import Path
from xml.sax.saxutils import escape

from reportlab.lib import colors
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.units import inch
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.pdfgen.canvas import Canvas
from reportlab.platypus import Image, PageBreak, Paragraph, SimpleDocTemplate, Table, TableStyle


ROOT = Path(__file__).resolve().parents[1]
GROUP = "[Add group member names]"
TITLE = "Tower of Hanoi accuracy by puzzle size"
MODEL = "DeepSeek-R1-Distill-Qwen-1.5B"
PAPER = "https://arxiv.org/html/2506.06941v2"
CHART = ROOT / "data/main/results/accuracy.png"
NAVY = colors.HexColor("#15243D")
TEAL = colors.HexColor("#06746E")
MUTED = colors.HexColor("#47566A")
PALE = colors.HexColor("#EAF4F2")
TABLE_NOTE = "Table 1. Results of the 20-trial DeepSeek sweep. Format and finish reason are recorded separately."
EXAMPLE = (
    "In the third 2-disk trial the model moved disk 1 to the target peg on its second step. "
    "It then tried to place disk 2 on the smaller disk. The API reported a normal stop, "
    "and replay exposed the size-ordering violation in the complete list."
)
POSTER_DESIGN = "2–6 disks, four fresh trials per size, and a 4,096-token generation limit."
POSTER_COMPARISON = "Apple analyzed 25 samples per setting. We used four and included format failures in the accuracy denominator."
POSTER_RESOURCES = "A smaller, quantized checkpoint fit on the local GPU."
PAPER_REFERENCE_NOTE = "Figure 6 shows falling accuracy as Tower of Hanoi puzzles grow."
TRIAL_TOTAL = 20

INTRO = (
    "Shojaee, Mirzadeh, Alizadeh, Horton, Bengio, and Farajtabar studied how language model "
    "reasoning changes as planning tasks get harder. In <i>The Illusion of Thinking</i> (2025), "
    "they used four puzzles whose size can vary while their logical structure stays fixed. "
    "Their simulators checked individual moves and final states, exposing failures that would "
    "be hard to diagnose from final-answer accuracy alone."
)
CHOSEN = (
    "We adapt the Tower of Hanoi accuracy panel in Figure 6. It asks whether a reasoning "
    "model can execute a longer sequence while following the same rules. The puzzle requires "
    "at least 2<super>N</super> − 1 moves for N disks. We measure full-solution accuracy across "
    "five disk counts for a smaller model that can run on a single consumer GPU."
)
SETUP = (
    f"We tested {MODEL} (Ollama tag <i>deepseek-r1:1.5b</i>, Q4_K_M) on an RTX 4060. "
    "The 20 independent requests covered 2–6 disks with four seeded trials per size. "
    "Each used thinking mode, temperature 0.6, an 8,192-token context, and a 4,096-token "
    "generation limit. Each request started with an empty history and had no tool access."
)
PROCEDURE = (
    "The prompt gave the fixed rules, a one-disk format example, and the initial and target stacks. "
    "The answer had to list each move as [disk, source peg, destination peg]. The evaluator "
    "replayed every move, checked that each moved disk was on top, rejected illegal placements, "
    "and confirmed that all disks ended on peg 2. Longer legal solutions counted as successes. "
    "After inspecting initial output, we also allowed a unique complete move list embedded in "
    "prose or math formatting and logged these cases separately. "
    "A recursive reference solver provided positive controls. Removing the final move and moving "
    "a buried disk provided negative controls."
)
MEASURE = (
    "Accuracy is the number of solved trials divided by the number of returned trials, "
    "including empty and unparseable final answers. Format-valid accuracy uses just the subset "
    "with a parseable list of integer triples. We recorded API finish reasons independently "
    "of move validity. With four trials per size, the Wilson intervals are wide."
)
PILOT = (
    "An earlier Qwen3.5 4B pilot reached 4,096 generated tokens without a final answer at 3, "
    "6, and 9 disks. The 3-disk case again returned no final answer with an 8,192-token cap. "
    "Those runs used a different model and prompt example, and are excluded from the DeepSeek "
    "results. They show why finish reasons matter when evaluating long-form puzzle solutions."
)
LIMITS = (
    "Apple evaluated several reasoning models, analyzed 25 samples per complexity and model, "
    "and filtered responses by format. Our run used a smaller distilled model, four samples per "
    "size, a shorter budget, and format failures in the main denominator. These choices limit "
    "the comparison to the observed pattern. A larger study could use a model from Figure 6, "
    "match its prompt and budget, and vary the budget independently of disk count."
)
REFS = [
    ('Shojaee, P., Mirzadeh, I., Alizadeh, K., Horton, M., Bengio, S., &amp; Farajtabar, M. '
     '(2025). <link href="' + PAPER + '" color="#06746E">The Illusion of Thinking: Understanding '
     'the Strengths and Limitations of Reasoning Models via the Lens of Problem Complexity</link>. '
     'arXiv:2506.06941v2.'),
    ('DeepSeek AI. (2025). <link href="https://huggingface.co/deepseek-ai/'
     'DeepSeek-R1-Distill-Qwen-1.5B" color="#06746E">DeepSeek-R1-Distill-Qwen-1.5B model card</link>.'),
]


def p(text, size=11.3, leading=13.6, bold=False, color=NAVY, after=8):
    return Paragraph(text, ParagraphStyle("body", fontName="Bold" if bold else "Body",
                     fontSize=size, leading=leading, textColor=color, spaceAfter=after))


def report_section(heading, *texts):
    return [p(heading, 13, 16, True, TEAL, 4), *(p(text) for text in texts)]


def read_results():
    with (ROOT / "results/experiment_summary.csv").open(newline="", encoding="utf-8") as file:
        rows = [row for row in csv.DictReader(file) if row["run"] == "main"]
    if [int(row["disks"]) for row in rows] != list(range(2, 7)):
        raise ValueError("Expected scores for 2–6 disks.")
    if any(int(row["trials"]) != 4 for row in rows):
        raise ValueError("Expected four completed trials per size.")
    return rows


def results_text(rows):
    rates = [int(row["solved"]) for row in rows]
    solved = sum(rates)
    cap = sum(int(row["token_limit"]) for row in rows)
    empty = sum(int(row["empty_final"]) for row in rows)
    normal = sum(int(row["normal_stop"]) for row in rows)
    normal_solved = sum(int(row["normal_stop_solved"]) for row in rows)
    formats = sum(int(row["format_valid"]) for row in rows)
    embedded = sum(int(row["embedded_lists"]) for row in rows)
    direct = sum(int(row["direct_solved"]) for row in rows)
    illegal = sum(sum(int(row[key]) for key in
                      ("invalid_peg", "disk_not_on_top", "larger_on_smaller")) for row in rows)
    unfinished = sum(int(row["goal_not_reached"]) for row in rows)
    endpoints = (f"Accuracy was {rates[0]}/4 at 2 disks and {rates[-1]}/4 at 6 disks. "
                 f"Across the sweep, {solved}/20 trials solved the puzzle.")
    details = (f"{formats} of 20 answers supplied a format-valid move list. Of those, "
               f"{illegal} had an illegal move and {unfinished} stopped short of the goal. "
               f"The API reported a token-limit stop in {cap}/20 trials, and {empty}/20 returned "
               f"an empty final answer. Of the {normal} normal-stop responses, {normal_solved} "
               "solved the puzzle. Allowing embedded lists "
               f"recovered {embedded} answers for scoring. Direct-format scoring alone would "
               f"give {direct}/20 successes.")
    if rates[-1] < rates[0]:
        pattern = (
            "The lower observed accuracy at the largest size is consistent with the direction "
            "reported in Figure 6. With four observations per size, the result gives little "
            "precision about where performance drops or whether accuracy declines steadily."
        )
    elif max(rates) == 0:
        pattern = (
            "Apple observed higher accuracy at smaller sizes followed by a drop. Our model "
            "was already at zero observed accuracy at the easiest tested size, leaving no "
            "visible drop across this sweep. With four trials per size, the upper end of "
            "each 95% Wilson interval is about 49%."
        )
    else:
        pattern = (
            "Figure 6 shows accuracy dropping as puzzles grow. The first and last tested sizes "
            "in our sweep do not show that pattern. Four observations per size give limited "
            "precision about the shape of the accuracy curve."
        )
    return endpoints, details, pattern


def result_table(rows):
    labels = ["Disks", "Min. moves", "Solved", "Format-valid", "Token-limit stops"]
    body = [[row["disks"], row["min_moves"], f'{row["solved"]}/{row["trials"]}',
             row["format_valid"], row["token_limit"]] for row in rows]
    table = Table([labels, *body], colWidths=[62, 98, 74, 115, 151], hAlign="LEFT")
    table.setStyle(TableStyle([
        ("FONTNAME", (0, 0), (-1, -1), "Body"),
        ("FONTNAME", (0, 0), (-1, 0), "Bold"),
        ("FONTSIZE", (0, 0), (-1, -1), 11),
        ("TOPPADDING", (0, 0), (-1, -1), 4), ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
        ("TEXTCOLOR", (0, 0), (-1, 0), colors.white), ("BACKGROUND", (0, 0), (-1, 0), NAVY),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1), [PALE, colors.white]),
    ]))
    return table


def make_report(rows, endpoints, details, pattern):
    output = ROOT / "report/group_tower_of_hanoi_2page_report.pdf"
    doc = SimpleDocTemplate(str(output), pagesize=(612, 792), leftMargin=50, rightMargin=50,
                            topMargin=40, bottomMargin=36, title=TITLE, initialFontName="Body")
    story = [p(TITLE, 24, 29, True, after=7), p(escape(GROUP), 11, 14, color=MUTED, after=14)]
    story += report_section("1. Introduction", INTRO)
    story += report_section("2. Chosen result", CHOSEN)
    story += report_section("3. Methodology", SETUP, PROCEDURE, MEASURE)
    story += report_section("4. Results and analysis", endpoints)
    story += [result_table(rows), p(TABLE_NOTE,
                                  10.5, 15, color=MUTED, after=12), PageBreak()]
    chart = Image(str(CHART), width=390, height=240)
    chart.hAlign = "LEFT"
    story += [chart, p("Figure 1. Full-solution accuracy by disk count. Error bars show "
                      "95% Wilson intervals.", 10.5, 12.8, color=MUTED, after=13)]
    story += [p(details), p(EXAMPLE), p(pattern + " " + PAPER_REFERENCE_NOTE), p(PILOT)]
    story += report_section("5. Reflections", LIMITS)
    story += report_section("References", *REFS)
    doc.build(story)


def make_poster(endpoints, pattern, cap):
    output = ROOT / "poster/tower_of_hanoi_poster.pdf"
    width, height = 36 * inch, 24 * inch
    page = Canvas(str(output), pagesize=(width, height), initialFontName="Body")
    page.setTitle(TITLE)

    def draw(text, x, top, max_width, size, leading, bold=False, color=NAVY):
        block = p(text, size, leading, bold, color, 0)
        _, used = block.wrap(max_width, height)
        block.drawOn(page, x, top - used)
        return top - used

    page.setFillColor(NAVY)
    page.rect(0, height - 315, width, 315, fill=1, stroke=0)
    draw(TITLE, 110, height - 90, 2372, 81, 101, True, colors.white)
    draw(escape(GROUP), 112, height - 213, 2000, 32, 42, color=colors.white)
    margin, left_width, right_x, right_width = 110, 1010, 1190, 1292
    left = right = height - 396
    for heading, points in [
        ("Question", ["How often does a reasoning model solve Hanoi as more disks are added?",
                      "Apple’s Figure 6 measures this by keeping the puzzle rules fixed."]),
        ("Experiment", [MODEL + " with thinking enabled.",
                        POSTER_DESIGN,
                        "Python replayed every move and checked the final stack.",
                        POSTER_RESOURCES]),
        ("Comparison with Figure 6", [pattern,
                                      POSTER_COMPARISON]),
    ]:
        left = draw(heading, margin, left, left_width, 43, 52, True, TEAL) - 19
        for description in points:
            left = draw("• " + description, margin, left, left_width, 30, 41) - 19
        left -= 31

    right = draw("Accuracy by puzzle size", right_x, right, right_width,
                 44, 55, True, TEAL) - 16
    chart_height = 760
    page.drawImage(str(CHART), right_x, right - chart_height, width=right_width,
                   height=chart_height, preserveAspectRatio=True, anchor="c", mask="auto")
    right = draw("Figure 1. Full-solution accuracy and 95% Wilson intervals.",
                 right_x, right - chart_height - 14, right_width, 26, 33, color=MUTED) - 22
    right = draw(endpoints, right_x, right, right_width, 31, 42, True) - 17
    draw(f"{cap} of {TRIAL_TOTAL} trials reached the token limit.",
         right_x, right, right_width, 30, 41)

    page.setStrokeColor(TEAL)
    page.line(110, 120, width - 110, 120)
    draw('Shojaee et al. (2025). <link href="' + PAPER + '#S4.F6" color="#06746E">'
         'The Illusion of Thinking, Figure 6</link>. arXiv:2506.06941v2.',
         110, 92, 2372, 26, 33)
    page.showPage()
    page.save()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--group", default=GROUP, help="Names printed on the report and poster")
    GROUP = parser.parse_args().group
    fonts = Path(os.environ.get("WINDIR", "C:/Windows")) / "Fonts"
    pdfmetrics.registerFont(TTFont("Body", str(fonts / "arial.ttf")))
    pdfmetrics.registerFont(TTFont("Bold", str(fonts / "arialbd.ttf")))
    for folder in ("report", "poster"):
        (ROOT / folder).mkdir(exist_ok=True)
    rows = read_results()
    endpoints, details, pattern = results_text(rows)
    make_report(rows, endpoints, details, pattern)
    make_poster(endpoints, pattern, sum(int(row["token_limit"]) for row in rows))
