# Poster presentation notes

## Question

Shojaee and colleagues varied the size of planning puzzles to test reasoning models. We focused on
Tower of Hanoi from Figure 6. Adding disks leaves the rules fixed and increases the minimum number
of moves from three at two disks to 511 at nine.

## Method

We used DeepSeek-R1-Distill-Qwen-7B on the available hardware. Each request started fresh, and the prompt held the
rules and move format fixed. The checker replayed each answer, enforcing legal moves and requiring
the entire stack on the target peg. We recorded token-limit stops alongside accuracy.

## Results and interpretation

3/3 solved at 2 disks and 0/3 at 9 disks. Overall, 5/18 solved. The counts by size were 2 disks (3/3), 3 disks (2/3), 5 disks (0/3), 6 disks (0/3), 7 disks (0/3), 9 disks (0/3). 5 of 18 answers included a parseable move list, with 0 illegal sequences and 0 legal sequences ending in the wrong state. Format-valid accuracy was 5/5. Across all trials, 5 reached the cap. The checker recovered 4 successful move lists embedded in surrounding text. Accuracy was lower at the largest size, matching the direction of the change in Figure 6. Three trials per size leave substantial uncertainty about where accuracy falls.

Our earlier 1.5B run was useful for spotting a budget problem. It hit the token cap in 17 of
20 trials. This rerun used a larger model and a larger generation budget, which means we
cannot use the comparison to isolate the effect of either change. The report also explains how
the sample size and scoring denominator differ from Apple's.

When asked why the comparison is useful, point to the same puzzle, the same difficulty variable,
and the same full-solution criterion. When asked about the largest source of uncertainty, point
to the small number of trials per size and the wide intervals.
