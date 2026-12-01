# Tower of Hanoi 32B walkthrough

Allow roughly seven minutes total, including the puzzle demonstration and figure pauses.

## Andi Scarola · 0:00–3:30

### 0:00–0:50 · Research question

We wanted to see how the accuracy of a reasoning model changes as the same puzzle gets harder. Our project revisits the Tower of Hanoi panel in Figure 6 of Apple’s The Illusion of Thinking. Apple used a simulator to check individual moves as well as the final state. We ran DeepSeek-R1-Distill-Qwen-32B, the checkpoint behind Apple’s 32B comparison curve, using the paper’s prompts and reported settings.

That setup gives us a simple question. If we increase the number of disks while everything about the puzzle stays the same, what fraction of the answers actually work? Every response gives us something concrete to score: a sequence of moves that either respects the puzzle rules and reaches the target, or fails one of those checks.

### 0:50–1:55 · Show the puzzle

[Point to Figure 1 and walk through the first three moves.]

All the disks start on peg A. The goal is to move the complete stack to peg C. You can move only the top disk, and a larger disk can never sit on a smaller one. Move the smallest disk from A to C, the middle disk from A to B, and the smallest disk from C to B. Now the largest disk can move to C. Then we rebuild the smaller stack on top. The same rules apply at every size, but the shortest answer grows from seven moves at three disks to 31 at five and 63 at six.

[Point to the table.] That growth happens because you have to move a smaller stack out of the way, move the largest disk once, and then move the smaller stack again. One wrong move can leave the disks in a state where every step after it refers to the wrong peg.

### 1:55–3:30 · Experimental setup

We sent three fresh trials at each of those sizes. All used Apple’s published system prompt, the user template with the appropriate disk count, temperature 1.0 and a 64,000-token cap. We ran the original weights at BF16 precision. The asterisk marks three disks because Apple included that exact solution as a worked example. Five- and six-disk trials go beyond that example.

Our Python simulator replayed the model’s final move list. At each step, it checked that the model moved the top disk without putting a larger disk on a smaller one. It required the entire stack to reach peg C. We counted every returned attempt. Daniel will walk through the results.

[Pause on the three rows in the table before handing off.]

## Daniel Rivera · 3:30–7:00

### 3:30–4:50 · Accuracy

[Point to Figure 2, then the table and orange reference points.]

Our 32B model solved 5 of nine trials overall. The breakdown was 3/3 at 3 disks, 2/3 at 5 disks, 0/3 at 6 disks. The five- and six-disk trials are the informative cases beyond the worked example. We solved 2 of those six. The orange diamonds are approximate readings from Apple’s published 32B result. The error bars are wide because we only measured three trials per size.

Our measured accuracy decreased from three to six disks, in the same direction as Apple’s. With three trials, a single extra correct answer changes the observed result by 33 percentage points. The table shows the underlying counts so you can see what each point represents.

### 4:50–5:55 · Tokens

[Point to Figure 3 and allow time to read each group.]

Each mark is one trial. At three disks the run used 1,510–2,360 generated tokens, and at six disks it used 3,254–10,805. 0 of the nine trials hit the cap. This graph counts all generated tokens, including reasoning and final answers. Apple’s lower panel focuses on thinking tokens.

Every failure involved an illegal move. One six-disk answer tried to move a disk to the same peg. The other two placed a larger disk on a smaller one. Each of those responses ended below the cap, so the simulator could identify a concrete rule violation in the returned moves.

### 5:55–7:00 · What we can conclude

The comparison uses the same model family and 32B checkpoint, the published prompt, and the reported temperature and cap. Our sample is smaller and our inference and evaluation setup differ. Apple analyzed 25 format-filtered responses per size. We counted all returned attempts and checked the final move list. The results describe the three measured puzzle sizes. More trials and more disk counts would let us estimate where accuracy falls with more confidence.

[Point to the stated limits and pause.] A larger study could also report exactly how many answers each scoring policy excludes. That would let us see whether the gap comes from the model’s moves, the format it used, or the way we counted failures.

## Short version · About 2½ minutes total

**Andi Scarola · About 1:15**

We revisited the Tower of Hanoi panel in Figure 6 of Apple’s The Illusion of Thinking. We wanted to see how often a reasoning model could solve the same puzzle as we added disks. You move one disk at a time, from the top of a peg, and you can never put a larger disk on a smaller disk. Those rules stay fixed while the shortest solution grows from seven to 31 to 63 moves.

We used DeepSeek-R1-Distill-Qwen-32B, Apple’s published system and user prompts, temperature 1.0 and a 64,000-token cap. We ran the original weights at BF16 precision. We ran three trials each at three, five and six disks. Our simulator replayed each final move list and checked that all disks ended on the target peg.

**Daniel Rivera · About 1:15**

We solved 5 of nine trials, with 3/3 at 3 disks, 2/3 at 5 disks, 0/3 at 6 disks. Apple’s prompt includes the three-disk answer, so we highlight 2 of six at the two sizes beyond the example. The orange diamonds show Apple’s published accuracy, approximately 95 percent, 20 percent and zero at the three respective sizes. Our measured accuracy decreased from three to six disks, in the same direction as Apple’s.

With just three trials per size, every answer changes the measured accuracy by 33 percentage points. Apple analyzed 25 format-filtered responses and we counted every returned final answer. Our second graph shows generated tokens by trial, including reasoning and the final answer. 0 of nine trials hit the cap. More trials would narrow the uncertainty, and adding harder cases would help locate where performance drops.
