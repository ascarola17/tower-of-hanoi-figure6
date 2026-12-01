# Tower of Hanoi hosted DeepSeek walkthrough

Rehearse with the poster visible. Hand off at 5:00. The timing includes pointing and the puzzle demonstration. Use the short version for the class handout’s 2–3 minute summary.

## Andi Scarola · 0:00–5:00

### 0:00–1:10 · Research question

Our project revisits the Tower of Hanoi experiment in Figure 6 of Apple’s paper The Illusion of Thinking. The researchers wanted a way to make a reasoning problem harder in a controlled way. They used puzzles with fixed rules and changed the size of the puzzle. In Tower of Hanoi, the thing that changes is the number of disks. You can check every individual move, which gives a clear definition of what counts as solved.

Apple reported that accuracy dropped as its models faced larger puzzles. We used the same idea to test a hosted model, DeepSeek V4.1 Flash. Our question was what happened to its accuracy and token use across the sizes we tested.

### 1:10–2:35 · Demonstrate the puzzle

[Point to Figure 1. Walk through the first three moves of the three-disk puzzle, giving people time to follow the pegs.]

Everything starts on peg A. We want the complete stack on peg C. We can move only the top disk on a peg, and a large disk can never sit on a smaller disk. With three disks, we move the smallest from A to C, the middle from A to B, then the smallest from C to B. That frees the largest disk on A and leaves C empty so we can move it there. Then we move the smaller stack onto it.

The shortest solution takes seven moves. At five disks it takes 31, and at six it takes 63. [Point to the table.] To move the largest disk, you first have to get the smaller stack out of the way and then move it back on top. That’s why adding a disk makes the minimum number of moves more than double. In our test the model had to write out the actual moves.

### 2:35–3:50 · How we ran the experiment

[Point to Experimental design and identify the three tested sizes.]

We ran DeepSeek V4.1 Flash 1017 through Google Cloud Model Garden. We sent three fresh requests at each of three, five, and six disks, for nine total. The instructions stayed the same apart from the disk count. We used Apple’s published system prompt and user template. The system prompt includes the full three-disk solution as a worked example. We also matched Apple’s DeepSeek temperature of 1.0 and its cap of 64,000 tokens.

We asked for each move using three values: which disk to move, which peg it comes from, and which peg it goes to. Every request was scored against the puzzle size it received.

### 3:50–5:00 · How we scored it

A Python simulator replayed each answer. At every step it checked that the named disk was on top of the source peg and that the destination could legally receive it. After the last move it checked for the full stack on C. A response with missing or unusable moves counted as a failed trial. This gave us the fraction solved out of all returned trials for each size.

[Point to Figure 2 and pause on the legend.]

We also saved the completion-token count and whether the run reached the token cap. My partner will show the accuracy results first and then look at how the token counts changed.

## Daniel Rivera · 5:00–10:00

### 5:00–6:25 · Read the accuracy graph

[Point to the green squares in Figure 2 and read the observed solve counts from the table.]

DeepSeek V4.1 Flash solved all nine trials. It solved three out of three at three disks, three out of three at five, and three out of three at six. So the measured accuracy stayed at 100 percent through the end of our sweep. The asterisk marks the three-disk case, whose solution appears in the prompt. Five and six disks are the six trials beyond that worked example. The vertical bars are 95 percent Wilson intervals. With only three trials at each size, even a perfect observed score leaves a wide range of plausible underlying accuracy.

[Pause on the orange diamonds.]

The orange marks are approximate readings from Apple’s published DeepSeek 32B results. Apple’s model dropped from about 95 percent at three disks to roughly 20 percent at five and zero at six. Those marks show the study we were revisiting. We used the same published prompts, temperature and generation cap. The checkpoint, serving setup and evaluation still differed.

### 6:25–7:55 · Read the token graph

[Point to the three groups in Figure 3.]

Each square is one hosted trial. At three disks the model used between 496 and 585 completion tokens. At five disks that ranged from 1,502 to 2,275. At six disks it ranged from 2,527 to 2,841. All three groups are separated in this sample. The token use went up at each tested size even though the measured solve rate stayed the same.

The token count here comes directly from the hosted API. It includes generated reasoning and final output. Apple’s lower panel in Figure 6 focused on thinking tokens, so we use our counts to describe this hosted run. The maximum we observed was 2,841 tokens, well below the 64,000-token cap. All nine requests finished normally.

### 7:55–9:10 · What the comparison tells us

[Point to the conclusion, then back to the last green square.]

The hosted model handled six disks in all three trials. Six was the largest size we attempted, so the graph stops there. We still have an unanswered question about where this model’s accuracy begins to fall. The accuracy chart tells us how it did on the measured cases. The token chart shows how much more it generated as the required move lists grew.

Apple used 25 samples per size with format filtering and a 64,000-token cap for its DeepSeek experiments. We used three trials per size and counted all responses. The checkpoint, serving environment and scoring details still differ, so the result does not isolate the effect of switching models.

### 9:10–10:00 · Takeaway and next test

The takeaway is that hosted DeepSeek solved nine out of nine problems across the three sizes we tested, while its token use increased. The next test would extend the hosted sweep beyond six disks and repeat each size more times, with the same prompt format, scoring rules, and cap. That would give us a better estimate of when accuracy starts to fall and whether token use continues to grow.

[Pause, point once more to the two plots, then thank the audience.]

## Short version · About 2½ minutes total

**Andi Scarola · About 1:15**

We revisited the Tower of Hanoi experiment in Figure 6 of Apple’s The Illusion of Thinking. You move a stack of disks from peg A to peg C. You can move only the top disk, and a bigger disk can never go on top of a smaller one. The rules stay fixed, but the minimum solution length grows from seven moves at three disks to 63 at six.

We ran DeepSeek V4.1 Flash on Google Cloud with Apple’s published prompts, temperature and generation cap. We collected three fresh trials each at three, five, and six disks. A Python simulator replayed every answer. It counted a solve only when every move was legal and the full stack reached the target peg.

**Daniel Rivera · About 1:15**

[Point to Figures 2 and 3.] The hosted model solved all nine trials. It got three out of three at each size, including both sizes beyond the three-disk worked example. Apple’s published 32B curve dropped over this range. We tested a different checkpoint and used fewer trials, so we treat Apple’s points as a published reference.

The token counts tell another part of the story. At three disks, the model used 496 to 585 completion tokens. At six disks, it used 2,527 to 2,841. Every run ended below the 64,000-token cap. The model solved everything we tested, and its output grew with puzzle size. More trials and a sweep beyond six disks would let us see where its accuracy begins to drop.
