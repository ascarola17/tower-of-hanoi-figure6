# Tower of Hanoi presentation script

## Question and setup

Our project revisits the Tower of Hanoi result in Figure 6 of Apple’s *The Illusion of Thinking*. The question is what happens to a reasoning model’s accuracy when the puzzle gets bigger and the rules stay the same. To see why disk count matters, look at the diagram. Moving two disks takes at least three moves. Moving nine takes at least 511.

## Method

We started with DeepSeek-R1-Distill-Qwen-7B on an RTX 4060, with three trials at each of six disk counts. We then tested a newer model, DeepSeek V4.1 Flash, through Google Cloud at three, five and six disks. We reused the prompts and the 12,288-token cap. A trial counted as solved only if every move was legal and the full stack reached the target peg.

## Results

The blue line is our local model. It solved three out of three at two disks, two out of three at three, and zero at every larger size we tested. The orange markers show approximate values from Apple’s 32B curve. It also dropped and first reached zero at six disks. The green line is our hosted comparison. It solved all nine trials, including all three at six disks.

## What we learned

Doubling the token cap on the local model gave us zero solves again at five and six disks. The newer hosted model solved those same cases within the original cap. The takeaway is that where accuracy drops can depend on the model and how it is served. With only three trials per size and different serving settings, we can’t isolate what caused the difference. A larger follow-up could hold the serving setup fixed and test more trials per size.
