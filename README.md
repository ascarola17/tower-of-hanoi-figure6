# Tower of Hanoi accuracy by puzzle size

This class project adapts Figure 6 of Shojaee et al., *The Illusion of Thinking*,
using DeepSeek-R1-Distill-Qwen-7B. [Paper and Figure 6](https://arxiv.org/html/2506.06941v2#S4.F6)
The paper uses rule-based puzzle simulators to measure how reasoning model accuracy
and generation change as problems grow. We reproduce the Tower of Hanoi accuracy sweep.

## Result

3/3 solved at 2 disks and 0/3 at 9 disks. Overall, 5/18 solved. 5 of 18 answers included a parseable move list, with 0 illegal sequences and 0 legal sequences ending in the wrong state. Format-valid accuracy was 5/5. Across all trials, 5 reached the cap. The checker recovered 4 successful move lists embedded in surrounding text. Accuracy was lower at the largest size, matching the direction of the change in Figure 6. Three trials per size leave substantial uncertainty about where accuracy falls.

Apple's 32B Qwen distillation was about 95% at three disks and zero from six onward.
This run keeps the same puzzle and full-solution scoring criterion. It changes the
checkpoint, quantization, prompt example, temperature, generation cap, sample count
and handling of format failures. The 7B checkpoint was chosen to fit the 8 GB RTX 4060.

## Hosted model comparison

We ran nine additional trials with `deepseek-ai/deepseek-v4.1-flash-1017-maas`
on Google Cloud Model Garden. The calls reused the original prompt text,
temperature (0.6), 12,288-token cap, and move checker. The hosted API used
its default seeds. The checkpoint, quantization and serving environment differ.

| Disks | Local DeepSeek 7B | Hosted DeepSeek V4.1 Flash 1017 |
|---|---:|---:|
| 3 | 2/3 | 3/3 |
| 5 | 0/3 | 3/3 |
| 6 | 0/3 | 3/3 |

All nine hosted calls stopped normally. See `data/hosted-flash/` for final
answers and raw API responses and `results/model_comparison.png` for the chart.
The local budget and guided-prompt trials are saved under `data/higher-budget-7b/`
and `data/guided-nine-7b/`. The hosted comparison tests a newer model on the same
puzzles. Apple’s 32B numbers in the chart come from its published Figure 6.

Replay the hosted answers without an API call:

```sh
python code/hanoi.py score data/hosted-flash
```

To collect new hosted answers from an authorized Google Cloud Shell session:

```sh
python code/run_vertex_hanoi.py data/rerun data/hosted-flash-rerun --project YOUR_PROJECT_ID
```

See the [hosted model documentation](https://docs.cloud.google.com/gemini-enterprise-agent-platform/models/maas/deepseek/deepseek-v41-flash-1017).

## Reproduce and inspect

- `data/rerun/` contains raw answers, scores and run settings. `results/` contains the
  verified trial table, summary and accuracy figure.
- The trial table includes diagnostic replay of complete sequences written as numbered prose or
  one triplet per line. Diagnostics are separate from the main answer-format criterion.
- `data/pilot-1.5b/` preserves the original 20-trial pilot where available.
- `report/` contains the two-page report and `poster/` contains the print-ready poster.

Run `python -m pip install -r requirements.txt` on Windows, then
`python code/build_rerun.py data/rerun . --group "Your group members"` to re-score
the saved answers and regenerate both PDFs.

To collect fresh model answers on Windows, start Ollama in a PowerShell window:

```powershell
$env:OLLAMA_FLASH_ATTENTION = 'true'
$env:OLLAMA_KV_CACHE_TYPE = 'q8_0'
$env:OLLAMA_NUM_PARALLEL = '3'
ollama serve
```

Then run these commands from a separate PowerShell window in the repository folder:

```powershell
ollama pull deepseek-r1:7b
python code/run_local_sweep.py data/repeat --jobs 3
```

The run needs several GB of disk space for the model and was tested on an 8 GB RTX 4060. Use one server slot and omit `--jobs 3` if GPU memory is limited. The score summary records an initial batch of six trials before the full sweep finishes. The saved settings include the model digest and GPU. The verified trial table records concurrency.


Prepared for the Fall 2026 final project taught by Nan Jiang.
