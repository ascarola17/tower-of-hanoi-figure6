# Tower of Hanoi accuracy by puzzle size

## 32B replication with Apple's published prompts

This class project reproduces the Tower of Hanoi accuracy comparison for three puzzle sizes in [Figure 6 of Shojaee et al.](https://arxiv.org/html/2506.06941v2#S4.F6). The paper uses fixed-rule puzzles to measure how model accuracy changes as problem difficulty increases. The archived prompts come from Appendix A.2.1, with PDF line breaks removed and disk counts inserted. Credit for those prompts belongs to Shojaee et al. under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).

We ran the original **DeepSeek-R1-Distill-Qwen-32B** weights at BF16 precision, with vLLM 0.17.1 on NVIDIA RTX PRO 6000 Blackwell Server Edition in Google Cloud Run. The model revision was `711ad2ea6aa40cfca18895e8aca02ab92df1a746`. We matched the published system prompt and user template, temperature 1.0 and a 64,000-token cap. The simulator checked every move in each returned final answer and counted all nine attempts.

| Disks | Minimum moves | Solved | Cap stops | Generated tokens |
|---|---:|---:|---:|---:|
| 3 | 7 | 3/3 | 0 | 1,510–2,360 |
| 5 | 31 | 2/3 | 0 | 5,810–9,775 |
| 6 | 63 | 0/3 | 0 | 3,254–10,805 |

The 32B rerun solved **5/9**, including **2/6** beyond the worked three-disk example. Observed accuracy was lower at six disks than at three, the direction reported by Apple. All four failures involved illegal moves. Apple used 25 format-filtered samples per size. We used three trials per size, a different serving setup and our own implementation of final-answer scoring.

- [Raw outputs, run settings and scored CSVs](data/apple-32b-bf16/)
- [Accuracy and generated-token charts](results/apple_32b_accuracy_and_tokens.png)
- [Report](report/group_tower_of_hanoi_2page_report.pdf), [poster](poster/tower_of_hanoi_poster.pdf) and [speaker notes](poster/speaker_script.pdf)

The `code/` folder contains inference, scoring and plotting scripts. Andi Scarola and Daniel Rivera prepared this replication for Nan Jiang’s Fall 2026 course.

Replay the final move lists without an inference service:

```sh
python -m pip install -r requirements.txt
python code/hanoi.py score data/apple-32b-bf16
python code/plot_hanoi_32b.py data/apple-32b-bf16 results
```

For fresh inference, we used Linux, a CUDA GPU with 96 GB of VRAM, about 70 GiB of free scratch space and vLLM 0.17.1. The runner fetches and verifies the pinned release before sampling. On a host with NVIDIA Container Toolkit:

```sh
mkdir -p hanoi-scratch
docker run --rm --gpus all --ipc=host \
  -e VLLM_ENABLE_V1_MULTIPROCESSING=0 \
  -v "$PWD/hanoi-scratch:/scratch" -v "$PWD/code:/experiment:ro" \
  --entrypoint python3 vllm/vllm-openai:v0.17.1 \
  /experiment/run_hanoi_32b.py > hanoi-32b.log 2>&1
python code/pull_hanoi_32b_logs.py --log-file hanoi-32b.log
python code/prepare_hanoi_32b_results.py hanoi32b_cloud_records.json data/new-32b-run --prompts data/apple-32b-bf16/prompts
```

The [published checkpoint](https://huggingface.co/deepseek-ai/DeepSeek-R1-Distill-Qwen-32B) and the [trial runner](code/run_hanoi_32b.py) document the inference setup. The earlier Flash results are archived below as a separate experiment.

## Earlier Flash comparison with Apple's published prompts

We adapted the Tower of Hanoi accuracy panel from [Figure 6 of Shojaee et al.](https://arxiv.org/abs/2506.06941v2). We ran nine fresh requests using hosted DeepSeek V4.1 Flash 1017, with the system prompt and disk-count template from Appendix A.2.1 (pp. 20–21), temperature 1.0 and a 64,000-token cap. We transcribed the published prompt text, removed PDF line wraps and substituted the tested disk count into the user template. The prompt text is attributed to Shojaee et al. under the arXiv version's [CC BY 4.0 license](https://creativecommons.org/licenses/by/4.0/).

| Disks | Solved | Completion tokens |
|---|---:|---:|
| 3 (worked example) | 3/3 | 496–585 |
| 5 | 3/3 | 1,502–2,275 |
| 6 | 3/3 | 2,527–2,841 |

All nine trials finished normally and reached the goal legally in the minimum number of moves. The three-disk solution appears in Apple's system prompt. All six trials beyond that example also solved. Apple used a different checkpoint and serving setup, with 25 format-filtered samples per size. We tested three final answers per size and included all returned trials. The plotted Apple values are approximate readings from its published graph. Our API completion tokens include reasoning and final output. Apple's token panel measures thinking tokens.

- [Prompts, raw responses, settings and scores](data/hosted-apple-prompt/)
- [Accuracy and token-use figure](results/apple_prompt_accuracy_and_tokens.png)

Score the archived run and rebuild its plots without new API calls:

```sh
python code/hanoi.py score data/hosted-apple-prompt
python code/plot_apple_rerun.py data/hosted-apple-prompt results
```

To collect fresh responses from an authorized Google Cloud Shell session, copy the archived prompts to a new run directory and call the managed endpoint:

```sh
mkdir -p data/hosted-apple-prompt-repeat
cp -r data/hosted-apple-prompt/prompts data/hosted-apple-prompt-repeat/
python code/run_apple_prompt_hanoi.py data/hosted-apple-prompt-repeat --project YOUR_PROJECT_ID
```

## Earlier runs

The notes below describe preliminary runs with an adapted prompt. Their trials are archived separately from the final experiment.

This class project adapts Figure 6 of Shojaee et al., *The Illusion of Thinking*,
using DeepSeek-R1-Distill-Qwen-7B. [Paper and Figure 6](https://arxiv.org/html/2506.06941v2#S4.F6)
The paper uses rule-based puzzle simulators to measure how reasoning model accuracy
and generation change as problems grow. We reproduce the Tower of Hanoi accuracy sweep.

### Local baseline

3/3 solved at 2 disks and 0/3 at 9 disks. Overall, 5/18 solved. 5 of 18 answers included a parseable move list, with 0 illegal sequences and 0 legal sequences ending in the wrong state. Format-valid accuracy was 5/5. Across all trials, 5 reached the cap. The checker recovered 4 successful move lists embedded in surrounding text. Accuracy was lower at the largest size, matching the direction of the change in Figure 6. Three trials per size leave substantial uncertainty about where accuracy falls.

Apple's 32B Qwen distillation was about 95% at three disks and zero from six onward.
This run keeps the same puzzle and full-solution scoring criterion. It changes the
checkpoint, quantization, prompt example, temperature, generation cap, sample count
and handling of format failures. The 7B checkpoint was chosen to fit the 8 GB RTX 4060.

### Earlier hosted comparison with an adapted prompt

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

### Archived local-run tools

- `data/rerun/` contains raw answers, scores and run settings. `results/` contains the
  verified trial table, summary and accuracy figure.
- The trial table includes diagnostic replay of complete sequences written as numbered prose or
  one triplet per line. Diagnostics are separate from the main answer-format criterion.
- `data/pilot-1.5b/` preserves the original 20-trial pilot where available.
- The current report and poster are linked under the final experiment above.

Run `python -m pip install -r requirements.txt` to install plotting dependencies. Use a separate output directory when regenerating the PDFs for the archived local experiment.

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
