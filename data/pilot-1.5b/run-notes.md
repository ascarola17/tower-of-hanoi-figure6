# Main experiment

- Model and quantization: DeepSeek-R1-Distill-Qwen-1.5B, Ollama tag `deepseek-r1:1.5b`, Q4_K_M.
- Ollama model ID: `e0979632db5a`.
- Runtime and hardware: Ollama 0.40.17 local chat API on an NVIDIA RTX 4060.
- Run date: November 29, 2026.
- Sampling: temperature 0.6, thinking enabled, 8,192 context tokens, and 4,096 maximum generated tokens. Remaining sampling options use model/runtime defaults.
- Design: four trials per size from 2 through 6 disks, for 20 independent requests. Seed is `1000 × disk count + trial number`. One fresh user prompt per request, no tools or examples beyond the one-disk format demonstration.
- Files: `trials.csv` lists the planned trials, `prompts/` contains exact input text, and `responses/` contains the final answer and finish metadata for each trial.
- The earlier Qwen pilot used a different model and a two-disk prompt example. Both pilot conditions remain separate from the DeepSeek results.
