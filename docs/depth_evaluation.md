# Checkpoint and loop-depth evaluation

Copy [the configuration](../configs/depth_sweep.example.yaml) and set the local HF checkpoint directories, tokenizer, and dataset paths. The CLI resolves paths relative to the configuration file and plans only the listed steps. Missing paths are recorded in `manifest.json`. A veRL actor checkpoint must first be exported to HF format.

```sh
python -m looprl.research.depth depth.yaml outputs/plan --plan-only
python -m looprl.research.depth depth.yaml outputs/sweep --device cuda:0 --plot
```

The evaluator loads each checkpoint once. Every cell starts fresh caches and decodes the same ordered prompts with the same tokenizer, left padding, EOS, length cap and greedy sampling. The `fixed` mode holds alpha constant across depths. At depth 1 it still applies the configured alpha. Both `inverse_depth` at depth 1 and `none` at depth 1 give a single undamped execution. The fixed-alpha mode is available for HF Qwen3. Native vLLM explicitly rejects it pending qualification.

The scorer receives lists of decoded completions, answers and length-limit flags. It returns one mapping per example with a `correct` boolean and a `status` string. The example uses the archival `rl_loop` MathVerifier, which must be importable alongside its matching dependencies. Other scorers can be supplied as `module:function`. The built-in question formatter uses the historical `math_cot` prompt. For input already rendered with a different fixed prompt policy, put the same `prompt` field in the dataset for every cell.

`results.json` records accuracy, response tokens, generation time, allocator peaks and optional estimated FLOPs. Prompt and response lengths used for inference FLOPs exclude padding. Timed generation includes kernels and generation overhead and excludes tokenization, verification and configured warm-up. Training FLOPs come from the paired training ledger supplied in `checkpoint_training`, with a common estimation scope for all checkpoints being compared. The output contains per-question records, within-checkpoint error transition counts and PDF curves and Pareto frontiers. Unavailable metrics remain unset, including CUDA memory on CPU runs.

Use validation data for checkpoint or hyperparameter selection before evaluating selected configurations on held-out tests. The CLI enumerates results and never selects a checkpoint. GPU latency comparisons require the same device, execution policy and load conditions. Historic BF16 scores may be sensitive to the generation backend and padding layout. Match those settings for a bit-level replay.
