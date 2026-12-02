"""Evaluate a fixed set of Qwen3 checkpoints and recurrence schedules with HF."""

import argparse
import hashlib
import importlib
import json
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Mapping

from looprl.core import LoopConfig
from looprl.research.paired import load_responses, paired_statistics, read_jsonl


@dataclass(frozen=True)
class DepthCase:
    step: int
    checkpoint: Path | None
    dataset: str
    mode: str
    depth: int
    training_loops: int | None
    training_flops: float | None
    schedule: LoopConfig

    @property
    def stem(self) -> str:
        return f"step-{self.step}_{self.dataset}_{self.mode}_k{self.depth}"


def _unique_list(cfg: Mapping[str, Any], name: str, kind: type) -> list[Any]:
    values = cfg[name]
    if not isinstance(values, list) or not values or any(type(x) is not kind for x in values):
        raise ValueError(f"{name} must be a nonempty list of {kind.__name__}")
    if len(set(values)) != len(values):
        raise ValueError(f"Duplicate values in {name}")
    return values


def enumerate_cases(cfg: Mapping[str, Any], root: Path) -> list[DepthCase]:
    steps = _unique_list(cfg, "checkpoints", int)
    depths = _unique_list(cfg, "loop_counts", int)
    datasets = _unique_list(cfg, "datasets", str)
    modes = _unique_list(cfg, "damping_modes", str)
    if min(steps) < 0 or min(depths) < 1 or any(not name.isidentifier() for name in datasets):
        raise ValueError("Require valid steps, positive depths, and identifier-style dataset names")
    start, end = cfg["loop_block"]
    schedules = {}
    for mode in modes:
        for depth in depths:
            if mode == "fixed":
                schedule = LoopConfig(start, end, depth, "damped", cfg["fixed_alpha"], "fixed")
            elif mode in ("inverse_depth", "none"):
                schedule = LoopConfig(
                    start, end, depth, "damped" if mode == "inverse_depth" else "naive"
                )
            else:
                raise ValueError(f"Unknown damping mode: {mode}")
            schedules[mode, depth] = schedule
    cases = []
    for step in steps:
        path = cfg["checkpoint_paths"].get(str(step), cfg["checkpoint_paths"].get(step))
        info = cfg.get("checkpoint_training", {}).get(
            str(step), cfg.get("checkpoint_training", {}).get(step, {})
        )
        for dataset in datasets:
            for (mode, depth), schedule in schedules.items():
                cases.append(
                    DepthCase(
                        step,
                        root / path if path else None,
                        dataset,
                        mode,
                        depth,
                        info.get("loops"),
                        info.get("flops"),
                        schedule,
                    )
                )
    return cases


def _status(case: DepthCase) -> str:
    root = case.checkpoint
    if root is None or not (root / "config.json").is_file():
        return "missing_checkpoint"
    for weights in ("model.safetensors", "pytorch_model.bin"):
        if (root / weights).is_file():
            return "ready"
        index = root / f"{weights}.index.json"
        if index.is_file():
            names = set(json.loads(index.read_text(encoding="utf-8"))["weight_map"].values())
            if names and all((root / name).is_file() for name in names):
                return "ready"
    return "missing_checkpoint"


def _prompt(question: str) -> str:
    return (
        "Solve the following mathematics problem.\nProvide your final answer in \\boxed{}.\n\n"
        f"Problem:\n{question}\n\nSolution:\n"
    )


def _write(path: Path, payload: object) -> None:
    path.write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def _manifest(cases: list[DepthCase]) -> list[dict[str, Any]]:
    return [
        {
            **asdict(case),
            "checkpoint": str(case.checkpoint) if case.checkpoint else None,
            "schedule": case.schedule.to_dict(),
            "status": _status(case),
        }
        for case in cases
    ]


def _split_response(ids: list[int], eos: int, limit: int) -> tuple[list[int], str]:
    if eos in ids:
        return ids[: ids.index(eos) + 1], "eos"
    if len(ids) != limit:
        raise ValueError("Generation stopped before the limit without the configured EOS")
    return ids, "length"


def _evaluate(
    model: Any,
    tokenizer: Any,
    items: list[dict[str, Any]],
    case: DepthCase,
    cfg: Mapping[str, Any],
    scorer: Any,
    device: Any,
    out: Path,
) -> dict[str, Any]:
    import torch
    from transformers import GenerationConfig

    model.config.loop = case.schedule.to_dict()
    case.schedule.stages(model.config.num_hidden_layers)
    cached, limit, batch_size = cfg.get("use_cache", True), cfg["max_new_tokens"], cfg["batch_size"]
    max_prompt = cfg.get("max_prompt_tokens")
    prompts = [item["prompt"] if "prompt" in item else _prompt(item["question"]) for item in items]
    outputs = []
    prompt_lens = []
    generation_seconds = 0.0
    if device.type == "cuda":
        torch.cuda.synchronize(device)
        torch.cuda.empty_cache()
    generation_kwargs = GenerationConfig(
        use_cache=cached,
        max_new_tokens=limit,
        do_sample=False,
        num_beams=1,
        eos_token_id=tokenizer.eos_token_id,
        pad_token_id=tokenizer.pad_token_id,
    )
    for start in range(0, len(prompts), batch_size):
        encoded = tokenizer(
            prompts[start : start + batch_size],
            add_special_tokens=False,
            padding=True,
            return_tensors="pt",
        ).to(device)
        shape = encoded["input_ids"].shape[-1]
        if max_prompt is not None and shape > max_prompt:
            raise ValueError(f"Found prompt longer than configured maximum {max_prompt}")
        lengths = encoded.attention_mask.sum(-1).tolist()
        if min(lengths) < 1:
            raise ValueError("A prompt tokenized to an empty sequence")
        prompt_lens.extend(lengths)
        with torch.inference_mode():
            if start == 0:
                for _ in range(cfg.get("warmup_repetitions", 0)):
                    model.generate(**encoded, generation_config=generation_kwargs)
                if device.type == "cuda":
                    torch.cuda.synchronize(device)
                    torch.cuda.reset_peak_memory_stats(device)
            started = time.perf_counter()
            generated = model.generate(**encoded, generation_config=generation_kwargs)
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        generation_seconds += time.perf_counter() - started
        outputs.extend(
            _split_response(x, tokenizer.eos_token_id, limit) for x in generated[:, shape:].tolist()
        )
    texts = tokenizer.batch_decode([ids for ids, _ in outputs], skip_special_tokens=True)
    labels = scorer(
        texts, [item["answer"] for item in items], [why == "length" for _, why in outputs]
    )
    if len(labels) != len(items):
        raise ValueError("Scorer returned an unexpected number of predictions")
    rows = []
    for item, (ids, why), text, verdict in zip(items, outputs, texts, labels, strict=True):
        if type(verdict["correct"]) is not bool or not isinstance(verdict["status"], str):
            raise ValueError("Scorer must return boolean correct and string status per item")
        rows.append(
            {
                "id": item["id"],
                "n": 1,
                "correct": [int(verdict["correct"])],
                "lengths": [len(ids)],
                "finish_reason": [why],
                "statuses": [verdict["status"]],
                "completions": [text],
            }
        )
    with (out / f"{case.stem}.jsonl").open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    response_lens = [len(ids) for ids, _ in outputs]
    memory = torch.cuda.max_memory_allocated(device) if device.type == "cuda" else None
    inference_flops = None
    if cfg.get("estimate_flops", False):
        from looprl.profiling import ModelProfile, Trajectory, estimate_rollout

        profile = ModelProfile.from_config(model.config, loop=case.schedule)
        paths = [Trajectory(p, r) for p, r in zip(prompt_lens, response_lens, strict=True)]
        inference_flops = estimate_rollout(profile, paths, use_cache=cached).total_flops
    return {
        "case": case.stem,
        "step": case.step,
        "dataset": case.dataset,
        "training_loops": case.training_loops,
        "training_flops": case.training_flops,
        "test_loops": case.depth,
        "damping_mode": case.mode,
        "alpha": case.schedule.damping_alpha,
        "architecture_fingerprint": model.config.architecture_fingerprint,
        "correct": sum(row["correct"][0] for row in rows),
        "n": len(rows),
        "inference_flops": inference_flops,
        "generation_seconds": generation_seconds,
        "peak_allocated_bytes": memory,
        "peak_reserved_bytes": torch.cuda.max_memory_reserved(device)
        if device.type == "cuda"
        else None,
        "generated_tokens": sum(response_lens),
        "generated_tokens_per_second": sum(response_lens) / generation_seconds,
    }


def run(cfg: Mapping[str, Any], root: Path, out: Path, *, device_name: str) -> list[dict[str, Any]]:
    import torch
    from transformers import AutoConfig, AutoTokenizer, GenerationConfig
    from transformers import __version__ as transformers_version

    import looprl.hf_registration  # noqa: F401
    from looprl.models.qwen3 import Qwen3LoopConfig, Qwen3LoopForCausalLM

    cases = enumerate_cases(cfg, root)
    available = [case for case in cases if _status(case) == "ready"]
    out.mkdir(parents=True, exist_ok=False)
    manifest = {
        "protocol": dict(cfg),
        "cases": _manifest(cases),
        "device": device_name,
        "torch": torch.__version__,
        "transformers": transformers_version,
    }
    _write(out / "manifest.json", manifest)
    if not available:
        _write(out / "results.json", [])
        return []
    if (
        type(cfg["batch_size"]) is not int
        or type(cfg["max_new_tokens"]) is not int
        or min(cfg["batch_size"], cfg["max_new_tokens"]) < 1
    ):
        raise ValueError("batch_size and max_new_tokens must be positive integers")
    warmup = cfg.get("warmup_repetitions", 0)
    if type(warmup) is not int or warmup < 0 or cfg.get("sampling", "greedy") != "greedy":
        raise ValueError("Use nonnegative warmup_repetitions and greedy sampling")
    device = torch.device(device_name)
    dtype = {"float32": torch.float32, "bfloat16": torch.bfloat16}[cfg["dtype"]]
    torch.manual_seed(cfg["seed"])
    tokenizer_path = root / cfg["tokenizer"]
    tokenizer = AutoTokenizer.from_pretrained(
        tokenizer_path, local_files_only=True, padding_side="left"
    )
    if tokenizer.eos_token_id is None:
        raise ValueError("A tokenizer EOS token is required")
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    manifest["tokenizer_sha256"] = {
        path.name: hashlib.sha256(path.read_bytes()).hexdigest()
        for path in sorted(tokenizer_path.iterdir())
        if path.is_file() and path.suffix in (".json", ".txt", ".model")
    }
    module, function = cfg["verifier"].rsplit(":", 1)
    scorer = getattr(importlib.import_module(module), function)
    datasets = {}
    hashes = {}
    for dataset in cfg["datasets"]:
        path = root / cfg["dataset_paths"][dataset]
        rows = read_jsonl(path)
        if not rows or len({row["id"] for row in rows}) != len(rows):
            raise ValueError(f"Empty dataset or duplicate IDs: {dataset}")
        hashes[dataset] = hashlib.sha256(path.read_bytes()).hexdigest()
        datasets[dataset] = rows
    manifest["dataset_sha256"] = hashes
    _write(out / "manifest.json", manifest)
    training_groups = {}
    for case in available:
        training_groups.setdefault(case.step, []).append(case)
    results = []
    transitions = []
    for step, group in training_groups.items():
        checkpoint = group[0].checkpoint
        fields = AutoConfig.from_pretrained(checkpoint, local_files_only=True)
        if fields.model_type == "qwen3":
            fields = Qwen3LoopConfig.from_dense(fields, group[0].schedule)
        elif fields.model_type != "qwen3_loop":
            raise ValueError("The current depth evaluator supports Qwen3 text checkpoints")
        fields.loop = group[0].schedule.to_dict()
        model, diagnostics = Qwen3LoopForCausalLM.from_pretrained(
            checkpoint,
            config=fields,
            dtype=dtype,
            local_files_only=True,
            attn_implementation=cfg.get("attention_backend", "sdpa"),
            output_loading_info=True,
        )
        if any(diagnostics[key] for key in ("missing_keys", "unexpected_keys", "mismatched_keys")):
            raise ValueError(f"Checkpoint did not load strictly: {diagnostics}")
        model = model.to(device).eval()
        # HF fills unspecified fields from the model's attached generation settings.
        model.generation_config = GenerationConfig()
        config_sha = hashlib.sha256((checkpoint / "config.json").read_bytes()).hexdigest()
        for case in group:
            row = _evaluate(
                model, tokenizer, datasets[case.dataset], case, cfg, scorer, device, out
            )
            row.update(
                accuracy=row["correct"] / row["n"],
                dataset_sha256=hashes[case.dataset],
                checkpoint_config_sha256=config_sha,
            )
            results.append(row)
            _write(out / "results.json", results)
        del model
        for a in group:
            if a.depth != 1:
                continue
            left = load_responses(out / f"{a.stem}.jsonl")
            for b in group:
                if b.dataset == a.dataset and b.mode == a.mode and b.depth != 1:
                    right = load_responses(out / f"{b.stem}.jsonl")
                    result = paired_statistics(
                        list(left.values()), [right[k] for k in left], draws=0
                    )
                    transitions.append({"from": a.stem, "to": b.stem, **result})
    _write(out / "error_transitions.json", transitions)
    return results


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--plan-only", action="store_true")
    parser.add_argument("--plot", action="store_true")
    args = parser.parse_args()
    if args.config.suffix in (".yaml", ".yml"):
        import yaml

        config = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    else:
        config = json.loads(args.config.read_text(encoding="utf-8"))
    cfg = config["evaluation"]
    root = args.config.resolve().parent
    if args.plan_only:
        rows = _manifest(enumerate_cases(cfg, root))
        args.output.mkdir(parents=True, exist_ok=False)
        _write(args.output / "manifest.json", rows)
        return
    rows = run(cfg, root, args.output, device_name=args.device)
    if args.plot and rows:
        from looprl.research.depth_plots import plot_depth_sweep

        plot_depth_sweep(rows, args.output)


if __name__ == "__main__":
    main()
