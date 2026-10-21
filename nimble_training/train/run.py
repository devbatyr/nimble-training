"""Trainer: Nimble's candidate-logit method on the Phase 2 examples, starting from the Nimble-v3 adapter.

    python -m nimble_training.train --dataset-id <id>[-debug] --precision nf4|bf16 [--probe] ...

Reused from Nimble (imported, not copied; submodule 4edb070): `CandidateCollator`, `candidate_logits`, `candidate_projection`
(`nimble.training.schema_train`, `nimble.scoring.cuda_scorer`). Own code: the loop (Trainer's schedule, clipping, AdamW and bf16
autocast, reproduced), class weights, 4-bit loading (shared with the scorer), CSV log, early stopping, contract checkpoint.
Differences from `schema_train.py` are listed in `DEVIATIONS` and written to run_config.json.
"""
import argparse
import json
import math
import random
import time
from pathlib import Path

from nimble_training import NIMBLE_ROOT, REPO_ROOT
from nimble_training.train import checkpoint, data, loss as losses, runinfo

DEVIATIONS = [
    "starts from the Nimble-v3 adapter (PeftModel.from_pretrained(..., is_trainable=True)), r=64 alpha=128 and target modules as in v3; "
    "the reference makes a new r=16 adapter",
    "per-example class weights from train (Phase 2) in the loss; the reference is unweighted (--no-class-weights switches it off)",
    "lora_dropout stays as saved in v3 (0.0); the reference uses 0.05",
    "own training loop instead of transformers.Trainer: same AdamW, linear schedule with warmup, max_grad_norm 1, bf16 autocast, "
    "gradient checkpointing (non-reentrant), micro-batch 1 x accumulation 8",
    "validation uses the scorer path (backbone hidden state + FP32 candidate projection, no autocast), so `before` equals baseline A; "
    "training uses the reference `candidate_logits` (bf16 autocast, full-vocabulary logits at the last position)",
    "precision nf4: base loaded exactly as in QuantizedCandidateScorer; prepare_model_for_kbit_training is NOT used (it would upcast "
    "embed_tokens/lm_head to FP32); non-reentrant gradient checkpointing needs no input grads",
]


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--dataset-id", required=True, help="directory name under data/processed/ (with -debug for the debug file)")
    p.add_argument("--precision", choices=("bf16", "nf4"), default="nf4")
    p.add_argument("--train-n", type=int, default=0, help="seeded random subset of train examples (0 = all)")
    p.add_argument("--include-longest", action="store_true", help="the longest train example is always in the --train-n sample")
    p.add_argument("--valid-n", type=int, default=0, help="seeded random subset of valid examples (0 = all)")
    p.add_argument("--max-steps", type=int, default=80)
    p.add_argument("--warmup-steps", type=int, default=8)
    p.add_argument("--learning-rate", type=float, default=5e-5)
    p.add_argument("--grad-accum", type=int, default=8)
    p.add_argument("--max-grad-norm", type=float, default=1.0)
    p.add_argument("--max-length", type=int, default=2048, help="examples with more prompt tokens are dropped (counted)")
    p.add_argument("--seed", type=int, default=17)
    p.add_argument("--eval-every", type=int, default=0, help="validate every N steps (0: only before and at the end)")
    p.add_argument("--patience", type=int, default=0, help="stop after N validations without valid log-loss improvement (0: off)")
    p.add_argument("--no-class-weights", action="store_true")
    p.add_argument("--probe", action="store_true", help="measure VRAM of one forward+backward step and exit")
    p.add_argument("--baseline-predictions", type=Path, help="baseline A valid.jsonl ({id,p}); `before` is compared against it")
    p.add_argument("--run-id")
    p.add_argument("--reason", default="")
    p.add_argument("--debug", action="store_true", help="debug dataset: mechanics only, no quality conclusions")
    p.add_argument("--runs-dir", type=Path, default=REPO_ROOT / "runs")
    return p.parse_args(argv)


def paths():
    return json.loads((REPO_ROOT / "models" / "hf" / "paths.json").read_text())


def load_model(precision, base_path, adapter_path):
    """(peft_model, inner) — adapter trainable, vision tower dropped (never used)."""
    import torch
    from peft import PeftModel

    if precision == "nf4":
        from nimble_training.quantized_scorer import load_quantized_base

        base, _ = load_quantized_base(base_path)
    else:
        from nimble.training.model_loading import load_base

        base = load_base("Qwen/Qwen3.5-9B", json.loads((Path(adapter_path) / "schema_config.json").read_text())["revision"])
    base.config.use_cache = False
    model = PeftModel.from_pretrained(base, adapter_path, is_trainable=True)
    inner = model.base_model.model
    inner.model.visual = None
    torch.cuda.empty_cache()
    inner.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    return model, inner


def trainable_report(model):
    names = [n for n, p in model.named_parameters() if p.requires_grad]
    bad = [n for n in names if "lora_" not in n or ".language_model." not in n]
    if bad or not names:
        raise RuntimeError(f"Unexpected trainable parameters: {bad[:5] or 'none trainable'}")
    return {"trainable_tensors": len(names), "trainable_params": sum(p.numel() for n, p in model.named_parameters() if p.requires_grad)}


def evaluate(model, inner, examples):
    """Scorer path: P(true) per example (candidate index 1), plus metrics. Model returns to train mode afterwards."""
    import torch
    from nimble.scoring.cuda_scorer import candidate_projection

    was_training = model.training
    model.eval()
    ps = {}
    with torch.inference_mode():
        for e in examples:
            tokens = torch.tensor([e["input_ids"]], device="cuda")
            hidden = inner.model(input_ids=tokens, use_cache=False).last_hidden_state[:, -1, :]
            logits = candidate_projection(hidden, inner.get_output_embeddings().weight, e["candidate_ids"])[0]
            if not torch.isfinite(logits).all():
                raise FloatingPointError("Non-finite candidate logits in validation")
            ps[e["id"]] = torch.softmax(logits, -1)[1].item()
    model.train(was_training)
    ids = [e["id"] for e in examples]
    metrics = losses.binary_metrics([ps[i] for i in ids], [e["label_index"] for e in examples])
    return metrics, ps


def compare_to_baseline(ps, baseline_path):
    rows = {}
    for line in Path(baseline_path).read_text().splitlines():
        r = json.loads(line)
        rows[r["id"]] = r["p"]
    common = [i for i in ps if i in rows]
    if not common:
        return {"compared": 0}
    diffs = [abs(ps[i] - rows[i]) for i in common]
    return {"compared": len(common), "max_abs_dp": max(diffs), "mean_abs_dp": sum(diffs) / len(diffs), "baseline_file": str(baseline_path)}


def micro_step(model, collator, rows, use_weights, accum):
    import torch
    from nimble.training.schema_train import candidate_logits

    batch = {k: v.to("cuda") for k, v in data.collate(collator, rows).items()}
    with torch.autocast("cuda", dtype=torch.bfloat16):
        logits = candidate_logits(model, batch)
    loss, ce = losses.weighted_loss(logits, batch["labels"], batch["weights"] if use_weights else None)
    (loss / accum).backward()
    return loss.detach(), ce


def probe(model, collator, train, args, out_dir):
    """One forward+backward on the longest selected example and on a 2K-token synthetic card; peak VRAM for each."""
    import torch

    longest = max(train, key=lambda e: len(e["input_ids"]))
    ids = longest["input_ids"]
    tail = 60
    synthetic = dict(longest, id="synthetic-2048", input_ids=(ids[:-tail] * (2048 // max(1, len(ids) - tail) + 1))[:2048 - tail] + ids[-tail:])
    results = {}
    model.train()
    for name, ex in (("longest_selected", longest), ("synthetic_2048", synthetic)):
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        started = time.perf_counter()
        micro_step(model, collator, [data.to_batch_row(ex)], not args.no_class_weights, 1)
        torch.cuda.synchronize()
        results[name] = {"tokens": len(ex["input_ids"]), "peak_gib": torch.cuda.max_memory_allocated() / 2**30,
                         "seconds": time.perf_counter() - started}
        model.zero_grad(set_to_none=True)
    results["allocated_after_load_gib"] = torch.cuda.memory_allocated() / 2**30
    results["gpu_total_gib"] = torch.cuda.get_device_properties(0).total_memory / 2**30
    (out_dir / "probe.json").write_text(json.dumps(results, indent=2) + "\n")
    print(json.dumps({"probe": results}), flush=True)


def train(args):
    import torch
    from transformers import AutoTokenizer, get_linear_schedule_with_warmup
    from nimble.training.schema_train import CandidateCollator

    if args.max_steps <= 0 or not 0 <= args.warmup_steps < args.max_steps:
        raise ValueError("max-steps must be positive and warmup smaller than max-steps")
    p = paths()
    proc = REPO_ROOT / "data" / "processed" / args.dataset_id
    files = {"train": proc / "examples-train.jsonl", "valid": proc / "examples-valid.jsonl"}
    train_all, valid_all = data.load_examples(files["train"]), data.load_examples(files["valid"])
    keep = [e for e in train_all if len(e["input_ids"]) <= args.max_length]
    dropped_long = len(train_all) - len(keep)
    train_ex, valid_ex = data.select(keep, args.train_n, args.seed, args.include_longest), data.select(valid_all, args.valid_n, args.seed)
    run_id = args.run_id or time.strftime("%Y%m%d-%H%M%S") + f"-{args.precision}" + ("-debug" if args.debug else "")
    out = args.runs_dir / run_id
    if out.exists() and any(out.iterdir()):
        raise ValueError(f"{out} exists and is not empty")
    out.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(args.seed)
    random.seed(args.seed)

    tokenizer = AutoTokenizer.from_pretrained(p["base"])
    base_contract = json.loads((Path(p["adapter"]) / "schema_config.json").read_text())
    checkpoint.check_checkpoint(p["adapter"], tokenizer)   # the starting adapter must pass our contract check
    model, inner = load_model(args.precision, p["base"], p["adapter"])
    trainable = trainable_report(model)
    collator = CandidateCollator(tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id)

    config = {"run_id": run_id, "reason": args.reason, "debug": args.debug, "dataset_id": args.dataset_id, "precision": args.precision,
              "seed": args.seed, "args": {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
              "example_files_sha256": {k: data.sha256_file(v) for k, v in files.items()},
              "selection": {"train": len(train_ex), "valid": len(valid_ex), "train_available": len(train_all), "valid_available": len(valid_all),
                            "dropped_longer_than_max_length": dropped_long, "method": "seeded random sample, file order kept"},
              "base_revision": base_contract["revision"], "adapter_revision": Path(p["adapter"]).name, "adapter_sha256": p.get("adapter_sha256"),
              "repo_commit": runinfo.git_rev(REPO_ROOT), "submodule_commit": runinfo.git_rev(NIMBLE_ROOT),
              "versions": runinfo.package_versions(), "gpu": torch.cuda.get_device_name(0), "trainable": trainable,
              "token_lengths": {"train_max": max(len(e["input_ids"]) for e in train_ex), "train_mean": sum(len(e["input_ids"]) for e in train_ex) / len(train_ex),
                                "valid_max": max(len(e["input_ids"]) for e in valid_ex)},
              "deviations_from_reference": DEVIATIONS}
    runinfo.write_run_config(out / "run_config.json", config)
    if args.probe:
        probe(model, collator, train_ex, args, out)
        return

    use_weights = not args.no_class_weights
    log = runinfo.TrainLog(out / "train_log.csv")
    before_metrics, before_ps = evaluate(model, inner, valid_ex)
    before = {"metrics": before_metrics, "p": before_ps}
    if args.baseline_predictions:
        before["vs_baseline_a"] = compare_to_baseline(before_ps, args.baseline_predictions)
    (out / "before.json").write_text(json.dumps(before, indent=1) + "\n")
    print(json.dumps({"before": {**before_metrics, **before.get("vs_baseline_a", {})}}), flush=True)
    log.write(step=0, valid_log_loss=before_metrics["log_loss"], valid_brier=before_metrics["brier"], valid_n=before_metrics["n"])

    params = [q for q in model.parameters() if q.requires_grad]
    optimizer = torch.optim.AdamW(params, lr=args.learning_rate, weight_decay=0.0)
    scheduler = get_linear_schedule_with_warmup(optimizer, args.warmup_steps, args.max_steps)
    stopper = losses.EarlyStopping(args.patience)
    rng = random.Random(args.seed)
    queue = []

    def next_example():
        if not queue:
            queue.extend(rng.sample(range(len(train_ex)), len(train_ex)))
        return train_ex[queue.pop()]

    model.train()
    started, step_times, stopped_early = time.monotonic(), [], False
    step = 0
    for step in range(1, args.max_steps + 1):
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        t0 = time.perf_counter()
        total, total_ce = 0.0, 0.0
        for _ in range(args.grad_accum):
            loss, ce = micro_step(model, collator, [data.to_batch_row(next_example())], use_weights, args.grad_accum)
            total += loss.item() / args.grad_accum
            total_ce += ce.item() / args.grad_accum
        grad_norm = torch.nn.utils.clip_grad_norm_(params, args.max_grad_norm).item()
        if not math.isfinite(grad_norm):
            raise FloatingPointError(f"Non-finite gradient norm at step {step}")
        lr = scheduler.get_last_lr()[0]
        optimizer.step()
        scheduler.step()
        optimizer.zero_grad(set_to_none=True)
        torch.cuda.synchronize()
        seconds = time.perf_counter() - t0
        step_times.append(seconds)
        row = dict(step=step, loss=total, ce=total_ce, lr=lr, grad_norm=grad_norm, vram_alloc_gib=torch.cuda.memory_allocated() / 2**30,
                   vram_peak_gib=torch.cuda.max_memory_allocated() / 2**30, step_seconds=seconds)
        if step < args.max_steps and args.eval_every and step % args.eval_every == 0:
            metrics, _ = evaluate(model, inner, valid_ex)
            row.update(valid_log_loss=metrics["log_loss"], valid_brier=metrics["brier"], valid_n=metrics["n"])
            improved, stop = stopper.update(metrics["log_loss"], step)
            if improved:
                save(model, out / "adapter-best", base_contract, config, step)
            stopped_early = stop
        log.write(**row)
        print(json.dumps({k: (round(v, 5) if isinstance(v, float) else v) for k, v in row.items()}), flush=True)
        if stopped_early:
            break
    elapsed = time.monotonic() - started
    after_metrics, after_ps = evaluate(model, inner, valid_ex)
    stopper.update(after_metrics["log_loss"], step)
    log.write(step=step, valid_log_loss=after_metrics["log_loss"], valid_brier=after_metrics["brier"], valid_n=after_metrics["n"])
    save(model, out / "adapter-last", base_contract, config, step)
    (out / "after.json").write_text(json.dumps({"metrics": after_metrics, "p": after_ps, "step": step}, indent=1) + "\n")
    ordered = sorted(step_times)
    summary = {"steps": step, "stopped_early": stopped_early, "train_seconds": elapsed, "step_seconds_mean": sum(step_times) / len(step_times),
               "step_seconds_p95": ordered[min(len(ordered) - 1, math.ceil(0.95 * len(ordered)) - 1)],
               "vram_peak_gib": torch.cuda.max_memory_allocated() / 2**30, "before": before_metrics, "after": after_metrics}
    (out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps({"summary": summary}), flush=True)


def save(model, directory, base_contract, config, step):
    model.save_pretrained(str(directory))
    training = {"run_id": config["run_id"], "step": step, "precision": config["precision"], "debug": config["debug"],
                "dataset_id": config["dataset_id"], "seed": config["seed"], "start_adapter": config["adapter_revision"],
                "lora_rank": 64, "learning_rate": config["args"]["learning_rate"]}
    checkpoint.save_schema_config(directory, checkpoint.build_schema_config(base_contract, training))


if __name__ == "__main__":
    train(parse_args())
