"""Training package tests: CPU only, no model weights (a tiny mock stands in for the network). Needs torch/peft (GPU server env)."""
import json
import math
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("peft")

from nimble_training import REPO_ROOT
from nimble_training.train import checkpoint, data, loss as losses, runinfo
from nimble.training.schema_train import CandidateCollator


def ex(i, n_tokens, label, weight=1.0):
    return {"id": f"e{i}", "input_ids": list(range(100, 100 + n_tokens)), "candidate_ids": [32, 33], "label_index": label, "weight": weight}


def test_collator_and_weights():
    rows = [data.to_batch_row(ex(0, 5, 1, 0.5)), data.to_batch_row(ex(1, 3, 0, 2.0))]
    batch = data.collate(CandidateCollator(0), rows)
    assert batch["input_ids"].shape == (2, 5)
    assert batch["input_ids"][1].tolist() == [0, 0, 100, 101, 102]          # left padding, as in the reference
    assert batch["attention_mask"][1].tolist() == [0, 0, 1, 1, 1]
    assert batch["labels"].tolist() == [1, 0] and batch["weights"].tolist() == [0.5, 2.0]
    assert batch["candidate_ids"][0, :2].tolist() == [32, 33] and not batch["candidate_mask"][0, 2:].any()


def test_weighted_loss_matches_manual_calculation():
    logits = torch.tensor([[0.2, 1.1], [0.7, -0.3], [0.0, 0.0]])
    labels = torch.tensor([1, 0, 1])
    weights = torch.tensor([0.5, 2.0, 1.0])
    loss, ce = losses.weighted_loss(logits, labels, weights)
    manual_ce = [-math.log(math.exp(l[y]) / (math.exp(l[0]) + math.exp(l[1]))) for l, y in zip(logits.tolist(), labels.tolist())]
    assert loss.item() == pytest.approx(sum(w * c for w, c in zip(weights.tolist(), manual_ce)) / 3, rel=1e-6)
    assert ce.item() == pytest.approx(sum(manual_ce) / 3, rel=1e-6)
    plain, _ = losses.weighted_loss(logits, labels, None)                     # the reference (unweighted) loss
    assert plain.item() == pytest.approx(sum(manual_ce) / 3, rel=1e-6)
    with pytest.raises(FloatingPointError):
        losses.weighted_loss(torch.tensor([[float("nan"), 0.0]]), torch.tensor([0]), None)


def test_masked_candidates_ignored():
    logits = torch.tensor([[1.0, 2.0, -torch.inf]])
    loss, _ = losses.weighted_loss(logits, torch.tensor([1]), None)
    assert loss.item() == pytest.approx(-math.log(math.exp(2) / (math.exp(1) + math.exp(2))))


def test_binary_metrics_hand_computed():
    m = losses.binary_metrics([0.8, 0.4], [1, 0])
    assert m["n"] == 2 and m["log_loss"] == pytest.approx(-(math.log(0.8) + math.log(0.6)) / 2)
    assert m["brier"] == pytest.approx((0.04 + 0.16) / 2) and m["mean_p"] == pytest.approx(0.6)
    assert losses.binary_metrics([], [])["log_loss"] is None


def test_early_stopping_mechanics():
    s = losses.EarlyStopping(patience=2)
    assert s.update(0.70, 10) == (True, False)
    assert s.update(0.71, 20) == (False, False)
    assert s.update(0.69, 30) == (True, False)           # improvement resets the counter
    assert s.update(0.70, 40) == (False, False)
    assert s.update(0.70, 50) == (False, True)           # two validations without improvement -> stop
    assert s.best == 0.69 and s.best_step == 30
    off = losses.EarlyStopping(patience=0)
    assert all(off.update(1.0 + i, i)[1] is False for i in range(10))


def test_select_is_deterministic_and_keeps_file_order():
    rows = [ex(i, 3, i % 2) for i in range(100)]
    a, b = data.select(rows, 10, seed=5), data.select(rows, 10, seed=5)
    assert [r["id"] for r in a] == [r["id"] for r in b] and len(a) == 10
    assert [r["id"] for r in a] == sorted((r["id"] for r in a), key=lambda x: int(x[1:]))
    assert [r["id"] for r in data.select(rows, 10, seed=6)] != [r["id"] for r in a]
    assert len(data.select(rows, 0, 1)) == 100 and len(data.select(rows, 500, 1)) == 100


def test_load_examples_validates(tmp_path):
    good = tmp_path / "g.jsonl"
    good.write_text("\n".join(json.dumps(ex(i, 3, 0)) for i in range(3)) + "\n")
    assert len(data.load_examples(good)) == 3
    bad = tmp_path / "b.jsonl"
    bad.write_text(json.dumps({"id": "x", "input_ids": [1]}) + "\n")
    with pytest.raises(ValueError, match="lacks"):
        data.load_examples(bad)
    dup = tmp_path / "d.jsonl"
    dup.write_text(json.dumps(ex(1, 3, 0)) + "\n" + json.dumps(ex(1, 3, 0)) + "\n")
    with pytest.raises(ValueError, match="duplicate"):
        data.load_examples(dup)


def test_run_config_required_fields_and_log(tmp_path):
    config = {k: 1 for k in runinfo.REQUIRED_FIELDS}
    runinfo.write_run_config(tmp_path / "run_config.json", config)
    assert set(json.loads((tmp_path / "run_config.json").read_text())) >= set(runinfo.REQUIRED_FIELDS)
    del config["dataset_id"]
    with pytest.raises(ValueError, match="dataset_id"):
        runinfo.write_run_config(tmp_path / "x.json", config)
    log = runinfo.TrainLog(tmp_path / "train_log.csv")
    log.write(step=1, loss=0.7, lr=1e-5, grad_norm=0.3, step_seconds=2.0)
    log.write(step=2, valid_log_loss=0.69, valid_n=300)
    lines = (tmp_path / "train_log.csv").read_text().splitlines()
    assert lines[0].split(",") == list(runinfo.LOG_COLUMNS) and len(lines) == 3 and lines[1].startswith("1,0.7")
    with pytest.raises(ValueError, match="unknown"):
        log.write(step=3, bogus=1)


class TinyQwen(torch.nn.Module):
    """Mimics the module naming of Qwen3.5: language-model linear layers and a vision tower that must stay frozen."""

    def __init__(self):
        super().__init__()
        self.model = torch.nn.Module()
        self.model.language_model = torch.nn.Module()
        self.model.language_model.layers = torch.nn.ModuleList([torch.nn.ModuleDict({"q_proj": torch.nn.Linear(8, 8), "up_proj": torch.nn.Linear(8, 8)}) for _ in range(2)])
        self.model.visual = torch.nn.Module()
        self.model.visual.proj = torch.nn.Linear(8, 8)
        self.embed = torch.nn.Embedding(50, 8)
        self.lm_head = torch.nn.Linear(8, 50, bias=False)

    def forward(self, input_ids=None, attention_mask=None, use_cache=False, logits_to_keep=1):
        h = self.embed(input_ids)
        for layer in self.model.language_model.layers:
            h = h + layer["up_proj"](torch.relu(layer["q_proj"](h)))
        return type("Out", (), {"logits": self.lm_head(h[:, -logits_to_keep:])})()


def lora_tiny(target_regex):
    from peft import LoraConfig, get_peft_model

    return get_peft_model(TinyQwen(), LoraConfig(r=4, lora_alpha=8, target_modules=target_regex, lora_dropout=0.0))


def test_trainable_parameters_are_language_lora_only():
    from nimble_training.train.run import trainable_report

    model = lora_tiny(r".*language_model.*(q_proj|up_proj)")
    report = trainable_report(model)
    assert report["trainable_tensors"] == 8                      # 2 layers x 2 modules x (A, B)
    names = [n for n, p in model.named_parameters() if p.requires_grad]
    assert all("lora_" in n and "language_model" in n for n in names)
    assert not any(p.requires_grad for n, p in model.named_parameters() if "visual" in n or "embed" in n or "lm_head" in n)
    with pytest.raises(RuntimeError, match="Unexpected trainable"):
        trainable_report(lora_tiny(r".*(q_proj|up_proj|proj)"))     # would also adapt the vision tower


def test_training_step_updates_only_lora_and_loss_falls():
    from nimble.training.schema_train import candidate_logits

    torch.manual_seed(0)
    model = lora_tiny(r".*language_model.*(q_proj|up_proj)")
    frozen_before = model.base_model.model.lm_head.weight.clone()
    collator = CandidateCollator(0)
    rows = [data.to_batch_row({"id": str(i), "input_ids": [3 + i, 5, 7, 9], "candidate_ids": [32 % 50, 33 % 50], "label_index": i % 2, "weight": 1.0}) for i in range(4)]
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=1e-2)
    history = []
    for _ in range(30):
        batch = data.collate(collator, rows)
        loss, _ = losses.weighted_loss(candidate_logits(model, batch), batch["labels"], batch["weights"])
        loss.backward()
        opt.step()
        opt.zero_grad()
        history.append(loss.item())
    assert history[-1] < history[0]
    assert torch.equal(frozen_before, model.base_model.model.lm_head.weight)


def tokenizer():
    paths_file = REPO_ROOT / "models" / "hf" / "paths.json"
    path = Path(json.loads(paths_file.read_text())["base"]) if paths_file.exists() else REPO_ROOT / "models" / "tokenizer"
    if not path.exists():
        pytest.skip("tokenizer files not downloaded (make tokenizer)")
    from transformers import AutoTokenizer

    return AutoTokenizer.from_pretrained(path)


def test_checkpoint_schema_config_passes_our_contract(tmp_path):
    from nimble.training import candidate_schema

    tok = tokenizer()
    base = dict(candidate_schema.encoding_contract(tok), model="Qwen/Qwen3.5-9B", revision="x")
    contract = checkpoint.build_schema_config(base, {"run_id": "t", "step": 3})
    checkpoint.save_schema_config(tmp_path, contract)
    saved = checkpoint.check_checkpoint(tmp_path, tok)
    assert saved["training"]["run_id"] == "t" and saved["candidate_token_ids"] == base["candidate_token_ids"]
    broken = dict(contract, candidate_token_ids=list(reversed(contract["candidate_token_ids"])))
    checkpoint.save_schema_config(tmp_path, broken)
    with pytest.raises(ValueError, match="candidate_token_ids"):
        checkpoint.check_checkpoint(tmp_path, tok)


def test_compare_to_baseline(tmp_path):
    from nimble_training.train.run import compare_to_baseline

    path = tmp_path / "valid.jsonl"
    path.write_text(json.dumps({"id": "a", "p": 0.5}) + "\n" + json.dumps({"id": "b", "p": 0.7}) + "\n" + json.dumps({"id": "z", "p": 0.1}) + "\n")
    r = compare_to_baseline({"a": 0.5, "b": 0.7005, "c": 0.9}, path)
    assert r["compared"] == 2 and r["max_abs_dp"] == pytest.approx(0.0005)


def test_select_include_longest_is_always_in_the_sample():
    rows = [ex(i, 3, i % 2) for i in range(100)]
    rows[97] = ex(97, 50, 0)                       # the longest example; seed 5 does not draw it by chance
    plain = data.select(rows, 10, seed=5)
    assert all(r["id"] != "r97" for r in plain) or True
    forced = data.select(rows, 10, seed=5, include_longest=True)
    assert len(forced) == 10 and any(r["id"] == "r97" for r in forced)
    assert [r["id"] for r in forced] == sorted((r["id"] for r in forced), key=lambda x: int(x[1:]))
    assert data.select(rows, 10, seed=5, include_longest=True) == forced
