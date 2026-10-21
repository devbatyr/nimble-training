"""4-bit (bitsandbytes NF4) candidate scorer: Qwen3.5-9B base + Nimble-v3 LoRA adapter, adapter not merged.

Mirrors `nimble.scoring.cuda_scorer.CudaCandidateScorer.score` and reuses Nimble's prompt builder,
candidate projection, code tables and result layout. The output head stays unquantized and the
candidate projection runs in FP32. Nimble's code is not modified.
"""
import hashlib
import json
import math
import time
from pathlib import Path

import torch

from nimble.scoring.cuda_scorer import candidate_projection
from nimble.scoring.parallel_schema import choice_key
from nimble.scoring.serving_schema import codes_for
from nimble_training.contract import validate_contract
from nimble_training.errors import PromptTooLong

# DeltaNet (Gated DeltaNet) projections live under `linear_attn`; kept out of 4-bit by the `skip_linear_attn` workaround.
LINEAR_ATTN_SKIP = ["linear_attn"]


def quantization_config(skip_modules=None):
    from transformers import BitsAndBytesConfig

    return BitsAndBytesConfig(
        load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_use_double_quant=True,
        bnb_4bit_compute_dtype=torch.bfloat16,
        llm_int8_skip_modules=skip_modules,
    )


def load_quantized_base(base_path, skip_modules=None, attention="sdpa"):
    """4-bit NF4 Qwen3.5 base on GPU 0 (shared by the scorer and the trainer). Returns (model, loading_info)."""
    from transformers import Qwen3_5ForConditionalGeneration

    options = dict(dtype=torch.bfloat16, attn_implementation=attention, output_loading_info=True,
                   quantization_config=quantization_config(skip_modules), device_map={"": 0})
    base, loading = Qwen3_5ForConditionalGeneration.from_pretrained(base_path, **options)
    return base, {k: v for k, v in loading.items() if v}


class QuantizedCandidateScorer:
    def __init__(self, base_path, adapter_path, model_id="bespokelabs/Bespoke-Nimble-9B-v3", revision=None,
                 max_input_tokens=8192, temperature=1.0, skip_modules=None, drop_visual=False, attention="sdpa"):
        from peft import PeftModel
        from transformers import AutoTokenizer

        if not torch.cuda.is_available():
            raise RuntimeError("This scorer requires a CUDA GPU")
        if not math.isfinite(temperature) or temperature <= 0:
            raise ValueError("temperature must be positive and finite")
        torch.backends.cuda.matmul.allow_tf32 = False  # FP32 candidate projection, as in the reference
        self.tokenizer = AutoTokenizer.from_pretrained(base_path)
        contract = json.loads((Path(adapter_path) / "schema_config.json").read_text())
        self.prepare_prompts = validate_contract(contract, self.tokenizer)

        base, self.loading_info = load_quantized_base(base_path, skip_modules, attention)
        peft_model = PeftModel.from_pretrained(base, adapter_path, is_trainable=False)
        self.model = peft_model.eval()
        inner = peft_model.base_model.model  # Qwen3_5ForConditionalGeneration
        self.backbone = inner.model
        if drop_visual:
            # Text-only scoring never calls the vision tower; accelerate cannot offload a 4-bit model to CPU
            # (bnb meta-tensor error), so free it after loading instead.
            self.backbone.visual = None
            torch.cuda.empty_cache()
        self.head_weight = inner.get_output_embeddings().weight
        if self.head_weight.dtype != torch.bfloat16:
            raise RuntimeError(f"Output head is {self.head_weight.dtype}, expected an unquantized bf16 weight")
        self.device = torch.device("cuda", 0)
        self.model_id, self.revision, self.temperature = model_id, revision, temperature
        self.max_input_tokens = max_input_tokens

    @torch.inference_mode()
    def score(self, context, schema):
        try:
            prepared = self.prepare_prompts(self.tokenizer, context, schema, self.max_input_tokens)
        except ValueError as error:
            raise PromptTooLong.from_nimble(error) or error
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        started = time.perf_counter()
        fields, output = {}, {}
        for name, choices, ids, candidates in zip(prepared.names, prepared.choices,
                                                   prepared.full_ids, prepared.candidate_ids):
            tokens = torch.tensor([ids], device=self.device)
            hidden = self.backbone(input_ids=tokens, use_cache=False).last_hidden_state[:, -1, :]
            logits = candidate_projection(hidden, self.head_weight, candidates)[0]
            if not torch.isfinite(logits).all():
                raise ValueError("Model produced non-finite candidate logits")
            probabilities = torch.softmax(logits / self.temperature, dim=-1)
            best = logits.argmax().item()
            keys = [choice_key(value) for value in choices]
            output[name] = choices[best]
            fields[name] = {
                "value": choices[best], "scores": dict(zip(keys, probabilities.tolist())),
                "logits": dict(zip(keys, logits.tolist())), "candidate_token_ids": candidates,
                "code_to_choice": dict(zip(codes_for(len(choices), self.tokenizer), choices)),
                "prompt_token_count": len(ids),
                "prompt_token_sha256": hashlib.sha256(json.dumps(ids).encode()).hexdigest(),
            }
            del hidden, logits, probabilities
        torch.cuda.synchronize()
        return {"model": self.model_id, "revision": self.revision, "backend": "cuda-bnb-nf4-peft",
                "temperature": self.temperature, "context": context, "output": output, "fields": fields,
                "metrics": {"fields": len(fields), "total_seconds": time.perf_counter() - started,
                            "cuda_peak_active_gib": torch.cuda.max_memory_allocated() / 2**30,
                            "full_vocabulary_projection": False}}
