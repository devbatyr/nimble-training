"""Copy a converted GGUF and make its metadata match the official nimble-v3 GGUF.

Run in the converter venv (models/tools/venv-convert), which has llama.cpp's gguf-py:
  gguf_add_decision_metadata.py <converted.gguf> <official nimble-v3 blob> <output.gguf>

Copied verbatim from the official blob (read-only): the three `decision` keys (qwen35.decision.type,
tokenizer.chat_template.systemone, tokenizer.chat_templates), general.license and general.base_model.*.
Overridden to the official values: qwen35.block_count 32 (and qwen35.attention.recurrent_layers cut to 32 flags) (current llama.cpp writes 33 = +1 MTP layer that the merged checkpoint
does not contain), qwen35.context_length 32768. Removed: qwen35.nextn_predict_layers, tokenizer.ggml.normalizer.nfc (not in the
official file). Tensors and every other key come from <converted.gguf>.
"""
import sys
from pathlib import Path

import gguf
from gguf.scripts.gguf_new_metadata import MetadataDetails, copy_with_new_metadata

KEYS = ("qwen35.decision.type", "tokenizer.chat_template.systemone", "tokenizer.chat_templates", "general.license",
        "general.base_model.count", "general.base_model.0.name", "general.base_model.0.organization",
        "general.base_model.0.repo_url")
OVERRIDES = {"qwen35.block_count": 32, "qwen35.context_length": 32768}
REMOVE = ["qwen35.nextn_predict_layers", "tokenizer.ggml.normalizer.nfc"]


def main(converted, official, output):
    official_reader = gguf.GGUFReader(official, "r")
    new_metadata = {}
    for key in KEYS:
        field = official_reader.fields[key]
        val_type = field.types[0]
        sub_type = field.types[-1] if val_type == gguf.GGUFValueType.ARRAY else None
        new_metadata[key] = MetadataDetails(val_type, field.contents(), sub_type=sub_type)
    for key, value in OVERRIDES.items():
        new_metadata[key] = MetadataDetails(gguf.GGUFValueType.UINT32, value)
    reader = gguf.GGUFReader(converted, "r")
    # the converter's per-layer flag array also has the extra MTP layer: cut it to the 32 real layers
    layers = [bool(v) for v in reader.fields["qwen35.attention.recurrent_layers"].contents()][:OVERRIDES["qwen35.block_count"]]
    new_metadata["qwen35.attention.recurrent_layers"] = MetadataDetails(
        gguf.GGUFValueType.ARRAY, layers, sub_type=gguf.GGUFValueType.BOOL)
    arch = reader.fields[gguf.Keys.General.ARCHITECTURE].contents()
    writer = gguf.GGUFWriter(output, arch=arch, endianess=reader.endianess)
    alignment = reader.fields.get(gguf.Keys.General.ALIGNMENT)
    if alignment is not None:
        writer.data_alignment = alignment.contents()
    copy_with_new_metadata(reader, writer, new_metadata, REMOVE)


if __name__ == "__main__":
    main(*map(Path, sys.argv[1:4]))
