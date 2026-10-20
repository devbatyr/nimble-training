"""Copy a GGUF and add the three `decision` keys that the official nimble-v3 GGUF carries.

Run in the converter venv (models/tools/venv-convert), which has llama.cpp's gguf-py:
  gguf_add_decision_metadata.py <converted.gguf> <official nimble-v3 blob> <output.gguf>

Keys copied verbatim from the official blob (read-only): qwen35.decision.type, tokenizer.chat_template.systemone,
tokenizer.chat_templates. Tensors and every other key come from <converted.gguf>.
"""
import sys
from pathlib import Path

import gguf
from gguf.scripts.gguf_new_metadata import MetadataDetails, copy_with_new_metadata

KEYS = ("qwen35.decision.type", "tokenizer.chat_template.systemone", "tokenizer.chat_templates")


def main(converted, official, output):
    official_reader = gguf.GGUFReader(official, "r")
    new_metadata = {}
    for key in KEYS:
        field = official_reader.fields[key]
        val_type = field.types[0]
        sub_type = field.types[-1] if val_type == gguf.GGUFValueType.ARRAY else None
        new_metadata[key] = MetadataDetails(val_type, field.contents(), sub_type=sub_type)
    reader = gguf.GGUFReader(converted, "r")
    arch = reader.fields[gguf.Keys.General.ARCHITECTURE].contents()
    writer = gguf.GGUFWriter(output, arch=arch, endianess=reader.endianess)
    alignment = reader.fields.get(gguf.Keys.General.ALIGNMENT)
    if alignment is not None:
        writer.data_alignment = alignment.contents()
    copy_with_new_metadata(reader, writer, new_metadata, [])


if __name__ == "__main__":
    main(*map(Path, sys.argv[1:4]))
