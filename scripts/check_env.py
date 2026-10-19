"""Environment sanity check used by `make setup`."""
import importlib
import sys

import nimble_training  # noqa: F401  (puts third_party/nimble on sys.path)


def main() -> int:
    import torch

    ok = True
    print(f"torch {torch.__version__}, cuda {torch.version.cuda}")
    if not torch.cuda.is_available():
        print("FAIL: torch.cuda.is_available() is False")
        return 1
    print(f"gpu: {torch.cuda.get_device_name(0)}")
    if not torch.cuda.is_bf16_supported():
        print("FAIL: bf16 not supported")
        ok = False
    for name in ("transformers", "peft", "accelerate", "fla", "bitsandbytes", "nimble.scoring.cuda_scorer"):
        try:
            module = importlib.import_module(name)
            print(f"ok: {name} {getattr(module, '__version__', '')}")
        except Exception as exc:
            print(f"FAIL: import {name}: {exc!r}")
            ok = False
    try:
        import causal_conv1d

        print(f"ok: causal_conv1d {causal_conv1d.__version__}")
    except Exception as exc:
        print(f"NOTE: causal_conv1d unavailable ({exc!r}); transformers falls back to the slow path")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
