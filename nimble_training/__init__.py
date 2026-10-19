"""nimble-training: tooling around the Nimble scorer. Nimble itself is a pinned submodule."""
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
NIMBLE_ROOT = REPO_ROOT / "third_party" / "nimble"

# Nimble is not a pip package: expose it by path, never edit it.
if NIMBLE_ROOT.is_dir() and str(NIMBLE_ROOT) not in sys.path:
    sys.path.insert(0, str(NIMBLE_ROOT))
