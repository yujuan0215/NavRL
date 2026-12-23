"""Hash-pinned, strict loading of the world-model-coord-v1 GRU checkpoint.

The architecture comes from ``legacy_world_model.py``, a byte-identical copy of
world-model-coord-v1 ``source/world_model.py`` (SHA256 below). The original
``load_checkpoint`` uses ``torch.load(weights_only=False)``; this loader refuses
any file whose SHA256 differs from the pinned value and then loads with
``weights_only=True`` and ``strict=True``.
"""
import hashlib
from pathlib import Path

LEGACY_SOURCE_SHA256 = 'd5b78810a8bea983c5f238e8f6651c2cc47fef9b06bb1ea11b810eeeb823dee7'
V1_CHECKPOINT_SHA256 = 'b24dbca9f51086c3f7960191dcdb4485f19a5521a81da11f58c9e3e62c959577'


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def load_trusted(path, expected_sha256, device='cpu'):
    """Return (model, meta, digest). Raises on a missing pin or hash mismatch."""
    path = Path(path)
    if not expected_sha256:
        raise ValueError('coordination.checkpoint_sha256 is required; untrusted checkpoints are not loaded')
    if not path.is_file():
        raise FileNotFoundError(f'checkpoint not found: {path}')
    digest = sha256(path)
    if digest != expected_sha256:
        raise ValueError(f'checkpoint SHA256 {digest} does not match the pinned {expected_sha256}')
    source = Path(__file__).with_name('legacy_world_model.py')
    if sha256(source) != LEGACY_SOURCE_SHA256:
        raise RuntimeError('legacy_world_model.py differs from the world-model-coord-v1 source')

    import torch
    from .legacy_world_model import TrajectoryWorldModel

    device = torch.device(device)
    blob = torch.load(path, map_location=device, weights_only=True)
    meta = dict(blob.get('meta', {}))
    model = TrajectoryWorldModel(hidden=int(meta.get('hidden', 64)))
    model.load_state_dict(blob['state_dict'], strict=True)
    model.to(device).eval()
    return model, meta, digest
