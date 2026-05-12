"""Reserved interface for Transformer/SVTR OCR extensions.

The first project stage uses CRNN + CTC as the runnable baseline. Keep this
module as the integration point for later Transformer OCR models so training
and pipeline code can evolve without changing the public project structure.
"""

from __future__ import annotations

from torch import nn


class TransformerOCR(nn.Module):
    """Placeholder for a future Transformer/SVTR OCR model."""

    def __init__(self, *args, **kwargs) -> None:
        super().__init__()
        raise NotImplementedError("TransformerOCR is reserved for Exp-5. Use CRNN for the baseline stage.")

