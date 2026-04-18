from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import sys
from typing import Optional

import numpy as np
import torch


def _ensure_kairos_path() -> None:
    repo_root = Path(__file__).resolve().parents[2] / "Kairos"
    repo_str = str(repo_root)
    if repo_str not in sys.path:
        sys.path.insert(0, repo_str)


@dataclass
class KairosConfig:
    model_id: str = "mldi-lab/Kairos_10m"
    device: str = "cuda:0"
    quantile_index: int = 4
    batch_size: int = 16
    preserve_positivity: bool = False
    average_with_flipped_input: bool = True


class KairosForecaster:
    def __init__(self, config: Optional[KairosConfig] = None):
        _ensure_kairos_path()
        from tsfm.model.kairos import AutoModel

        self.config = config or KairosConfig()
        self.device = self.config.device
        self.model = AutoModel.from_pretrained(
            self.config.model_id,
            trust_remote_code=True,
        ).to(self.device)
        self.model.eval()

    @torch.inference_mode()
    def forecast(self, contexts: np.ndarray, pred_len: int) -> np.ndarray:
        if contexts.ndim != 3:
            raise ValueError(f"Expected [B, T, C], got {contexts.shape}")
        if contexts.shape[2] != 1:
            raise ValueError(f"Expected univariate input, got {contexts.shape}")

        outputs = []
        for start in range(0, len(contexts), self.config.batch_size):
            batch = contexts[start : start + self.config.batch_size, :, 0]
            tensor = torch.as_tensor(batch, dtype=torch.float32, device=self.device)
            model_out = self.model(
                past_target=tensor,
                prediction_length=pred_len,
                generation=True,
                preserve_positivity=self.config.preserve_positivity,
                average_with_flipped_input=self.config.average_with_flipped_input,
            )
            pred = model_out["prediction_outputs"]  # [B, Q, P]
            pred = pred[:, self.config.quantile_index : self.config.quantile_index + 1, :]
            pred = pred.transpose(1, 2).detach().cpu().numpy()  # [B, P, 1]
            outputs.append(pred)
        return np.concatenate(outputs, axis=0)
