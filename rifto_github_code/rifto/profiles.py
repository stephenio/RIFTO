from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, List, Tuple

import numpy as np


@dataclass(frozen=True)
class QualityProfile:
    missing_ratio: float
    outlier_ratio: float
    periodic_strength: float
    volatility: float

    def key(self) -> Tuple[int, int, int]:
        missing_bin = 0 if self.missing_ratio < 0.05 else 1 if self.missing_ratio < 0.18 else 2
        outlier_bin = 0 if self.outlier_ratio < 0.04 else 1
        periodic_bin = 1 if self.periodic_strength > 0.24 else 0
        return (missing_bin, outlier_bin, periodic_bin)


def _nan_linear_fill(x: np.ndarray) -> np.ndarray:
    y = x.copy()
    idx = np.arange(len(y))
    good = np.where(~np.isnan(y))[0]
    if len(good) == 0:
        return np.zeros_like(y)
    if len(good) == 1:
        y[np.isnan(y)] = y[good[0]]
        return y
    y[np.isnan(y)] = np.interp(idx[np.isnan(y)], idx[good], y[good])
    return y


def compute_profile(x: np.ndarray) -> QualityProfile:
    missing_ratio = float(np.mean(np.isnan(x)))
    filled = _nan_linear_fill(x)

    median = np.median(filled)
    mad = np.median(np.abs(filled - median)) + 1e-6
    z = np.abs(filled - median) / (1.4826 * mad)
    outlier_ratio = float(np.mean(z > 3.0))

    centered = filled - filled.mean()
    spectrum = np.abs(np.fft.rfft(centered))
    spectrum[0] = 0.0
    periodic_strength = float(spectrum.max() / (spectrum.sum() + 1e-6)) if spectrum.size else 0.0

    volatility = float(np.std(np.diff(filled))) if len(filled) > 1 else 0.0
    return QualityProfile(
        missing_ratio=missing_ratio,
        outlier_ratio=outlier_ratio,
        periodic_strength=periodic_strength,
        volatility=volatility,
    )


def compute_profiles(contexts: np.ndarray) -> List[QualityProfile]:
    return [compute_profile(x) for x in contexts]


def candidate_filter_from_profile(profile: QualityProfile) -> dict:
    key = profile.key()
    missing_bin, outlier_bin, periodic_bin = key

    if missing_bin == 0:
        missing_methods = ["ffill", "none"]
    elif missing_bin == 1:
        missing_methods = ["linear", "ffill"]
    else:
        missing_methods = ["seasonal", "linear"]

    outlier_methods = ["none"] if outlier_bin == 0 else ["mad_clip", "iqr_repair"]
    smooth_methods = ["none", "ewma"] if periodic_bin == 1 and outlier_bin == 1 else ["none"]
    diff_orders = [0] if periodic_bin == 1 else [0, 1]
    norm_methods = ["none", "standard"] if outlier_bin == 0 else ["robust", "standard"]

    return {
        "missing": missing_methods,
        "outlier": outlier_methods,
        "smooth": smooth_methods,
        "diff": diff_orders,
        "norm": norm_methods,
    }
