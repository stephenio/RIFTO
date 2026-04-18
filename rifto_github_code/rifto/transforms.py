from __future__ import annotations

from dataclasses import dataclass
from itertools import product
from typing import Iterable, List, Sequence

import numpy as np


def _interp_1d(y: np.ndarray, xp: np.ndarray, fp: np.ndarray) -> np.ndarray:
    if len(xp) == 0:
        return np.zeros_like(y)
    if len(xp) == 1:
        out = np.full_like(y, fp[0])
        return out
    x = np.arange(len(y))
    out = y.copy()
    missing = np.isnan(y)
    out[missing] = np.interp(x[missing], xp, fp)
    return out


class MissingFill:
    def __init__(self, method: str):
        self.method = method

    def apply(self, x: np.ndarray) -> np.ndarray:
        y = x.copy()
        if self.method == "none":
            if np.isnan(y).any():
                good = np.where(~np.isnan(y))[0]
                return _interp_1d(y, good, y[good])
            return y

        if self.method == "ffill":
            valid = np.where(~np.isnan(y))[0]
            if len(valid) == 0:
                return np.zeros_like(y)
            first = valid[0]
            y[:first] = y[first]
            for i in range(first + 1, len(y)):
                if np.isnan(y[i]):
                    y[i] = y[i - 1]
            return y

        if self.method == "linear":
            valid = np.where(~np.isnan(y))[0]
            return _interp_1d(y, valid, y[valid])

        if self.method == "seasonal":
            valid = np.where(~np.isnan(y))[0]
            base = _interp_1d(y, valid, y[valid])
            spectrum = np.abs(np.fft.rfft(base - base.mean()))
            spectrum[0] = 0.0
            peak = int(np.argmax(spectrum))
            if peak <= 0:
                return base
            period = max(2, int(round(len(base) / peak)))
            for idx in np.where(np.isnan(y))[0]:
                src = idx - period
                if src >= 0 and not np.isnan(base[src]):
                    base[idx] = base[src]
            return base

        raise ValueError(f"Unknown missing fill method: {self.method}")


class OutlierRepair:
    def __init__(self, method: str):
        self.method = method

    def apply(self, x: np.ndarray) -> np.ndarray:
        y = x.copy()
        if self.method == "none":
            return y

        median = np.median(y)
        mad = np.median(np.abs(y - median)) + 1e-6
        score = np.abs(y - median) / (1.4826 * mad)

        if self.method == "mad_clip":
            mask = score > 3.0
            y[mask] = np.clip(y[mask], median - 3.0 * mad, median + 3.0 * mad)
            return y

        if self.method == "iqr_repair":
            q1, q3 = np.quantile(y, [0.25, 0.75])
            iqr = q3 - q1 + 1e-6
            mask = (y < q1 - 1.5 * iqr) | (y > q3 + 1.5 * iqr)
            y[mask] = np.nan
            valid = np.where(~np.isnan(y))[0]
            return _interp_1d(y, valid, y[valid])

        raise ValueError(f"Unknown outlier repair method: {self.method}")


class Smoother:
    def __init__(self, method: str):
        self.method = method

    def apply(self, x: np.ndarray) -> np.ndarray:
        if self.method == "none":
            return x.copy()
        if self.method == "ewma":
            alpha = 0.2
            y = np.zeros_like(x)
            y[0] = x[0]
            for i in range(1, len(x)):
                y[i] = alpha * x[i] + (1 - alpha) * y[i - 1]
            return y
        raise ValueError(f"Unknown smoother method: {self.method}")


class Differencer:
    def __init__(self, order: int):
        self.order = order
        self.anchor = None

    def apply(self, x: np.ndarray) -> np.ndarray:
        if self.order == 0:
            self.anchor = x[-1]
            return x.copy()
        self.anchor = x[-1]
        return np.diff(x, n=self.order, prepend=x[0])

    def invert(self, y: np.ndarray) -> np.ndarray:
        if self.order == 0:
            return y
        out = np.cumsum(y, axis=0)
        out = out + self.anchor
        return out


class Normalizer:
    def __init__(self, method: str):
        self.method = method
        self.center = 0.0
        self.scale = 1.0

    def apply(self, x: np.ndarray) -> np.ndarray:
        if self.method == "none":
            self.center = 0.0
            self.scale = 1.0
            return x.copy()

        if self.method == "standard":
            self.center = float(np.mean(x))
            self.scale = float(np.std(x) + 1e-6)
            return (x - self.center) / self.scale

        if self.method == "robust":
            q1, q3 = np.quantile(x, [0.25, 0.75])
            self.center = float(np.median(x))
            self.scale = float((q3 - q1) + 1e-6)
            return (x - self.center) / self.scale

        raise ValueError(f"Unknown normalizer method: {self.method}")

    def invert(self, y: np.ndarray) -> np.ndarray:
        return y * self.scale + self.center


@dataclass(frozen=True)
class PipelineSpec:
    missing: str
    outlier: str
    smooth: str
    diff: int
    norm: str
    trim_len: int = 0
    clip_factor: float = -1.0

    def as_dict(self) -> dict:
        return {
            "missing": self.missing,
            "outlier": self.outlier,
            "smooth": self.smooth,
            "diff": self.diff,
            "norm": self.norm,
            "trim_len": self.trim_len,
            "clip_factor": self.clip_factor,
        }


class TransformPipeline:
    def __init__(self, spec: PipelineSpec):
        self.spec = spec
        self.missing = MissingFill(spec.missing)
        self.outlier = OutlierRepair(spec.outlier)
        self.smoother = Smoother(spec.smooth)
        self.diff = Differencer(spec.diff)
        self.norm = Normalizer(spec.norm)
        self.reference = None

    def transform_context(self, x: np.ndarray) -> np.ndarray:
        y = x.copy()
        if self.spec.trim_len and len(y) > self.spec.trim_len:
            y = y[-self.spec.trim_len :]
        ref = MissingFill("ffill").apply(y.copy())
        self.reference = ref
        y = self.missing.apply(y)
        y = self.outlier.apply(y)
        y = self.smoother.apply(y)
        y = self.diff.apply(y)
        y = self.norm.apply(y)
        return y.astype(np.float32)

    def invert_forecast(self, y: np.ndarray) -> np.ndarray:
        out = self.norm.invert(y)
        out = self.diff.invert(out)
        if self.spec.clip_factor is not None and self.spec.clip_factor >= 0 and self.reference is not None:
            max_v = float(np.max(self.reference))
            min_v = float(np.min(self.reference))
            rng = max_v - min_v
            high = max_v + self.spec.clip_factor * rng
            low = min_v - self.spec.clip_factor * rng
            out = np.clip(out, low, high)
        return out.astype(np.float32)


def build_candidate_pool(
    missing_methods: Sequence[str],
    outlier_methods: Sequence[str],
    smooth_methods: Sequence[str],
    diff_orders: Sequence[int],
    norm_methods: Sequence[str],
) -> List[PipelineSpec]:
    specs = []
    for missing, outlier, smooth, diff, norm in product(
        missing_methods,
        outlier_methods,
        smooth_methods,
        diff_orders,
        norm_methods,
    ):
        specs.append(
            PipelineSpec(
                missing=missing,
                outlier=outlier,
                smooth=smooth,
                diff=int(diff),
                norm=norm,
            )
        )
    return specs


def default_candidate_pool() -> List[PipelineSpec]:
    return build_candidate_pool(
        missing_methods=["none", "ffill", "linear", "seasonal"],
        outlier_methods=["none", "mad_clip", "iqr_repair"],
        smooth_methods=["none", "ewma"],
        diff_orders=[0, 1],
        norm_methods=["none", "standard", "robust"],
    )
