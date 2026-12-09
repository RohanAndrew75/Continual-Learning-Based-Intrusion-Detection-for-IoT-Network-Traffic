"""Feature-aware tabular transformations, mode-specific normalization, and quality validation."""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np
from scipy.stats import wasserstein_distance
from sklearn.mixture import GaussianMixture
import torch
import torch.nn.functional as F


# Authoritative semantic classification for NF-UQ-NIDS-v2 Top30 features (name -> spec).
# Grouped by feature type for readability; column order is defined separately by DEFAULT_TOP30_ORDER.
TOP30_FEATURE_SPECS: Dict[str, Dict[str, Any]] = {
    # 1. Continuous skewed numerical features (bytes, throughput, packet lengths, durations)
    "LONGEST_FLOW_PKT": {"type": "continuous_skewed", "log1p": True},
    "MAX_IP_PKT_LEN": {"type": "continuous_skewed", "log1p": True},
    "IN_BYTES": {"type": "continuous_skewed", "log1p": True},
    "SRC_TO_DST_AVG_THROUGHPUT": {"type": "continuous_skewed", "log1p": True},
    "SHORTEST_FLOW_PKT": {"type": "continuous_skewed", "log1p": True},
    "OUT_BYTES": {"type": "continuous_skewed", "log1p": True},
    "FLOW_DURATION_MILLISECONDS": {"type": "continuous_skewed", "log1p": True},
    "DURATION_IN": {"type": "continuous_skewed", "log1p": True},
    "DST_TO_SRC_AVG_THROUGHPUT": {"type": "continuous_skewed", "log1p": True},
    "MIN_IP_PKT_LEN": {"type": "continuous_skewed", "log1p": True},
    # 2. Discrete count / window / TTL / ID features
    "MIN_TTL": {"type": "discrete_count", "log1p": False},
    "MAX_TTL": {"type": "discrete_count", "log1p": False},
    "TCP_WIN_MAX_IN": {"type": "discrete_count", "log1p": False},
    "IN_PKTS": {"type": "discrete_count", "log1p": True},
    "NUM_PKTS_UP_TO_128_BYTES": {"type": "discrete_count", "log1p": True},
    "OUT_PKTS": {"type": "discrete_count", "log1p": True},
    "TCP_WIN_MAX_OUT": {"type": "discrete_count", "log1p": False},
    "DNS_TTL_ANSWER": {"type": "discrete_count", "log1p": True},
    "DNS_QUERY_ID": {"type": "discrete_count", "log1p": False},
    "RETRANSMITTED_IN_BYTES": {"type": "discrete_count", "log1p": True},
    # 3. Categorical / protocol / port / type features
    "L7_PROTO": {"type": "categorical", "log1p": False},
    "L4_DST_PORT": {"type": "categorical", "log1p": False},
    "L4_SRC_PORT": {"type": "categorical", "log1p": False},
    "DNS_QUERY_TYPE": {"type": "categorical", "log1p": False},
    "ICMP_TYPE": {"type": "categorical", "log1p": False},
    "ICMP_IPV4_TYPE": {"type": "categorical", "log1p": False},
    "PROTOCOL": {"type": "categorical", "log1p": False},
    # 4. Binary / bitmask TCP flag features
    "TCP_FLAGS": {"type": "binary_flag", "log1p": False},
    "SERVER_TCP_FLAGS": {"type": "binary_flag", "log1p": False},
    "CLIENT_TCP_FLAGS": {"type": "binary_flag", "log1p": False},
}

# Fallback Top30 column order used only if src/datasets/top_30_features.json is absent on disk.
_FALLBACK_TOP30_ORDER: Tuple[str, ...] = (
    "LONGEST_FLOW_PKT",
    "MAX_IP_PKT_LEN",
    "IN_BYTES",
    "SRC_TO_DST_AVG_THROUGHPUT",
    "SHORTEST_FLOW_PKT",
    "OUT_BYTES",
    "FLOW_DURATION_MILLISECONDS",
    "DURATION_IN",
    "DST_TO_SRC_AVG_THROUGHPUT",
    "MIN_IP_PKT_LEN",
    "MIN_TTL",
    "MAX_TTL",
    "TCP_WIN_MAX_IN",
    "TCP_WIN_MAX_OUT",
    "IN_PKTS",
    "NUM_PKTS_UP_TO_128_BYTES",
    "OUT_PKTS",
    "L7_PROTO",
    "L4_DST_PORT",
    "L4_SRC_PORT",
    "DNS_TTL_ANSWER",
    "TCP_FLAGS",
    "SERVER_TCP_FLAGS",
    "CLIENT_TCP_FLAGS",
    "DNS_QUERY_ID",
    "RETRANSMITTED_IN_BYTES",
    "DNS_QUERY_TYPE",
    "ICMP_TYPE",
    "ICMP_IPV4_TYPE",
    "PROTOCOL",
)


def _find_top30_json() -> Optional[Path]:
    here = Path(__file__).resolve()
    candidates = (
        here.parents[1] / "datasets" / "top_30_features.json",
        here.parents[2] / "src" / "datasets" / "top_30_features.json",
        here.parents[2] / "top_30_features.json",
        here.parent / "top_30_features.json",
    )
    for candidate in candidates:
        if candidate.is_file():
            return candidate
    return None


def _validate_top30_sequence(names: Sequence[str]) -> Tuple[str, ...]:
    ordered = tuple(str(x) for x in names)
    if len(ordered) != 30:
        raise ValueError(f"Expected 30 Top30 features, got {len(ordered)}")
    if len(set(ordered)) != 30:
        raise ValueError("Top30 feature list contains duplicate feature names")
    unknown = set(ordered) - set(TOP30_FEATURE_SPECS.keys())
    missing = set(TOP30_FEATURE_SPECS.keys()) - set(ordered)
    if unknown or missing:
        raise ValueError(f"Top30 feature set mismatch (unknown={sorted(unknown)}, missing={sorted(missing)})")
    return ordered


def _load_default_top30_order() -> Tuple[str, ...]:
    json_path = _find_top30_json()
    if json_path is not None:
        with json_path.open("r", encoding="utf-8") as fh:
            raw = json.load(fh)
        loaded = raw["feature_columns"] if isinstance(raw, dict) and "feature_columns" in raw else raw
        if not isinstance(loaded, list):
            raise ValueError(f"{json_path} must contain a JSON list of 30 feature names")
        return _validate_top30_sequence(loaded)
    return _validate_top30_sequence(_FALLBACK_TOP30_ORDER)


DEFAULT_TOP30_ORDER: Tuple[str, ...] = _load_default_top30_order()


def verify_top30_feature_order(json_path: Optional[Union[str, Path]] = None) -> Dict[str, Any]:
    """Verify DEFAULT_TOP30_ORDER against src/datasets/top_30_features.json and TOP30_FEATURE_SPECS."""
    resolved_json = Path(json_path) if json_path is not None else _find_top30_json()
    if resolved_json is None or not resolved_json.is_file():
        raise FileNotFoundError("Could not locate src/datasets/top_30_features.json for verification")
    with resolved_json.open("r", encoding="utf-8") as fh:
        raw = json.load(fh)
    expected = raw["feature_columns"] if isinstance(raw, dict) and "feature_columns" in raw else raw
    expected_tuple = _validate_top30_sequence(expected)
    if DEFAULT_TOP30_ORDER != expected_tuple:
        raise AssertionError("DEFAULT_TOP30_ORDER does not match top_30_features.json ordering")
    type_lookup = {name: TOP30_FEATURE_SPECS[name]["type"] for name in DEFAULT_TOP30_ORDER}
    return {
        "json_path": str(resolved_json),
        "count": len(DEFAULT_TOP30_ORDER),
        "unique_count": len(set(DEFAULT_TOP30_ORDER)),
        "exact_match": True,
        "feature_types": type_lookup,
    }


@dataclass
class ColumnEncodingSpec:
    """Fitted encoding specification for a single feature column."""
    index: int
    name: str
    feature_type: str  # "continuous_skewed" | "discrete_count" | "categorical" | "binary_flag"
    encoding_mode: str  # "gmm" | "categorical" | "hybrid_cat_gmm" | "constant"
    slice_start: int
    slice_end: int
    use_log1p: bool = False
    log_scale: float = 1.0
    constant_value: float = 0.0
    n_modes: int = 0
    means: List[float] = field(default_factory=list)
    stds: List[float] = field(default_factory=list)
    weights: List[float] = field(default_factory=list)
    categories: List[float] = field(default_factory=list)
    cat_probs: List[float] = field(default_factory=list)
    real_min: float = 0.0
    real_max: float = 1.0
    real_std: float = 0.0

    def to_dict(self) -> Dict[str, Any]:
        return {
            "index": self.index,
            "name": self.name,
            "feature_type": self.feature_type,
            "encoding_mode": self.encoding_mode,
            "slice_start": self.slice_start,
            "slice_end": self.slice_end,
            "use_log1p": self.use_log1p,
            "log_scale": self.log_scale,
            "constant_value": self.constant_value,
            "n_modes": self.n_modes,
            "means": list(self.means),
            "stds": list(self.stds),
            "weights": list(self.weights),
            "categories": list(self.categories),
            "cat_probs": list(self.cat_probs),
            "real_min": self.real_min,
            "real_max": self.real_max,
            "real_std": self.real_std,
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "ColumnEncodingSpec":
        return cls(**data)


class TabularFeatureTransformer:
    """
    Fits feature-type-aware transformations strictly on real training data in [0, 1]
    while preserving the input column ordering across transform() and inverse_transform().
    """

    def __init__(
        self,
        x_dim: int,
        feature_names: Optional[Sequence[str]] = None,
        n_modes: int = 5,
        max_categories: int = 32,
        log1p_scale: float = 1000.0,
        seed: Optional[int] = 42,
    ) -> None:
        self.x_dim = int(x_dim)
        self.n_modes = int(max(1, n_modes))
        self.max_categories = int(max(2, max_categories))
        self.log1p_scale = float(max(1.0, log1p_scale))
        self.seed = seed

        if feature_names is not None:
            names = list(feature_names)
            if len(names) != self.x_dim:
                raise ValueError(f"feature_names length ({len(names)}) != x_dim ({self.x_dim})")
            self.feature_names = names
        elif self.x_dim == len(DEFAULT_TOP30_ORDER):
            self.feature_names = list(DEFAULT_TOP30_ORDER)
        else:
            self.feature_names = [f"feature_{i}" for i in range(self.x_dim)]

        self.column_specs: List[ColumnEncodingSpec] = []
        self.encoded_dim: int = 0
        self.fitted: bool = False

    def _resolve_feature_meta(self, col_idx: int, name: str, col_vals: np.ndarray) -> Tuple[str, bool]:
        if name in TOP30_FEATURE_SPECS:
            spec = TOP30_FEATURE_SPECS[name]
            return str(spec["type"]), bool(spec["log1p"])

        rounded = np.round(col_vals, 6)
        n_unique = int(np.unique(rounded).size)
        if n_unique <= 2:
            return "binary_flag", False
        if n_unique <= min(20, max(3, len(col_vals) // 20)):
            return "categorical", False
        skewness = float(np.mean(((col_vals - np.mean(col_vals)) / (np.std(col_vals) + 1e-8)) ** 3))
        if skewness > 2.0 and np.min(col_vals) >= 0.0:
            return "continuous_skewed", True
        return "continuous_skewed", False

    def _apply_forward_scalar_transform(self, values: np.ndarray, use_log1p: bool, scale: float) -> np.ndarray:
        clipped = np.clip(values, 0.0, 1.0).astype(np.float64)
        if not use_log1p:
            return clipped
        denom = np.log1p(scale)
        return np.log1p(scale * clipped) / denom

    def _invert_scalar_transform_torch(self, values: torch.Tensor, use_log1p: bool, scale: float) -> torch.Tensor:
        clipped = torch.clamp(values, 0.0, 1.0)
        if not use_log1p:
            return clipped
        denom = float(np.log1p(scale))
        raw = torch.expm1(clipped * denom) / float(scale)
        return torch.clamp(raw, 0.0, 1.0)

    def _fit_1d_gmm(self, values: np.ndarray, random_state: int) -> Tuple[List[float], List[float], List[float]]:
        unique_vals = np.unique(np.round(values, 6))
        k = min(self.n_modes, max(1, int(unique_vals.size)))
        if k == 1 or np.std(values) < 1e-7:
            mean_v = float(np.mean(values))
            std_v = float(max(np.std(values), 1e-4))
            return [mean_v], [std_v], [1.0]

        gmm = GaussianMixture(
            n_components=k,
            covariance_type="full",
            max_iter=100,
            n_init=1,
            reg_covar=1e-5,
            random_state=random_state,
        )
        gmm.fit(values.reshape(-1, 1))
        order = np.argsort(gmm.means_.reshape(-1))
        means = [float(gmm.means_[i, 0]) for i in order]
        stds = [float(max(np.sqrt(gmm.covariances_[i, 0, 0]), 1e-4)) for i in order]
        weights = [float(gmm.weights_[i]) for i in order]
        return means, stds, weights

    def fit(self, X: np.ndarray) -> "TabularFeatureTransformer":
        """Fit per-column transforms strictly on real training matrix X in [0, 1]."""
        X = np.asarray(X, dtype=np.float32)
        if X.ndim != 2 or X.shape[1] != self.x_dim or X.shape[0] == 0:
            raise ValueError(f"Expected non-empty 2D X with {self.x_dim} columns, got {X.shape}")

        rng_seed = 42 if self.seed is None else int(self.seed)
        specs: List[ColumnEncodingSpec] = []
        cursor = 0

        for idx in range(self.x_dim):
            name = self.feature_names[idx]
            col = X[:, idx].astype(np.float64)
            real_min = float(np.min(col))
            real_max = float(np.max(col))
            real_std = float(np.std(col))
            ftype, use_log1p = self._resolve_feature_meta(idx, name, col)

            if real_std < 1e-8 or (real_max - real_min) < 1e-8:
                const_val = float(np.mean(col))
                specs.append(
                    ColumnEncodingSpec(
                        index=idx,
                        name=name,
                        feature_type=ftype,
                        encoding_mode="constant",
                        slice_start=cursor,
                        slice_end=cursor + 1,
                        use_log1p=False,
                        log_scale=1.0,
                        constant_value=const_val,
                        real_min=real_min,
                        real_max=real_max,
                        real_std=real_std,
                    )
                )
                cursor += 1
                continue

            if ftype in ("categorical", "binary_flag"):
                rounded = np.round(col, 6)
                uniq, counts = np.unique(rounded, return_counts=True)
                order = np.argsort(-counts)
                uniq = uniq[order]
                counts = counts[order]

                if len(uniq) <= self.max_categories:
                    val_order = np.argsort(uniq)
                    cats = [float(uniq[i]) for i in val_order]
                    probs = [float(counts[i] / np.sum(counts)) for i in val_order]
                    dim = len(cats)
                    specs.append(
                        ColumnEncodingSpec(
                            index=idx,
                            name=name,
                            feature_type=ftype,
                            encoding_mode="categorical",
                            slice_start=cursor,
                            slice_end=cursor + dim,
                            categories=cats,
                            cat_probs=probs,
                            real_min=real_min,
                            real_max=real_max,
                            real_std=real_std,
                        )
                    )
                    cursor += dim
                else:
                    top_k = self.max_categories - 1
                    top_cats = sorted([float(v) for v in uniq[:top_k]])
                    cat_set = set(top_cats)
                    in_top = np.array([float(v) in cat_set for v in rounded], dtype=bool)
                    probs = [float(np.mean(rounded == c)) for c in top_cats]
                    other_prob = float(max(1e-6, 1.0 - sum(probs)))
                    probs.append(other_prob)
                    probs = [p / sum(probs) for p in probs]

                    residual_vals = col[~in_top] if np.any(~in_top) else col
                    means, stds, weights = self._fit_1d_gmm(residual_vals, random_state=rng_seed + idx)
                    n_m = len(means)
                    dim = (top_k + 1) + n_m + 1
                    specs.append(
                        ColumnEncodingSpec(
                            index=idx,
                            name=name,
                            feature_type=ftype,
                            encoding_mode="hybrid_cat_gmm",
                            slice_start=cursor,
                            slice_end=cursor + dim,
                            n_modes=n_m,
                            means=means,
                            stds=stds,
                            weights=weights,
                            categories=top_cats,
                            cat_probs=probs,
                            real_min=real_min,
                            real_max=real_max,
                            real_std=real_std,
                        )
                    )
                    cursor += dim
            else:
                transformed = self._apply_forward_scalar_transform(col, use_log1p=use_log1p, scale=self.log1p_scale)
                means, stds, weights = self._fit_1d_gmm(transformed, random_state=rng_seed + idx)
                n_m = len(means)
                dim = n_m + 1
                specs.append(
                    ColumnEncodingSpec(
                        index=idx,
                        name=name,
                        feature_type=ftype,
                        encoding_mode="gmm",
                        slice_start=cursor,
                        slice_end=cursor + dim,
                        use_log1p=use_log1p,
                        log_scale=self.log1p_scale if use_log1p else 1.0,
                        n_modes=n_m,
                        means=means,
                        stds=stds,
                        weights=weights,
                        real_min=real_min,
                        real_max=real_max,
                        real_std=real_std,
                    )
                )
                cursor += dim

        self.column_specs = specs
        self.encoded_dim = cursor
        self.fitted = True
        return self

    def transform(self, X: np.ndarray) -> np.ndarray:
        """Encode real training samples X into the multi-head target representation."""
        if not self.fitted:
            raise RuntimeError("TabularFeatureTransformer must be fitted before transform().")
        X = np.asarray(X, dtype=np.float32)
        if X.ndim != 2 or X.shape[1] != self.x_dim:
            raise ValueError(f"Expected 2D X with {self.x_dim} columns, got {X.shape}")
        n = X.shape[0]
        out = np.zeros((n, self.encoded_dim), dtype=np.float32)
        rng = np.random.default_rng(self.seed)

        for spec in self.column_specs:
            col = X[:, spec.index].astype(np.float64)
            s, e = spec.slice_start, spec.slice_end

            if spec.encoding_mode == "constant":
                out[:, s:e] = 0.0

            elif spec.encoding_mode == "categorical":
                cats = np.asarray(spec.categories, dtype=np.float64)
                diffs = np.abs(col[:, None] - cats[None, :])
                nearest = np.argmin(diffs, axis=1)
                out[np.arange(n), s + nearest] = 1.0

            elif spec.encoding_mode == "hybrid_cat_gmm":
                top_cats = np.asarray(spec.categories, dtype=np.float64)
                k = len(top_cats)
                diffs = np.abs(col[:, None] - top_cats[None, :])
                min_dist = np.min(diffs, axis=1)
                nearest = np.argmin(diffs, axis=1)
                is_top = min_dist <= 1e-5
                cat_idx = np.where(is_top, nearest, k)
                out[np.arange(n), s + cat_idx] = 1.0

                means = np.asarray(spec.means, dtype=np.float64)
                stds = np.asarray(spec.stds, dtype=np.float64)
                weights = np.asarray(spec.weights, dtype=np.float64)
                m_idx, alpha = self._encode_gmm_values(col, means, stds, weights, rng)
                mode_offset = s + (k + 1)
                out[np.arange(n), mode_offset + m_idx] = 1.0
                out[:, e - 1] = alpha.astype(np.float32)

            elif spec.encoding_mode == "gmm":
                transformed = self._apply_forward_scalar_transform(col, spec.use_log1p, spec.log_scale)
                means = np.asarray(spec.means, dtype=np.float64)
                stds = np.asarray(spec.stds, dtype=np.float64)
                weights = np.asarray(spec.weights, dtype=np.float64)
                m_idx, alpha = self._encode_gmm_values(transformed, means, stds, weights, rng)
                out[np.arange(n), s + m_idx] = 1.0
                out[:, e - 1] = alpha.astype(np.float32)

        return out

    @staticmethod
    def _encode_gmm_values(
        vals: np.ndarray,
        means: np.ndarray,
        stds: np.ndarray,
        weights: np.ndarray,
        rng: np.random.Generator,
    ) -> Tuple[np.ndarray, np.ndarray]:
        z = (vals[:, None] - means[None, :]) / stds[None, :]
        log_prob = -0.5 * (z ** 2) - np.log(stds[None, :]) + np.log(np.maximum(weights[None, :], 1e-12))
        log_prob -= np.max(log_prob, axis=1, keepdims=True)
        probs = np.exp(log_prob)
        probs /= np.sum(probs, axis=1, keepdims=True)

        cum_probs = np.cumsum(probs, axis=1)
        u = rng.random((len(vals), 1))
        mode_idx = np.argmax(u <= cum_probs, axis=1)

        chosen_mean = means[mode_idx]
        chosen_std = stds[mode_idx]
        alpha = np.clip((vals - chosen_mean) / (4.0 * chosen_std), -0.99, 0.99)
        return mode_idx, alpha

    def activate_generator_logits(
        self,
        raw_logits: torch.Tensor,
        tau: float = 0.2,
        hard: bool = False,
    ) -> torch.Tensor:
        if not self.fitted:
            raise RuntimeError("TabularFeatureTransformer must be fitted before activation.")
        parts: List[torch.Tensor] = []
        for spec in self.column_specs:
            s, e = spec.slice_start, spec.slice_end
            sl = raw_logits[:, s:e]

            if spec.encoding_mode == "constant":
                parts.append(torch.zeros_like(sl))

            elif spec.encoding_mode == "categorical":
                parts.append(F.gumbel_softmax(sl, tau=tau, hard=hard, dim=-1))

            elif spec.encoding_mode == "hybrid_cat_gmm":
                k_plus_1 = len(spec.categories) + 1
                cat_probs = F.gumbel_softmax(sl[:, :k_plus_1], tau=tau, hard=hard, dim=-1)
                mode_probs = F.gumbel_softmax(sl[:, k_plus_1 : k_plus_1 + spec.n_modes], tau=tau, hard=hard, dim=-1)
                alpha = torch.tanh(sl[:, -1:])
                parts.append(torch.cat([cat_probs, mode_probs, alpha], dim=-1))

            elif spec.encoding_mode == "gmm":
                mode_probs = F.gumbel_softmax(sl[:, : spec.n_modes], tau=tau, hard=hard, dim=-1)
                alpha = torch.tanh(sl[:, -1:])
                parts.append(torch.cat([mode_probs, alpha], dim=-1))

        return torch.cat(parts, dim=-1)

    def inverse_transform_torch(self, activated: torch.Tensor) -> torch.Tensor:
        """Differentiable decoding back to [0, 1] preserving exact original column order."""
        if not self.fitted:
            raise RuntimeError("TabularFeatureTransformer must be fitted before inverse_transform_torch().")
        device = activated.device
        dtype = activated.dtype
        cols: List[torch.Tensor] = [torch.empty(0)] * self.x_dim

        for spec in self.column_specs:
            s, e = spec.slice_start, spec.slice_end
            sl = activated[:, s:e]

            if spec.encoding_mode == "constant":
                col_t = torch.full((activated.shape[0], 1), float(spec.constant_value), device=device, dtype=dtype)

            elif spec.encoding_mode == "categorical":
                cats_t = torch.tensor(spec.categories, device=device, dtype=dtype).unsqueeze(0)
                val = torch.sum(sl * cats_t, dim=-1, keepdim=True)
                col_t = torch.clamp(val, 0.0, 1.0)

            elif spec.encoding_mode == "hybrid_cat_gmm":
                k = len(spec.categories)
                cat_probs = sl[:, : k + 1]
                mode_probs = sl[:, k + 1 : k + 1 + spec.n_modes]
                alpha = sl[:, -1:]

                means_t = torch.tensor(spec.means, device=device, dtype=dtype).unsqueeze(0)
                stds_t = torch.tensor(spec.stds, device=device, dtype=dtype).unsqueeze(0)
                cont_val = torch.sum(mode_probs * (means_t + 4.0 * stds_t * alpha), dim=-1, keepdim=True)
                cont_val = torch.clamp(cont_val, 0.0, 1.0)

                cats_t = torch.tensor(spec.categories, device=device, dtype=dtype).unsqueeze(0)
                top_val = torch.sum(cat_probs[:, :k] * cats_t, dim=-1, keepdim=True)
                other_weight = cat_probs[:, k : k + 1]
                val = top_val + other_weight * cont_val
                col_t = torch.clamp(val, 0.0, 1.0)

            elif spec.encoding_mode == "gmm":
                mode_probs = sl[:, : spec.n_modes]
                alpha = sl[:, -1:]
                means_t = torch.tensor(spec.means, device=device, dtype=dtype).unsqueeze(0)
                stds_t = torch.tensor(spec.stds, device=device, dtype=dtype).unsqueeze(0)
                trans_val = torch.sum(mode_probs * (means_t + 4.0 * stds_t * alpha), dim=-1, keepdim=True)
                col_t = self._invert_scalar_transform_torch(trans_val, spec.use_log1p, spec.log_scale)

            else:
                raise ValueError(f"Unsupported encoding_mode: {spec.encoding_mode}")

            cols[spec.index] = col_t

        return torch.cat(cols, dim=-1)

    @torch.no_grad()
    def inverse_transform(self, encoded: np.ndarray) -> np.ndarray:
        """NumPy wrapper around inverse_transform_torch() preserving original column order."""
        tensor_in = torch.from_numpy(np.asarray(encoded, dtype=np.float32))
        decoded = self.inverse_transform_torch(tensor_in)
        return decoded.cpu().numpy().astype(np.float32, copy=False)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "x_dim": self.x_dim,
            "feature_names": list(self.feature_names),
            "n_modes": self.n_modes,
            "max_categories": self.max_categories,
            "log1p_scale": self.log1p_scale,
            "seed": self.seed,
            "encoded_dim": self.encoded_dim,
            "fitted": self.fitted,
            "column_specs": [s.to_dict() for s in self.column_specs],
        }

    @classmethod
    def from_dict(cls, payload: Dict[str, Any]) -> "TabularFeatureTransformer":
        obj = cls(
            x_dim=int(payload["x_dim"]),
            feature_names=payload.get("feature_names"),
            n_modes=int(payload.get("n_modes", 5)),
            max_categories=int(payload.get("max_categories", 32)),
            log1p_scale=float(payload.get("log1p_scale", 1000.0)),
            seed=payload.get("seed", 42),
        )
        obj.encoded_dim = int(payload.get("encoded_dim", 0))
        obj.fitted = bool(payload.get("fitted", False))
        obj.column_specs = [ColumnEncodingSpec.from_dict(d) for d in payload.get("column_specs", [])]
        return obj


def safe_pearson_correlation(X: np.ndarray, eps: float = 1e-12) -> Tuple[np.ndarray, List[int]]:
    """
    Compute Pearson correlation matrix without RuntimeWarning on zero-variance columns.

    Undefined correlations (involving any zero-variance or non-finite feature) are
    preserved as np.nan rather than replaced with 0.0.
    """
    X = np.asarray(X, dtype=np.float64)
    if X.ndim != 2:
        raise ValueError(f"Expected 2D array for correlation, got shape {X.shape}")
    n_features = X.shape[1]
    corr = np.full((n_features, n_features), np.nan, dtype=np.float64)
    if n_features == 0:
        return corr, []
    if X.shape[0] < 2:
        return corr, list(range(n_features))

    finite_cols = np.all(np.isfinite(X), axis=0)
    stds = np.zeros(n_features, dtype=np.float64)
    for i in range(n_features):
        if finite_cols[i]:
            stds[i] = float(np.std(X[:, i]))

    zero_var_indices = [
        int(i) for i in range(n_features)
        if (not finite_cols[i]) or (not np.isfinite(stds[i])) or (stds[i] <= eps)
    ]
    zero_var_set = set(zero_var_indices)
    active = [int(i) for i in range(n_features) if i not in zero_var_set]

    if len(active) >= 2:
        sub = X[:, active]
        sub_corr = np.corrcoef(sub, rowvar=False)
        sub_corr = np.clip(sub_corr, -1.0, 1.0)
        for ii, orig_i in enumerate(active):
            for jj, orig_j in enumerate(active):
                corr[orig_i, orig_j] = sub_corr[ii, jj]
    elif len(active) == 1:
        corr[active[0], active[0]] = 1.0

    return corr, zero_var_indices


@dataclass
class ValidationThresholds:
    """Configurable thresholds for separating structural validity from distribution quality."""
    range_eps: float = 1e-6
    discrete_tol: float = 1e-4
    low_variance_eps: float = 1e-4
    min_std_ratio: Optional[float] = 0.25
    max_std_ratio: Optional[float] = 4.0
    max_wasserstein_1: Optional[float] = 0.25
    max_correlation_mae: Optional[float] = 0.35
    max_duplicate_rate: Optional[float] = 0.50


def validate_generated_samples(
    X_synth: np.ndarray,
    X_real_val: Optional[np.ndarray] = None,
    transformer: Optional[TabularFeatureTransformer] = None,
    feature_names: Optional[Sequence[str]] = None,
    thresholds: Optional[ValidationThresholds] = None,
    **threshold_overrides: Any,
) -> Dict[str, Any]:
    """
    Validate generated synthetic samples with strict separation between:
      1. `valid`: structural validity (finite values, permitted [0, 1] bounds, and valid
         categorical/flag codebook representations).
      2. `quality_assessment`: statistical fidelity against held-out real validation data
         (std ratios, Wasserstein-1 distance, feature diversity, and correlation similarity),
         accounting for naturally constant/low-variance real features.
    """
    cfg = ValidationThresholds(**asdict(thresholds)) if thresholds is not None else ValidationThresholds()
    for key, value in threshold_overrides.items():
        if key == "eps":
            cfg.range_eps = float(value)
        elif hasattr(cfg, key):
            setattr(cfg, key, value)
        else:
            raise TypeError(f"Unknown validation threshold argument: {key!r}")

    X_synth = np.asarray(X_synth, dtype=np.float32)
    if X_synth.ndim != 2:
        raise ValueError(f"Expected 2D X_synth, got shape {X_synth.shape}")
    n_samples, n_features = X_synth.shape
    names = (
        list(feature_names)
        if feature_names is not None
        else (transformer.feature_names if transformer is not None else [f"feature_{i}" for i in range(n_features)])
    )
    if len(names) != n_features:
        raise ValueError(f"feature_names length ({len(names)}) != X_synth columns ({n_features})")

    if X_real_val is not None:
        X_real_val = np.asarray(X_real_val, dtype=np.float32)
        if X_real_val.ndim != 2 or X_real_val.shape[1] != n_features:
            raise ValueError(f"Expected X_real_val with {n_features} columns, got {X_real_val.shape}")

    # ---------------- 1. Structural Validity ----------------
    has_non_finite = bool(not np.all(np.isfinite(X_synth)))
    out_of_bounds_count = (
        int(np.sum((X_synth < -cfg.range_eps) | (X_synth > 1.0 + cfg.range_eps)))
        if not has_non_finite
        else -1
    )

    invalid_categorical_features: List[str] = []
    invalid_flag_features: List[str] = []
    invalid_discrete_rates: Dict[str, float] = {}

    for i in range(n_features):
        fname = names[i]
        spec = transformer.column_specs[i] if (transformer is not None and transformer.fitted) else None
        ftype = spec.feature_type if spec is not None else "unknown"
        invalid_rate = 0.0

        if spec is not None and spec.encoding_mode == "categorical" and spec.categories:
            if has_non_finite and not np.all(np.isfinite(X_synth[:, i])):
                invalid_rate = 1.0
            else:
                cats = np.asarray(spec.categories, dtype=np.float32)
                min_dist = np.min(np.abs(X_synth[:, i][:, None] - cats[None, :]), axis=1)
                invalid_rate = float(np.mean(min_dist > cfg.discrete_tol))
            if invalid_rate > 0.0:
                if ftype == "binary_flag":
                    invalid_flag_features.append(fname)
                else:
                    invalid_categorical_features.append(fname)
        invalid_discrete_rates[fname] = invalid_rate

    is_structurally_valid = (
        (n_samples > 0)
        and (not has_non_finite)
        and (out_of_bounds_count == 0)
        and (len(invalid_categorical_features) == 0)
        and (len(invalid_flag_features) == 0)
    )

    valid_block: Dict[str, Any] = {
        "is_valid": bool(is_structurally_valid),
        "finite_values": bool(not has_non_finite),
        "in_permitted_range": bool(out_of_bounds_count == 0),
        "out_of_range_count": int(out_of_bounds_count),
        "valid_categorical_representations": bool(len(invalid_categorical_features) == 0),
        "valid_flag_representations": bool(len(invalid_flag_features) == 0),
        "invalid_categorical_features": invalid_categorical_features,
        "invalid_flag_features": invalid_flag_features,
        "permitted_range": [0.0, 1.0],
    }

    # ---------------- 2. Distribution Quality Assessment ----------------
    unique_rows = int(np.unique(np.round(X_synth, 6), axis=0).shape[0]) if n_samples > 0 and not has_non_finite else 0
    duplicate_rate = float(1.0 - (unique_rows / max(1, n_samples)))

    synth_stds = np.std(X_synth, axis=0) if not has_non_finite else np.full(n_features, np.nan)
    real_stds = np.std(X_real_val, axis=0) if X_real_val is not None else None

    collapsed_features: List[str] = []
    naturally_low_variance_features: List[str] = []
    low_std_ratio_features: List[str] = []
    high_std_ratio_features: List[str] = []
    high_wasserstein_features: List[str] = []
    per_feature_report: List[Dict[str, Any]] = []

    for i in range(n_features):
        fname = names[i]
        s_std = float(synth_stds[i])
        r_std = float(real_stds[i]) if real_stds is not None else None
        spec = transformer.column_specs[i] if (transformer is not None and transformer.fitted) else None
        ftype = spec.feature_type if spec is not None else "unknown"

        is_real_low_var = (r_std is not None) and (r_std < cfg.low_variance_eps)
        is_synth_low_var = np.isfinite(s_std) and (s_std < cfg.low_variance_eps)

        std_ratio: Optional[float] = None
        if r_std is not None and np.isfinite(s_std):
            if is_real_low_var:
                naturally_low_variance_features.append(fname)
                # Naturally constant/low-variance real feature: only flag if synthetic explodes in variance
                if s_std > max(cfg.low_variance_eps * 10.0, 1e-2):
                    high_std_ratio_features.append(fname)
            else:
                std_ratio = float(s_std / r_std)
                if is_synth_low_var:
                    collapsed_features.append(fname)
                if cfg.min_std_ratio is not None and std_ratio < cfg.min_std_ratio:
                    low_std_ratio_features.append(fname)
                if cfg.max_std_ratio is not None and std_ratio > cfg.max_std_ratio:
                    high_std_ratio_features.append(fname)

        w1: Optional[float] = None
        if X_real_val is not None and not has_non_finite:
            w1 = float(wasserstein_distance(X_real_val[:, i], X_synth[:, i]))
            if cfg.max_wasserstein_1 is not None and w1 > cfg.max_wasserstein_1:
                high_wasserstein_features.append(fname)

        per_feature_report.append({
            "index": i,
            "feature": fname,
            "feature_type": ftype,
            "naturally_low_variance": bool(is_real_low_var),
            "synth_mean": float(np.mean(X_synth[:, i])) if not has_non_finite else None,
            "synth_std": s_std if np.isfinite(s_std) else None,
            "real_mean": float(np.mean(X_real_val[:, i])) if X_real_val is not None else None,
            "real_std": r_std,
            "std_ratio": std_ratio,
            "wasserstein_1": w1,
            "invalid_discrete_rate": invalid_discrete_rates[fname],
        })

    corr_synth, zero_var_synth = safe_pearson_correlation(X_synth)
    corr_mae: Optional[float] = None
    corr_sim_score: Optional[float] = None
    valid_corr_pairs = 0
    excluded_corr_pairs = 0
    zero_var_real: List[int] = []

    if X_real_val is not None and X_real_val.shape[0] >= 2 and n_features >= 2:
        corr_real, zero_var_real = safe_pearson_correlation(X_real_val)
        upper_mask = np.triu(np.ones((n_features, n_features), dtype=bool), k=1)
        diff = np.abs(corr_synth - corr_real)[upper_mask]
        finite_diff = diff[np.isfinite(diff)]
        valid_corr_pairs = int(finite_diff.size)
        excluded_corr_pairs = int(diff.size - finite_diff.size)
        if finite_diff.size > 0:
            corr_mae = float(np.mean(finite_diff))
            corr_sim_score = float(np.clip(1.0 - (corr_mae / 2.0), 0.0, 1.0))

    valid_ratios = [
        r["std_ratio"] for r in per_feature_report
        if r["std_ratio"] is not None and np.isfinite(r["std_ratio"])
    ]
    valid_w1 = [
        r["wasserstein_1"] for r in per_feature_report
        if r["wasserstein_1"] is not None and np.isfinite(r["wasserstein_1"])
    ]

    mean_std_ratio = float(np.mean(valid_ratios)) if valid_ratios else None
    median_std_ratio = float(np.median(valid_ratios)) if valid_ratios else None
    mean_w1 = float(np.mean(valid_w1)) if valid_w1 else None
    median_w1 = float(np.median(valid_w1)) if valid_w1 else None
    max_w1 = float(np.max(valid_w1)) if valid_w1 else None

    failed_quality_criteria: List[str] = []
    statistically_representative: Optional[bool] = None

    if X_real_val is not None:
        if not is_structurally_valid:
            failed_quality_criteria.append("structural_validity_failed")
        if collapsed_features:
            failed_quality_criteria.append(f"collapsed_features({len(collapsed_features)})")
        if cfg.min_std_ratio is not None and mean_std_ratio is not None and mean_std_ratio < cfg.min_std_ratio:
            failed_quality_criteria.append(f"mean_std_ratio({mean_std_ratio:.4f}) < min_std_ratio({cfg.min_std_ratio})")
        if cfg.max_std_ratio is not None and mean_std_ratio is not None and mean_std_ratio > cfg.max_std_ratio:
            failed_quality_criteria.append(f"mean_std_ratio({mean_std_ratio:.4f}) > max_std_ratio({cfg.max_std_ratio})")
        if cfg.max_wasserstein_1 is not None and mean_w1 is not None and mean_w1 > cfg.max_wasserstein_1:
            failed_quality_criteria.append(f"mean_wasserstein_1({mean_w1:.4f}) > max_wasserstein_1({cfg.max_wasserstein_1})")
        if cfg.max_correlation_mae is not None and corr_mae is not None and corr_mae > cfg.max_correlation_mae:
            failed_quality_criteria.append(f"correlation_mae({corr_mae:.4f}) > max_correlation_mae({cfg.max_correlation_mae})")
        if cfg.max_duplicate_rate is not None and duplicate_rate > cfg.max_duplicate_rate:
            failed_quality_criteria.append(f"duplicate_rate({duplicate_rate:.4f}) > max_duplicate_rate({cfg.max_duplicate_rate})")

        statistically_representative = len(failed_quality_criteria) == 0

    quality_block: Dict[str, Any] = {
        "has_real_reference": bool(X_real_val is not None),
        "statistically_representative": statistically_representative,
        "failed_quality_criteria": failed_quality_criteria,
        "thresholds": asdict(cfg),
        "std_ratios": {
            "mean": mean_std_ratio,
            "median": median_std_ratio,
            "per_feature": {r["feature"]: r["std_ratio"] for r in per_feature_report},
            "low_std_ratio_features": low_std_ratio_features,
            "high_std_ratio_features": high_std_ratio_features,
        },
        "wasserstein_distance": {
            "mean": mean_w1,
            "median": median_w1,
            "max": max_w1,
            "per_feature": {r["feature"]: r["wasserstein_1"] for r in per_feature_report},
            "high_wasserstein_features": high_wasserstein_features,
        },
        "feature_diversity": {
            "n_samples": int(n_samples),
            "unique_rows": unique_rows,
            "duplicate_rate": duplicate_rate,
            "collapsed_features": collapsed_features,
            "naturally_low_variance_features": naturally_low_variance_features,
            "evaluated_variable_feature_count": int(len(valid_ratios)),
        },
        "correlation_similarity": {
            "correlation_mae": corr_mae,
            "correlation_similarity_score": corr_sim_score,
            "valid_pair_count": valid_corr_pairs,
            "excluded_pair_count": excluded_corr_pairs,
            "excluded_zero_var_features_real": [names[i] for i in zero_var_real],
            "excluded_zero_var_features_synth": [names[i] for i in zero_var_synth],
        },
    }

    return {
        "valid": valid_block,
        "quality_assessment": quality_block,
        # Backward-compatible top-level summary fields
        "passed": bool(is_structurally_valid),
        "n_samples": int(n_samples),
        "n_features": int(n_features),
        "mean_std_ratio": float(mean_std_ratio) if mean_std_ratio is not None else float("nan"),
        "median_std_ratio": float(median_std_ratio) if median_std_ratio is not None else float("nan"),
        "mean_wasserstein_1": float(mean_w1) if mean_w1 is not None else float("nan"),
        "correlation_mae": float(corr_mae) if corr_mae is not None else float("nan"),
        "collapsed_features": collapsed_features,
        "naturally_concentrated_features": naturally_low_variance_features,
        "invalid_categorical_features": invalid_categorical_features,
        "invalid_flag_features": invalid_flag_features,
        "zero_var_features_synth": [names[i] for i in zero_var_synth],
        "zero_var_features_real": [names[i] for i in zero_var_real],
        "per_feature": per_feature_report,
    }