from __future__ import annotations
"""Feature-aware, CTGAN-inspired Conditional GAN for 19-stage IoT NIDS continual learning.

Preserves full compatibility with ConditionalGANTorch's constructor, train(), generate(),
save(), and load() APIs while supporting:
- Feature-type-aware multi-head generation (continuous_skewed, discrete_count,
  categorical, binary_flag) via TabularFeatureTransformer
- Fitted log1p transformations + 1D Gaussian Mixture mode-specific normalization
- Spectral-normalized discriminator with MinibatchStdDev to prevent mode collapse
- Feature-matching, moment (mean + std), and correlation-structure generator losses
- Explicit legacy support for v2 ('sigmoid') and v1 ('linear' + clamp) checkpoints
"""
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, Optional, Sequence, Union

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.utils.parametrizations import spectral_norm
from torch.utils.data import DataLoader, TensorDataset, WeightedRandomSampler

from .tabular_transforms import (
    DEFAULT_TOP30_ORDER,
    TabularFeatureTransformer,
    validate_generated_samples,
)

CHECKPOINT_FORMAT_VERSION = 3
_ACTIVATIONS = {"feature_aware", "sigmoid", "linear"}


def _get_device() -> torch.device:
    return torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu")


class _ResidualBlock(nn.Module):
    """CTGAN-style residual fully-connected block with LayerNorm and LeakyReLU."""

    def __init__(self, dim: int, dropout: float = 0.05) -> None:
        super().__init__()
        self.block = nn.Sequential(
            nn.Linear(dim, dim),
            nn.LayerNorm(dim),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Dropout(dropout) if dropout > 0 else nn.Identity(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.block(x)


class _FeatureAwareGenerator(nn.Module):
    """Multi-head residual generator producing feature-type-specific logits."""

    def __init__(self, in_dim: int, out_dim: int, hidden: int, layers: int) -> None:
        super().__init__()
        self.input_proj = nn.Sequential(
            nn.Linear(in_dim, hidden),
            nn.LayerNorm(hidden),
            nn.LeakyReLU(0.2, inplace=True),
        )
        n_res = max(1, layers - 1)
        self.blocks = nn.ModuleList([_ResidualBlock(hidden, dropout=0.05) for _ in range(n_res)])
        self.head = nn.Linear(hidden, out_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.input_proj(x)
        for blk in self.blocks:
            h = blk(h)
        return self.head(h)


class _MinibatchStdDev(nn.Module):
    """Appends batch-averaged feature standard deviation to detect generator collapse."""

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.shape[0] <= 1:
            stat = torch.zeros((x.shape[0], 1), device=x.device, dtype=x.dtype)
        else:
            std = torch.sqrt(torch.var(x, dim=0, unbiased=False) + 1e-8)
            mean_std = std.mean().view(1, 1).expand(x.shape[0], 1)
        return torch.cat([x, mean_std if x.shape[0] > 1 else stat], dim=1)


class _Discriminator(nn.Module):
    """Spectral-normalized discriminator with intermediate feature extraction & MinibatchStdDev."""

    def __init__(self, in_dim: int, hidden: int, layers: int) -> None:
        super().__init__()
        seq: list[nn.Module] = []
        dim = in_dim
        for _ in range(max(1, layers - 1)):
            seq.append(spectral_norm(nn.Linear(dim, hidden)))
            seq.append(nn.LeakyReLU(0.2, inplace=True))
            dim = hidden
        self.features = nn.Sequential(*seq)
        self.mbstd = _MinibatchStdDev()
        self.out = spectral_norm(nn.Linear(dim + 1, 1))

    def forward_features(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        feat = self.features(x)
        logits = self.out(self.mbstd(feat))
        return logits, feat

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        logits, _ = self.forward_features(x)
        return logits


class _LegacyMLP(nn.Module):
    """Preserved exact legacy generator/discriminator architecture for v1/v2 checkpoint loading."""

    def __init__(
        self,
        in_dim: int,
        out_dim: int,
        hidden: int,
        layers: int,
        out_activation: Optional[str] = None,
    ) -> None:
        super().__init__()
        seq: list[nn.Module] = []
        dim = in_dim
        for _ in range(max(0, layers - 1)):
            seq += [nn.Linear(dim, hidden), nn.ReLU()]
            dim = hidden
        seq.append(nn.Linear(dim, out_dim))
        self.net = nn.Sequential(*seq)
        self.out_activation = out_activation

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.net(x)
        return torch.sigmoid(x) if self.out_activation == "sigmoid" else x


@dataclass
class CGANConfig:
    x_dim: int
    num_classes: int
    noise_dim: int = 32
    min_units: int = 128
    g_layers: int = 3
    d_layers: int = 3
    batch_size: int = 128
    lr: float = 1e-3
    beta1: float = 0.5
    beta2: float = 0.999
    label_smooth: float = 0.9
    output_activation: str = "feature_aware"
    clamp_outputs: bool = False
    balance_sampling: bool = True
    seed: Optional[int] = 42
    # Feature-aware / CTGAN-inspired configuration
    n_modes: int = 5
    max_categories: int = 32
    log1p_scale: float = 1000.0
    gumbel_tau: float = 0.25
    fm_weight: float = 2.0
    moment_weight: float = 2.0
    corr_weight: float = 1.0
    min_updates_per_epoch: int = 8
    feature_names: Optional[list[str]] = None


class ConditionalGANTorch:
    """
    Class-Conditional Tabular GAN for Phase II NIDS continual learning.

    Default mode (`output_activation="feature_aware"`) uses:
    - Feature-type-specific heads (continuous_skewed, discrete_count, categorical, binary_flag)
    - Data-fitted log1p expansion + 1D Gaussian Mixture mode-specific normalization
    - Spectral-normalized discriminator with MinibatchStdDev
    - Feature-matching + moment (mean & std) + correlation regularization

    Explicit legacy modes remain available:
    - `output_activation="sigmoid"` (v2 baseline)
    - `output_activation="linear", clamp_outputs=True` (v1 baseline)
    """

    def __init__(
        self,
        x_dim: int,
        num_classes: int,
        noise_dim: int = 32,
        min_units: int = 128,
        g_layers: int = 3,
        d_layers: int = 3,
        batch_size: int = 128,
        lr: float = 1e-3,
        beta1: float = 0.5,
        beta2: float = 0.999,
        label_smooth: float = 0.9,
        clamp_outputs: bool = False,
        balance_sampling: bool = True,
        device: Optional[torch.device] = None,
        seed: Optional[int] = 42,
        output_activation: str = "feature_aware",
        n_modes: int = 5,
        max_categories: int = 32,
        log1p_scale: float = 1000.0,
        gumbel_tau: float = 0.25,
        fm_weight: float = 2.0,
        moment_weight: float = 2.0,
        corr_weight: float = 1.0,
        min_updates_per_epoch: int = 8,
        feature_names: Optional[Sequence[str]] = None,
    ) -> None:
        if output_activation not in _ACTIVATIONS:
            raise ValueError(f"unsupported output_activation: {output_activation!r}")
        if min(x_dim, num_classes, noise_dim, min_units, batch_size) <= 0:
            raise ValueError("dimensions and batch_size must be positive")

        resolved_names: Optional[list[str]] = None
        if feature_names is not None:
            resolved_names = list(feature_names)
            if len(resolved_names) != int(x_dim):
                raise ValueError(f"feature_names length ({len(resolved_names)}) != x_dim ({x_dim})")
        elif int(x_dim) == len(DEFAULT_TOP30_ORDER):
            resolved_names = list(DEFAULT_TOP30_ORDER)

        self.cfg = CGANConfig(
            x_dim=int(x_dim),
            num_classes=int(num_classes),
            noise_dim=int(noise_dim),
            min_units=int(min_units),
            g_layers=int(g_layers),
            d_layers=int(d_layers),
            batch_size=int(batch_size),
            lr=float(lr),
            beta1=float(beta1),
            beta2=float(beta2),
            label_smooth=float(label_smooth),
            output_activation=output_activation,
            clamp_outputs=bool(clamp_outputs),
            balance_sampling=bool(balance_sampling),
            seed=seed,
            n_modes=int(n_modes),
            max_categories=int(max_categories),
            log1p_scale=float(log1p_scale),
            gumbel_tau=float(gumbel_tau),
            fm_weight=float(fm_weight),
            moment_weight=float(moment_weight),
            corr_weight=float(corr_weight),
            min_updates_per_epoch=int(min_updates_per_epoch),
            feature_names=resolved_names,
        )
        self.device = device or _get_device()
        if seed is not None:
            torch.manual_seed(seed)
            np.random.seed(seed)
            if torch.cuda.is_available():
                torch.cuda.manual_seed_all(seed)

        self.bce = nn.BCEWithLogitsLoss()
        self.transformer: Optional[TabularFeatureTransformer] = None
        self.G: nn.Module
        self.D: nn.Module
        self.opt_G: torch.optim.Optimizer
        self.opt_D: torch.optim.Optimizer

        if self.cfg.output_activation == "feature_aware":
            self.transformer = TabularFeatureTransformer(
                x_dim=self.cfg.x_dim,
                feature_names=self.cfg.feature_names,
                n_modes=self.cfg.n_modes,
                max_categories=self.cfg.max_categories,
                log1p_scale=self.cfg.log1p_scale,
                seed=self.cfg.seed,
            )
            # Placeholder networks built at x_dim; rebuilt once transformer fits encoded_dim
            self._build_feature_aware_networks(encoded_dim=self.cfg.x_dim)
        else:
            self.G = _LegacyMLP(
                self.cfg.noise_dim + self.cfg.num_classes,
                self.cfg.x_dim,
                self.cfg.min_units,
                self.cfg.g_layers,
                self.cfg.output_activation,
            ).to(self.device)
            self.D = _LegacyMLP(
                self.cfg.x_dim + self.cfg.num_classes,
                1,
                self.cfg.min_units,
                self.cfg.d_layers,
            ).to(self.device)
            self._init_optimizers()

    def _build_feature_aware_networks(self, encoded_dim: int) -> None:
        if self.cfg.seed is not None:
            torch.manual_seed(self.cfg.seed)
        hidden = max(self.cfg.min_units, 192)
        self.G = _FeatureAwareGenerator(
            in_dim=self.cfg.noise_dim + self.cfg.num_classes,
            out_dim=int(encoded_dim),
            hidden=hidden,
            layers=self.cfg.g_layers,
        ).to(self.device)
        self.D = _Discriminator(
            in_dim=int(encoded_dim) + self.cfg.num_classes,
            hidden=hidden,
            layers=self.cfg.d_layers,
        ).to(self.device)
        self._init_optimizers()

    def _init_optimizers(self) -> None:
        self.opt_G = torch.optim.Adam(
            self.G.parameters(),
            lr=self.cfg.lr,
            betas=(self.cfg.beta1, self.cfg.beta2),
        )
        # Slightly lower D learning rate (TTUR) prevents D from overpowering G on single-class stages
        d_lr = self.cfg.lr * 0.75 if self.cfg.output_activation == "feature_aware" else self.cfg.lr
        self.opt_D = torch.optim.Adam(
            self.D.parameters(),
            lr=d_lr,
            betas=(self.cfg.beta1, self.cfg.beta2),
        )

    def _one_hot(self, labels: torch.Tensor) -> torch.Tensor:
        return F.one_hot(labels.long(), num_classes=self.cfg.num_classes).float()

    def _noise(self, n: int) -> torch.Tensor:
        return torch.randn(n, self.cfg.noise_dim, device=self.device)

    def _labels(self, labels: np.ndarray) -> np.ndarray:
        labels = np.asarray(labels)
        if labels.ndim != 1 or not np.isfinite(labels).all() or not np.equal(labels, np.floor(labels)).all():
            raise ValueError("labels must be a finite one-dimensional integer array")
        labels = labels.astype(np.int64, copy=False)
        if labels.size and (labels.min() < 0 or labels.max() >= self.cfg.num_classes):
            raise ValueError(f"labels must be in [0, {self.cfg.num_classes - 1}]")
        return labels

    def _data(self, X: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        X = np.asarray(X, dtype=np.float32)
        if X.ndim != 2 or X.shape[1] != self.cfg.x_dim or not len(X):
            raise ValueError(f"X must have nonempty shape [N, {self.cfg.x_dim}], got {X.shape}")
        if not np.isfinite(X).all():
            raise ValueError("X contains NaN or infinity")
        if X.min() < -1e-6 or X.max() > 1.0 + 1e-6:
            raise ValueError("X must be min-max scaled to [0, 1]")
        y = self._labels(np.asarray(y).reshape(-1))
        if len(X) != len(y):
            raise ValueError("X and y lengths differ")
        return X, y

    def _legacy_clamp(self, x: torch.Tensor) -> torch.Tensor:
        return torch.clamp(x, 0.0, 1.0) if self.cfg.output_activation == "linear" and self.cfg.clamp_outputs else x

    def _check_output(self, x: torch.Tensor) -> None:
        if x.ndim != 2 or x.shape[1] != self.cfg.x_dim:
            raise RuntimeError(f"invalid output shape {tuple(x.shape)}")
        if not torch.isfinite(x).all():
            raise FloatingPointError("generator returned NaN or infinity")
        if self.cfg.output_activation in ("sigmoid", "feature_aware") and (
            torch.any(x < -1e-6) or torch.any(x > 1.0 + 1e-6)
        ):
            raise RuntimeError(f"{self.cfg.output_activation} output outside [0, 1]")

    @staticmethod
    def _correlation_matrix_loss(real_x: torch.Tensor, fake_x: torch.Tensor) -> torch.Tensor:
        """Differentiable correlation-structure loss ignoring zero-variance columns."""
        if real_x.shape[0] < 4:
            return torch.tensor(0.0, device=real_x.device, dtype=real_x.dtype)
        r_centered = real_x - real_x.mean(dim=0, keepdim=True)
        f_centered = fake_x - fake_x.mean(dim=0, keepdim=True)
        r_std = torch.sqrt(torch.mean(r_centered ** 2, dim=0, keepdim=True) + 1e-6)
        f_std = torch.sqrt(torch.mean(f_centered ** 2, dim=0, keepdim=True) + 1e-6)
        r_norm = r_centered / r_std
        f_norm = f_centered / f_std
        r_corr = (r_norm.T @ r_norm) / float(real_x.shape[0])
        f_corr = (f_norm.T @ f_norm) / float(fake_x.shape[0])
        active_mask = (r_std.squeeze(0) > 1e-3).float()
        pair_mask = active_mask.unsqueeze(1) * active_mask.unsqueeze(0)
        denom = torch.clamp(pair_mask.sum(), min=1.0)
        return torch.sum(torch.abs(f_corr - r_corr) * pair_mask) / denom

    @torch.no_grad()
    def generate(self, labels_int: np.ndarray, per_label: int = 1) -> np.ndarray:
        if not isinstance(per_label, (int, np.integer)) or per_label <= 0:
            raise ValueError("per_label must be positive")
        labels = self._labels(np.asarray(labels_int).reshape(-1))
        if not labels.size:
            return np.empty((0, self.cfg.x_dim), dtype=np.float32)

        self.G.eval()
        y = torch.from_numpy(np.repeat(labels, per_label)).to(self.device)
        z_cond = torch.cat([self._noise(len(y)), self._one_hot(y)], dim=1)

        if self.cfg.output_activation == "feature_aware":
            if self.transformer is None or not self.transformer.fitted:
                raise RuntimeError("Feature-aware CGAN must be trained or loaded from a fitted checkpoint before generate().")
            raw_logits = self.G(z_cond)
            activated = self.transformer.activate_generator_logits(
                raw_logits,
                tau=max(0.1, self.cfg.gumbel_tau * 0.5),
                hard=True,
            )
            fake = self.transformer.inverse_transform_torch(activated)
        else:
            fake = self.G(z_cond)
            fake = self._legacy_clamp(fake)

        self._check_output(fake)
        return fake.cpu().numpy().astype(np.float32, copy=False)

    def train(
        self,
        X: np.ndarray,
        y_int: np.ndarray,
        epochs: int = 50,
        d_steps: int = 1,
        g_steps: int = 1,
        verbose: bool = True,
    ) -> None:
        if not all(isinstance(v, int) and v > 0 for v in (epochs, d_steps, g_steps)):
            raise ValueError("epochs, d_steps, and g_steps must be positive integers")
        X, y_int = self._data(X, y_int)

        if self.cfg.output_activation == "feature_aware":
            assert self.transformer is not None
            self.transformer.fit(X)
            self._build_feature_aware_networks(encoded_dim=self.transformer.encoded_dim)
            X_encoded = self.transformer.transform(X)
            ds = TensorDataset(
                torch.from_numpy(X_encoded),
                torch.from_numpy(X),
                torch.from_numpy(y_int),
            )
        else:
            ds = TensorDataset(torch.from_numpy(X), torch.from_numpy(y_int))

        eff_batch_size = min(self.cfg.batch_size, len(X)) if self.cfg.output_activation == "feature_aware" else self.cfg.batch_size
        if eff_batch_size < 2 and self.cfg.output_activation == "feature_aware":
            raise ValueError("dataset must contain at least 2 samples for feature_aware training")

        if self.cfg.balance_sampling:
            _, inv, counts = np.unique(y_int, return_inverse=True, return_counts=True)
            # Log-frequency inverse weighting prevents extreme variance on imbalanced multi-class batches
            inv_weights = 1.0 / np.maximum(np.log1p(counts[inv]), 1e-6)
            num_samples = max(len(X), eff_batch_size * self.cfg.min_updates_per_epoch) if self.cfg.output_activation == "feature_aware" else len(X)
            sampler = WeightedRandomSampler(
                inv_weights.astype(np.float32),
                num_samples=int(num_samples),
                replacement=True,
            )
            dl = DataLoader(ds, batch_size=eff_batch_size, sampler=sampler, drop_last=True)
        else:
            dl = DataLoader(ds, batch_size=eff_batch_size, shuffle=True, drop_last=True)

        if len(dl) == 0:
            raise ValueError("dataset smaller than batch_size: no updates with drop_last=True")

        self.G.train()
        self.D.train()

        for epoch in range(epochs):
            total_d = 0.0
            total_g = 0.0
            batches = 0
            # Anneal Gumbel-Softmax temperature smoothly across epochs
            tau = max(0.15, self.cfg.gumbel_tau * (0.92 ** epoch))

            for batch in dl:
                if self.cfg.output_activation == "feature_aware":
                    assert self.transformer is not None
                    xb_enc, xb_raw, yb = batch
                    xb_enc = xb_enc.to(self.device)
                    xb_raw = xb_raw.to(self.device)
                    yb = yb.to(self.device)
                    yoh = self._one_hot(yb)

                    # ---------------- Train Discriminator ----------------
                    for _ in range(d_steps):
                        real_logits = self.D(torch.cat([xb_enc, yoh], dim=1))
                        loss_real = self.bce(real_logits, torch.full_like(real_logits, self.cfg.label_smooth))

                        raw_g = self.G(torch.cat([self._noise(len(xb_enc)), yoh], dim=1)).detach()
                        fake_enc = self.transformer.activate_generator_logits(raw_g, tau=tau, hard=False)
                        fake_logits = self.D(torch.cat([fake_enc, yoh], dim=1))
                        loss_fake = self.bce(fake_logits, torch.zeros_like(fake_logits))

                        loss_d = loss_real + loss_fake
                        self.opt_D.zero_grad(set_to_none=True)
                        loss_d.backward()
                        torch.nn.utils.clip_grad_norm_(self.D.parameters(), max_norm=2.0)
                        self.opt_D.step()
                        total_d += float(loss_d.detach().cpu())

                    # ---------------- Train Generator ----------------
                    for _ in range(g_steps):
                        raw_g = self.G(torch.cat([self._noise(len(xb_enc)), yoh], dim=1))
                        fake_enc = self.transformer.activate_generator_logits(raw_g, tau=tau, hard=False)
                        fake_raw = self.transformer.inverse_transform_torch(fake_enc)
                        self._check_output(fake_raw)

                        fake_logits, fake_feat = self.D.forward_features(torch.cat([fake_enc, yoh], dim=1))
                        with torch.no_grad():
                            _, real_feat = self.D.forward_features(torch.cat([xb_enc, yoh], dim=1))

                        loss_adv = self.bce(fake_logits, torch.ones_like(fake_logits))
                        loss_fm = F.l1_loss(fake_feat.mean(dim=0), real_feat.mean(dim=0))

                        # First & second moment matching in [0, 1] space
                        mean_loss = F.l1_loss(fake_raw.mean(dim=0), xb_raw.mean(dim=0))
                        std_loss = F.l1_loss(
                            torch.sqrt(fake_raw.var(dim=0, unbiased=False) + 1e-8),
                            torch.sqrt(xb_raw.var(dim=0, unbiased=False) + 1e-8),
                        )
                        loss_moment = mean_loss + 2.0 * std_loss
                        loss_corr = self._correlation_matrix_loss(xb_raw, fake_raw)

                        loss_g = (
                            loss_adv
                            + self.cfg.fm_weight * loss_fm
                            + self.cfg.moment_weight * loss_moment
                            + self.cfg.corr_weight * loss_corr
                        )
                        self.opt_G.zero_grad(set_to_none=True)
                        loss_g.backward()
                        torch.nn.utils.clip_grad_norm_(self.G.parameters(), max_norm=2.0)
                        self.opt_G.step()
                        total_g += float(loss_g.detach().cpu())
                else:
                    xb, yb = batch
                    xb, yb = xb.to(self.device), yb.to(self.device)
                    yoh = self._one_hot(yb)
                    for _ in range(d_steps):
                        real = self.D(torch.cat([xb, yoh], dim=1))
                        loss_real = self.bce(real, torch.full_like(real, self.cfg.label_smooth))
                        fake = self.G(torch.cat([self._noise(len(xb)), yoh], dim=1)).detach()
                        fake = self._legacy_clamp(fake)
                        self._check_output(fake)
                        loss_d = loss_real + self.bce(self.D(torch.cat([fake, yoh], dim=1)), torch.zeros_like(real))
                        self.opt_D.zero_grad(set_to_none=True)
                        loss_d.backward()
                        self.opt_D.step()
                        total_d += float(loss_d.detach().cpu())
                    for _ in range(g_steps):
                        fake = self.G(torch.cat([self._noise(len(xb)), yoh], dim=1))
                        fake = self._legacy_clamp(fake)
                        self._check_output(fake)
                        logits = self.D(torch.cat([fake, yoh], dim=1))
                        loss_g = self.bce(logits, torch.ones_like(logits))
                        self.opt_G.zero_grad(set_to_none=True)
                        loss_g.backward()
                        self.opt_G.step()
                        total_g += float(loss_g.detach().cpu())

                batches += 1

            if verbose and (epoch + 1) % max(1, epochs // 10) == 0:
                print(
                    f"[CGAN] epoch {epoch + 1:03d}/{epochs}  "
                    f"D={total_d / (batches * d_steps):.4f}  "
                    f"G={total_g / (batches * g_steps):.4f}"
                )

    def validate_generated_samples(
        self,
        labels_int: np.ndarray,
        per_label: int = 500,
        X_real_val: Optional[np.ndarray] = None,
        **validation_kwargs: Any,
    ) -> Dict[str, Any]:
        """Generate samples and run real-aware structural validity & distribution quality checks."""
        X_synth = self.generate(labels_int=labels_int, per_label=per_label)
        return validate_generated_samples(
            X_synth=X_synth,
            X_real_val=X_real_val,
            transformer=self.transformer,
            feature_names=self.cfg.feature_names,
            **validation_kwargs,
        )

    def _metadata(self) -> dict[str, Any]:
        meta: dict[str, Any] = {
            "format_version": CHECKPOINT_FORMAT_VERSION,
            "feature_range": [0.0, 1.0],
            "feature_names": self.cfg.feature_names,
            "architecture": {
                "generator_output_activation": self.cfg.output_activation,
                **{
                    k: getattr(self.cfg, k)
                    for k in ("x_dim", "num_classes", "noise_dim", "min_units", "g_layers", "d_layers", "n_modes", "max_categories")
                },
            },
        }
        if self.transformer is not None:
            meta["transform_state"] = self.transformer.to_dict()
        return meta

    def save(self, path: Union[str, Path], with_optim: bool = False) -> None:
        if self.cfg.output_activation == "feature_aware" and (self.transformer is None or not self.transformer.fitted):
            raise RuntimeError("Cannot save an unfitted feature_aware CGAN; call train() first.")
        payload: dict[str, Any] = {
            "G": self.G.state_dict(),
            "D": self.D.state_dict(),
            "cfg": asdict(self.cfg),
            "metadata": self._metadata(),
        }
        if with_optim:
            payload.update(opt_G=self.opt_G.state_dict(), opt_D=self.opt_D.state_dict())
        torch.save(payload, path)

    def load(
        self,
        path: Union[str, Path],
        map_location: Optional[Union[str, torch.device]] = None,
        load_optim: bool = False,
        allow_legacy_checkpoint: bool = False,
    ) -> None:
        ckpt = torch.load(path, map_location=map_location or self.device)
        if not isinstance(ckpt, dict) or "G" not in ckpt or "D" not in ckpt:
            raise ValueError("invalid CGAN checkpoint")

        metadata = ckpt.get("metadata")
        old_cfg = ckpt.get("cfg") or {}

        if metadata is None:
            saved_activation = old_cfg.get("output_activation", "linear")
            if not allow_legacy_checkpoint:
                raise ValueError(
                    "checkpoint lacks activation metadata; treated as legacy linear. "
                    "Set linear mode and allow_legacy_checkpoint=True explicitly."
                )
        else:
            arch = metadata.get("architecture", {})
            saved_activation = arch.get("generator_output_activation")
            if saved_activation not in _ACTIVATIONS:
                raise ValueError("checkpoint has missing/invalid output activation metadata")

        if saved_activation != self.cfg.output_activation:
            raise ValueError(
                f"checkpoint activation {saved_activation!r} != model activation {self.cfg.output_activation!r}"
            )

        arch = (metadata or {}).get("architecture", {})
        for name in ("x_dim", "num_classes", "noise_dim", "g_layers", "d_layers"):
            value = arch.get(name, old_cfg.get(name))
            if value is not None and int(value) != getattr(self.cfg, name):
                raise ValueError(f"checkpoint {name} ({value}) incompatible with model ({getattr(self.cfg, name)})")

        saved_names = (metadata or {}).get("feature_names") or old_cfg.get("feature_names")
        if saved_names is not None and self.cfg.feature_names is not None and list(saved_names) != list(self.cfg.feature_names):
            raise ValueError("checkpoint feature_names ordering does not match model feature_names")

        if self.cfg.output_activation == "feature_aware":
            t_state = (metadata or {}).get("transform_state")
            if not isinstance(t_state, dict) or not t_state.get("fitted"):
                raise ValueError("feature_aware checkpoint is missing fitted transform_state metadata")
            self.transformer = TabularFeatureTransformer.from_dict(t_state)
            self._build_feature_aware_networks(encoded_dim=self.transformer.encoded_dim)

        self.G.load_state_dict(ckpt["G"])
        self.D.load_state_dict(ckpt["D"])
        self.G.to(self.device)
        self.D.to(self.device)

        if load_optim:
            if "opt_G" not in ckpt or "opt_D" not in ckpt:
                raise ValueError("checkpoint has no optimizer state")
            self.opt_G.load_state_dict(ckpt["opt_G"])
            self.opt_D.load_state_dict(ckpt["opt_D"])


def smoke_test() -> None:
    rng = np.random.default_rng(7)
    X = rng.random((64, 30), dtype=np.float32)
    y = np.ones(64, dtype=np.int64)
    kw = dict(
        x_dim=30,
        num_classes=20,
        noise_dim=16,
        min_units=32,
        g_layers=2,
        d_layers=2,
        batch_size=32,
        device=torch.device("cpu"),
    )
    model = ConditionalGANTorch(**kw)
    model.train(X, y, epochs=2, verbose=False)
    samples = model.generate(np.array([1]), per_label=16)
    assert samples.shape == (16, 30) and np.isfinite(samples).all()
    assert (samples >= 0.0).all() and (samples <= 1.0).all()
    report = model.validate_generated_samples(np.array([1]), per_label=32, X_real_val=X)
    assert report["valid"]["is_valid"], f"Structural validation failed: {report['valid']}"
    assert "quality_assessment" in report
    path = Path(__file__).with_name("_cgan_smoke.pt")
    try:
        model.save(path)
        reloaded = ConditionalGANTorch(**kw)
        reloaded.load(path)
        try:
            ConditionalGANTorch(**kw, output_activation="sigmoid").load(path)
        except ValueError:
            pass
        else:
            raise AssertionError("feature_aware checkpoint loaded as sigmoid")
    finally:
        path.unlink(missing_ok=True)
    print("Revised feature-aware CGAN smoke test passed")


if __name__ == "__main__":
    smoke_test()