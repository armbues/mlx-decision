# Copyright 2026 H2O.ai, Inc. (the H2O-Lightning authors).
#
# Ported from H2O-Lightning-4B (https://huggingface.co/h2oai/h2o-lightning-4b,
# revision d0e7a040f490c2f3596a6b3a989782f65e852ccc, tag v2.0.2), file
# calhead_head.py (to_t1, pair_feats, answer_probs, features, the Y_FR head's
# loading and its forward), under the Apache License 2.0. See
# LICENSES/h2o-lightning-Apache-2.0.txt.
#
# Modified for mlx-decision: the head's residual layers and width come from
# its manifest (the release fixes them to its model's); errors name the file;
# the linear-only head kind (L_F), which the release does not ship, is left out.
"""H2O-Lightning v2.0's calibration head (Y_FR): a per-question temperature.

An answer formed at its per-type temperature is taken back to T = 1; 16
features of it (12 of which the head reads: log top-1, top-1 minus top-2,
entropy and its normalised form, log K, yes/no and image flags, the
request's input tokens, and the re-read's gaps) and the residual stream of
four layers at the question's last prompt token (standardised and projected
on principal components) give z through a linear base (plus the mean of
tanh nets when ``ep`` > 0), clipped to [zlo, zhi]; the answer is p1^exp(z)
renormalised, its top option unchanged. Float64 numpy, as the release.
"""

import hashlib
import json
import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np

FEATURES = [
    "log_top1",
    "margin",
    "entropy",
    "norm_entropy",
    "log_K",
    "is_yesno",
    "is_image",
    "log1p_input_tokens",
    "tw_gap_top1",
    "tw_tv",
    "tw_agree",
    "has_twoway",
    "rr_gap_top1",
    "rr_tv",
    "rr_disagree",
    "has_reread",
]
FEATURE_INDEX = [0, 1, 2, 3, 4, 5, 6, 7, 12, 13, 14, 15]
POSITION = "last prompt token of the question's first engine call"


def to_t1(p: list[float], t: float) -> list[float]:
    """An answer formed at temperature ``t`` taken back to T = 1."""
    q = [max(float(x), 1e-300) ** t for x in p]
    s = sum(q)
    return [x / s for x in q]


def pair_feats(pa: list[float], pb: list[float], top: int) -> list[float]:
    """The gap at the served top-1, the total variation, top-1 agreement."""
    am = max(range(len(pa)), key=pa.__getitem__)
    bm = max(range(len(pb)), key=pb.__getitem__)
    return [
        abs(pa[top] - pb[top]),
        0.5 * sum(abs(a - b) for a, b in zip(pa, pb, strict=True)),
        float(am == bm),
    ]


def features(
    p1: list[float],
    is_yesno: bool,
    is_image: bool,
    input_tokens: int,
    t_type: float,
    reads: tuple[list[float], list[float]] | None = None,
) -> list[float]:
    """The 16 features of one answer: ``p1`` at T = 1; ``reads`` the first
    read's and the re-read's probabilities (each at ``t_type``) when the
    answer was read again."""
    k = len(p1)
    ordered = sorted(p1, reverse=True)
    entropy = -sum(x * math.log(max(x, 1e-300)) for x in p1)
    top = max(range(k), key=p1.__getitem__)
    x = [
        math.log(max(ordered[0], 1e-300)),
        ordered[0] - ordered[1],
        entropy,
        entropy / math.log(k),
        math.log(k),
        float(is_yesno),
        float(is_image),
        math.log1p(max(input_tokens, 0))
        if input_tokens is not None and input_tokens >= 0
        else -1.0,
    ]
    x += [0.0, 0.0, 1.0, 0.0]  # the two-way block: constant in the fit
    reread = [0.0, 0.0, 0.0, 0.0]
    if reads is not None:
        gaps = pair_feats(to_t1(reads[0], t_type), to_t1(reads[1], t_type), top)
        reread = [gaps[0], gaps[1], 1.0 - gaps[2], 1.0]
    return x + reread


def file_md5(path: Path) -> str:
    return hashlib.md5(path.read_bytes()).hexdigest()


@dataclass
class Head:
    """A Y_FR head: its residual capture and its weights."""

    layers: list[int]
    dim: int
    weights: dict[str, np.ndarray]
    md5: str

    @classmethod
    def read(cls, path: Path, md5: str | None = None) -> "Head":
        """The manifest at ``path`` and the weights it names, checked against
        the pinned MD5s as the release checks them."""
        found = file_md5(path)
        if md5 is not None and found != md5:
            raise ValueError(f"{path}: MD5 {found} is not the pinned {md5}")
        manifest = json.loads(path.read_text())
        if (
            manifest.get("kind") != "Y_FR"
            or manifest.get("features") != FEATURES
            or manifest.get("feature_index") != FEATURE_INDEX
        ):
            raise ValueError(f"{path}: not a Y_FR calibration head with this feature list")
        residual = manifest.get("residual") or {}
        if residual.get("position") != POSITION or list(residual.get("pooling", ["last"])) != [
            "last"
        ]:
            raise ValueError(f"{path}: the head reads its residual at {residual.get('position')!r}")
        layers = [int(x) for x in residual.get("layers") or []]
        if not layers or layers != sorted(set(layers)):
            raise ValueError(f"{path}: residual.layers must be distinct and ascending")
        weights_path = path.parent / manifest["weights"]
        if not weights_path.exists():
            raise FileNotFoundError(f"{weights_path} (the calibration head's weights) is missing")
        if file_md5(weights_path) != manifest["weights_md5"]:
            raise ValueError(f"{weights_path}: MD5 is not the manifest's {manifest['weights_md5']}")
        with np.load(weights_path, allow_pickle=False) as stored:
            weights = {name: stored[name] for name in stored.files}
        dim = int(residual["dim"])
        if weights["pca_mu"].shape != (len(layers) * dim,):
            raise ValueError(f"{weights_path}: its PCA is not for {len(layers)} x {dim} values")
        return cls(layers, dim, weights, found)

    def z(self, x16: list[float], residual: np.ndarray) -> float:
        """log(1 / T) for one answer's features and its residual (float16,
        the layers' vectors one after another)."""
        w = self.weights
        d, ep = int(w["d"]), int(w["ep"])
        zlo, zhi = float(w["zlo"]), float(w["zhi"])
        f = np.atleast_2d(np.asarray(x16, float))[:, FEATURE_INDEX]
        zs = (np.atleast_2d(residual).astype(np.float32) - w["pca_mu"].astype(np.float32)) / w[
            "pca_sd"
        ].astype(np.float32)
        pc = (zs - w["pca_mean"]) @ w["pca_comp"][:d].T
        x = np.column_stack([f, pc])
        base = np.column_stack([np.ones(len(x)), (x - w["base_mu"]) / w["base_sd"]]) @ w["base_th"]
        zb = np.clip(base, zlo, zhi)
        if ep <= 0:
            return float(zb[0])
        xs = (x - w["scale_mu"]) / w["scale_sd"]
        outs = []
        for net in range(int(w["n_nets"])):
            h = xs
            layers = int(w["n_layers"])
            for k in range(layers):
                h = h @ w[f"net{net}_W{k}"].T + w[f"net{net}_b{k}"]
                if k < layers - 1:
                    h = np.tanh(h)
            outs.append(h[:, 0])
        return float(np.clip(zb + np.mean(outs, 0), zlo, zhi)[0])

    def apply(
        self, p1: list[float], x16: list[float], residual: np.ndarray
    ) -> tuple[list[float], float]:
        """The served probabilities from ``p1`` (T = 1), and z."""
        z = self.z(x16, residual)
        beta = math.exp(z)
        q = [max(v, 1e-300) ** beta for v in p1]
        s = sum(q)
        return [v / s for v in q], z
