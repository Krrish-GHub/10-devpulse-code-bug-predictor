"""DevPulse Code Bug-Risk Neural Predictor (2-Layer MLP from Scratch).

Extracts static software complexity metrics from source code:
  - lines_of_code (normalized)
  - max_nesting_depth
  - branch_density (if/elif/for/while/try/except per 10 lines)
  - avg_line_length (normalized)
  - comment_ratio

Feeds the feature vector into a 2-layer Multi-Layer Perceptron (ReLU hidden
layer + Sigmoid output) trained via backpropagation with binary cross-entropy.
"""

from __future__ import annotations

import math
import random
import re
from typing import Dict, List, Tuple


BRANCH_RE = re.compile(r"\b(if|elif|else|for|while|except|catch|switch|case)\b")


def extract_code_metrics(source: str) -> Dict[str, float]:
    lines = [ln for ln in source.splitlines() if ln.strip()]
    n_lines = max(len(lines), 1)
    comment_lines = sum(1 for ln in lines if ln.lstrip().startswith(("#", "//", "/*", "*")))
    branches = sum(len(BRANCH_RE.findall(ln)) for ln in lines)

    max_indent = 0
    total_len = 0
    for ln in lines:
        stripped = ln.lstrip()
        indent = (len(ln) - len(stripped)) // 4
        max_indent = max(max_indent, indent)
        total_len += len(ln)

    return {
        "loc_norm": round(min(n_lines / 80.0, 1.0), 4),
        "max_nesting": round(min(max_indent / 6.0, 1.0), 4),
        "branch_density": round(min((branches / n_lines) * 2.0, 1.0), 4),
        "avg_line_len": round(min((total_len / n_lines) / 100.0, 1.0), 4),
        "comment_ratio": round(min(comment_lines / n_lines, 1.0), 4),
    }


def _sigmoid(z: float) -> float:
    return 1.0 / (1.0 + math.exp(-max(-20.0, min(20.0, z))))


class BugRiskMLP:
    """2-layer MLP (5 -> 6 ReLU -> 1 Sigmoid) trained with backpropagation."""

    def __init__(self, hidden: int = 6) -> None:
        rng = random.Random(314)
        self.in_dim = 5
        self.hidden = hidden
        self.w1 = [[rng.uniform(-0.6, 0.6) for _ in range(self.in_dim)] for _ in range(hidden)]
        self.b1 = [0.0] * hidden
        self.w2 = [rng.uniform(-0.6, 0.6) for _ in range(hidden)]
        self.b2 = 0.0
        self._train_synthetic()

    def _forward(self, x: List[float]) -> Tuple[List[float], float]:
        h = []
        for j in range(self.hidden):
            z = sum(self.w1[j][i] * x[i] for i in range(self.in_dim)) + self.b1[j]
            h.append(max(0.0, z))
        out = _sigmoid(sum(self.w2[j] * h[j] for j in range(self.hidden)) + self.b2)
        return h, out

    def _train_synthetic(self) -> None:
        rng = random.Random(99)
        data: List[Tuple[List[float], int]] = []
        for _ in range(320):
            buggy = 1 if rng.random() < 0.45 else 0
            if buggy:
                x = [
                    rng.uniform(0.45, 1.0),
                    rng.uniform(0.5, 1.0),
                    rng.uniform(0.45, 1.0),
                    rng.uniform(0.5, 1.0),
                    rng.uniform(0.0, 0.12),
                ]
            else:
                x = [
                    rng.uniform(0.05, 0.45),
                    rng.uniform(0.0, 0.38),
                    rng.uniform(0.05, 0.4),
                    rng.uniform(0.2, 0.55),
                    rng.uniform(0.15, 0.5),
                ]
            data.append((x, buggy))

        lr = 0.08
        for _ in range(60):
            rng.shuffle(data)
            for x, y in data:
                h, pred = self._forward(x)
                dz2 = pred - y
                for j in range(self.hidden):
                    dw2 = dz2 * h[j]
                    dh = dz2 * self.w2[j]
                    self.w2[j] -= lr * dw2
                    if h[j] > 0.0:
                        for i in range(self.in_dim):
                            self.w1[j][i] -= lr * dh * x[i]
                        self.b1[j] -= lr * dh
                self.b2 -= lr * dz2

    def predict(self, source: str) -> Dict[str, object]:
        metrics = extract_code_metrics(source)
        vec = [
            metrics["loc_norm"],
            metrics["max_nesting"],
            metrics["branch_density"],
            metrics["avg_line_len"],
            metrics["comment_ratio"],
        ]
        _, prob = self._forward(vec)
        risk = "HIGH" if prob >= 0.65 else "MEDIUM" if prob >= 0.35 else "LOW"
        hotspots = []
        if metrics["max_nesting"] >= 0.5:
            hotspots.append("Deeply nested control flow; extract helper functions with early returns.")
        if metrics["branch_density"] >= 0.5:
            hotspots.append("High branch density; consider lookup tables or polymorphism.")
        if metrics["comment_ratio"] < 0.08:
            hotspots.append("Low inline documentation ratio for module complexity.")
        if not hotspots:
            hotspots.append("Module complexity is clean and maintainable.")

        return {
            "bug_probability": round(prob, 4),
            "risk_level": risk,
            "metrics": metrics,
            "hotspots": hotspots,
        }
