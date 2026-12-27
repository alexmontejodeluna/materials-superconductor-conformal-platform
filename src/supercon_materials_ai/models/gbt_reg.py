"""Fast histogram-binned pure-NumPy Gradient Boosted Regressor."""

from __future__ import annotations

from typing import Any

import numpy as np


def _build_bins(X: np.ndarray, n_bins: int = 32) -> tuple[list[np.ndarray], np.ndarray]:
    edges: list[np.ndarray] = []
    B = np.zeros(X.shape, dtype=np.int32)
    qs = np.linspace(0.0, 100.0, n_bins + 1)[1:-1]
    for j in range(X.shape[1]):
        e = np.unique(np.percentile(X[:, j], qs))
        edges.append(e)
        B[:, j] = np.searchsorted(e, X[:, j])
    return edges, B


def _apply_bins(X: np.ndarray, edges: list[np.ndarray]) -> np.ndarray:
    B = np.zeros(X.shape, dtype=np.int32)
    for j, e in enumerate(edges):
        B[:, j] = np.searchsorted(e, X[:, j])
    return B


class HistGBTRegressor:
    def __init__(
        self,
        n_trees: int = 140,
        lr: float = 0.08,
        max_depth: int = 3,
        min_leaf: int = 20,
        lam: float = 5.0,
        n_bins: int = 32,
        clip_min: float | None = 0.0,
    ) -> None:
        self.n_trees = n_trees
        self.lr = lr
        self.max_depth = max_depth
        self.min_leaf = min_leaf
        self.lam = lam
        self.n_bins = n_bins
        self.clip_min = clip_min
        self.edges_: list[np.ndarray] = []
        self.init_: float = 0.0
        self.trees_: list[tuple[Any, ...]] = []

    def fit(self, X: np.ndarray, y: np.ndarray) -> "HistGBTRegressor":
        edges, B = _build_bins(X, self.n_bins)
        self.edges_ = edges
        self.init_ = float(y.mean())
        pred = np.full(len(y), self.init_, dtype=np.float64)
        self.trees_ = []
        n_feat = X.shape[1]
        max_bins = [len(e) + 1 for e in edges]

        def build_node(idx: np.ndarray, g: np.ndarray, depth: int) -> tuple[Any, ...]:
            val = float(-g[idx].sum() / (len(idx) + self.lam))
            if depth >= self.max_depth or len(idx) < 2 * self.min_leaf:
                return ("leaf", val)
            G_tot = float(g[idx].sum())
            H_tot = float(len(idx))
            parent = (G_tot * G_tot) / (H_tot + self.lam)
            best_gain = 1e-6
            best_split: tuple[int, int] | None = None
            for j in range(n_feat):
                nb = max_bins[j]
                if nb <= 1:
                    continue
                bj = B[idx, j]
                cnt = np.bincount(bj, minlength=nb)
                gs = np.bincount(bj, weights=g[idx], minlength=nb)
                c_l = np.cumsum(cnt)[:-1]
                c_r = H_tot - c_l
                valid = (c_l >= self.min_leaf) & (c_r >= self.min_leaf)
                if not np.any(valid):
                    continue
                g_l = np.cumsum(gs)[:-1]
                g_r = G_tot - g_l
                gains = (g_l * g_l) / (c_l + self.lam) + (g_r * g_r) / (c_r + self.lam) - parent
                gains = np.where(valid, gains, -1.0)
                k = int(np.argmax(gains))
                if gains[k] > best_gain:
                    best_gain = float(gains[k])
                    best_split = (j, k)
            if best_split is None:
                return ("leaf", val)
            j, thr = best_split
            mask = B[idx, j] <= thr
            return (
                "node",
                j,
                thr,
                build_node(idx[mask], g, depth + 1),
                build_node(idx[~mask], g, depth + 1),
            )

        def eval_tree(node: tuple[Any, ...], idx: np.ndarray, out: np.ndarray) -> None:
            if node[0] == "leaf":
                out[idx] = node[1]
                return
            _, j, thr, left, right = node
            mask = B[idx, j] <= thr
            eval_tree(left, idx[mask], out)
            eval_tree(right, idx[~mask], out)

        all_idx = np.arange(len(y))
        buf = np.zeros(len(y), dtype=np.float64)
        for _ in range(self.n_trees):
            g = pred - y
            tree = build_node(all_idx, g, 0)
            eval_tree(tree, all_idx, buf)
            pred += self.lr * buf
            self.trees_.append(tree)
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        B = _apply_bins(X, self.edges_)
        out = np.full(len(X), self.init_, dtype=np.float64)
        all_idx = np.arange(len(X))
        buf = np.zeros(len(X), dtype=np.float64)

        def eval_tree(node: tuple[Any, ...], idx: np.ndarray) -> None:
            if node[0] == "leaf":
                buf[idx] = node[1]
                return
            _, j, thr, left, right = node
            mask = B[idx, j] <= thr
            eval_tree(left, idx[mask])
            eval_tree(right, idx[~mask])

        for tree in self.trees_:
            eval_tree(tree, all_idx)
            out += self.lr * buf
        if self.clip_min is not None:
            out = np.clip(out, self.clip_min, None)
        return out
