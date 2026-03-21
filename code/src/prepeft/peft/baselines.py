from __future__ import annotations

import random


def random_k(layers: list[int], k: int, seed: int) -> list[int]:
    if k <= 0:
        return []
    if k >= len(layers):
        return list(sorted(layers))
    rng = random.Random(int(seed))
    return sorted(rng.sample(list(layers), int(k)))


def uniform_k(layers: list[int], k: int) -> list[int]:
    if k <= 0:
        return []
    if k >= len(layers):
        return list(sorted(layers))
    layers = list(sorted(layers))
    step = (len(layers) - 1) / max(k - 1, 1)
    idxs = {int(round(i * step)) for i in range(k)}
    return [layers[i] for i in sorted(idxs)]


def first_k(layers: list[int], k: int) -> list[int]:
    return list(sorted(layers))[: max(int(k), 0)]


def last_k(layers: list[int], k: int) -> list[int]:
    layers = list(sorted(layers))
    return layers[max(len(layers) - max(int(k), 0), 0) :]


def middle_k(layers: list[int], k: int) -> list[int]:
    layers = list(sorted(layers))
    k = max(int(k), 0)
    if k == 0:
        return []
    mid = len(layers) // 2
    half = k // 2
    start = max(mid - half, 0)
    end = min(start + k, len(layers))
    start = max(end - k, 0)
    return layers[start:end]


def contiguous_last_k(layers: list[int], k: int) -> list[int]:
    return last_k(layers, k)


def only_shallow(layers: list[int], shallow_max: int = 7) -> list[int]:
    return [i for i in sorted(layers) if i <= int(shallow_max)]


def only_deep(layers: list[int], deep_min: int = 16) -> list[int]:
    return [i for i in sorted(layers) if i >= int(deep_min)]
