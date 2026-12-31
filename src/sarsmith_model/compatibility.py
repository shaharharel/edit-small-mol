"""Fixed context projection. No observed product enters text features."""

import re, hashlib, math, torch
from torch import nn
import torch.nn.functional as F


def text_features(r, n=1024):
    out = torch.zeros(n)
    for field in "XGHS":
        value = r[field]
        if not value:
            continue
        tokens = (
            [value[i : i + 3] for i in range(len(value) - 2)]
            if field == "X"
            else re.findall(r"\w+", value.casefold())
        )
        for word in tokens:
            b = hashlib.sha256((field + " " + word).encode()).digest()
            out[int.from_bytes(b[:4], "big") % n] += (
                1 if b[4] & 1 else -1
            ) / math.sqrt(len(tokens))
    return out


class Critic(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.context = nn.Linear(1024, 64)
        self.delta = nn.Linear(dim, 64)

    def forward(self, text, d):
        return (self.context(text.detach()).tanh() * self.delta(d).tanh()).sum(-1)

    def penalty(self, text, pred):
        assert not any(p.requires_grad for p in self.parameters())
        return F.softplus(-self(text, pred)).mean()
