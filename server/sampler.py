"""Semantic expression/identity decoders (C-VAE MLPs) from gnm_samplers_web.bin."""
import numpy as np
from gnmw import read_container

class Samplers:
    def __init__(self, path):
        self.meta, self.s = read_container(path)
        self.expression_labels = list(self.meta["expression"]["labels"])
    def _run(self, kind, x):
        for l in self.meta[kind]["layers"]:
            x = x @ self.s[l["weights"]].astype(np.float64) + self.s[l["bias"]]
            if l["activation"] == "relu": x = np.maximum(x, 0)
        return x
    def expression_mean(self, cls: int | None):
        m = self.meta["expression"]; x = np.zeros(m["latentDim"] + m["conditionDim"])
        if cls is not None: x[m["latentDim"] + cls] = 1
        return self._run("expression", x)
    def identity(self, gender, eth, z=None):
        m = self.meta["identity"]; x = np.zeros(m["latentDim"] + m["conditionDim"])
        if z is not None: x[: m["latentDim"]] = z
        x[m["latentDim"] + gender] = 1; x[m["latentDim"] + 2 + eth] = 1
        return self._run("identity", x)
