#!/usr/bin/env python3
"""Reference values for tests/convergence.rs, from ArviZ.

Writes tests/refs/convergence.rs. The chains are made by a small recurrence
(`chain` below, and the same in tests/convergence.rs), so the draws need not be
stored. Nothing here runs the code under test.

Run it in a throwaway environment, from the repository root:

    uv run --with "arviz<0.22" --with "matplotlib<3.11" --with "numpy<2.3" \
        python tests/gen_convergence_refs.py
    cargo fmt --all
"""

import math
import pathlib

import arviz as az
import numpy as np
from arviz.stats.diagnostics import _z_scale

M = 2**31 - 1


def chain(seed, n, keep, shift, scale, shape):
    """`x = keep * x + u - 1/2` with u from Lehmer's generator, then moved, stretched and given a shape."""
    s, x, out = seed, 0.0, []
    for _ in range(n):
        s = s * 48271 % M
        x = keep * x + s / M - 0.5
        y = shift + scale * x
        out.append({"as is": y, "heavy": math.tan(3.0 * y), "whole": math.floor(4.0 * y), "yes or no": float(y > 0.3)}[shape])
    return out


# name, shape, draws, and for each chain (seed, keep, shift, scale)
CASES = [
    ("independent", "as is", 200, [(11, 0, 0, 1), (12, 0, 0, 1), (13, 0, 0, 1), (14, 0, 0, 1)]),
    ("slow", "as is", 400, [(21, 0.95, 0, 1), (22, 0.95, 0, 1), (23, 0.95, 0, 1), (24, 0.95, 0, 1)]),
    ("alternating", "as is", 300, [(31, -0.7, 0, 1), (32, -0.7, 0, 1)]),
    ("one chain is elsewhere", "as is", 150, [(41, 0.3, 0, 1), (42, 0.3, 0, 1), (43, 0.3, 0.4, 1)]),
    ("one chain is wider", "as is", 150, [(51, 0.3, 0, 1), (52, 0.3, 0, 1), (53, 0.3, 0, 4)]),
    ("heavy tails", "heavy", 250, [(61, 0.2, 0, 1), (62, 0.2, 0, 1), (63, 0.2, 0, 1), (64, 0.2, 0, 1)]),
    ("an odd number of draws", "as is", 101, [(71, 0.5, 0, 1), (72, 0.5, 0, 1)]),
    ("one chain", "as is", 500, [(81, 0.8, 0, 1)]),
    ("whole numbers", "whole", 200, [(91, 0.6, 0, 2), (92, 0.6, 0, 2), (93, 0.6, 0, 2)]),
    ("yes or no", "yes or no", 200, [(101, 0.4, 0, 1), (102, 0.4, 0, 1), (103, 0.4, 0, 1)]),
    ("few draws", "as is", 10, [(111, 0.2, 0, 1), (112, 0.2, 0, 1)]),
    ("so slow that every lag counts", "as is", 40, [(121, 1, 0, 1), (122, 1, 0, 1)]),
]

rows = []
for name, shape, n, specs in CASES:
    x = np.array([chain(seed, n, keep, shift, scale, shape) for seed, keep, shift, scale in specs])
    values = [
        az.rhat(x, method="split"),
        az.rhat(x, method="rank"),
        az.ess(x, method="bulk"),
        az.ess(x, method="mean"),
        az.ess(x, method="quantile", prob=0.05),
        az.ess(x, method="quantile", prob=0.5),
        az.ess(x, method="quantile", prob=0.95),
        az.mcse(x, method="mean"),
        az.mcse(x, method="quantile", prob=0.05),
        az.mcse(x, method="quantile", prob=0.5),
    ]
    if len(specs) == 1:
        # ArviZ gives no R-hat for one chain; of its two halves it does
        h = x.reshape(2, n // 2)
        values[0] = az.rhat(h, method="identity")
        ranks = [_z_scale(h), _z_scale(abs(h - np.median(h)))]  # its method "z_scale" would halve them again
        values[1] = max(az.rhat(r, method="identity") for r in ranks)
    if shape == "yes or no":
        # no draw is above the 95% quantile: ArviZ counts all draws, and this crate says NaN
        assert (x <= np.quantile(x, 0.95)).all()
        values[6] = math.nan
    chains = ", ".join(f"({s}, {float(k)}, {float(m)}, {float(w)})" for s, k, m, w in specs)
    text = ", ".join("f64::NAN" if math.isnan(v) else repr(float(v)) for v in values)
    rows.append(f'    Case {{ name: "{name}", shape: "{shape}", draws: {n}, chains: &[{chains}], expected: [{text}] }},')

pathlib.Path("tests/refs/convergence.rs").write_text(
    f"// Written by tests/gen_convergence_refs.py with ArviZ {az.__version__}. Do not edit.\n"
    "pub const CASES: &[Case] = &[\n" + "\n".join(rows) + "\n];\n"
)
