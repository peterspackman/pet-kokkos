#!/usr/bin/env -S uv run --script
# /// script
# requires-python = ">=3.10"
# dependencies = [
#     "torch>=2.0.0",
#     "numpy>=1.24.0",
#     "metatrain @ git+https://github.com/metatensor/metatrain.git@a1de62667",
#     "metatomic-torch",
# ]
#
# [tool.uv.sources]
# torch = { index = "pytorch-cpu" }
#
# [[tool.uv.index]]
# name = "pytorch-cpu"
# url = "https://download.pytorch.org/whl/cpu"
# explicit = true
# ///
"""Make a reproducible PET checkpoint for the smooth attention tests."""
import argparse
import zlib

import numpy as np
import torch
from metatrain.pet import PET
from metatrain.utils.architectures import get_default_hypers
from metatrain.utils.data import DatasetInfo
from metatrain.utils.data.target_info import get_energy_target_info

ATOMIC_TYPES = [1, 6, 8]  # the elements of make_golden.py's structures
CUTOFF = 4.0
CUTOFF_WIDTH = 1.0
SEED = 0


def make_model(adaptive):
    hypers = get_default_hypers("pet")["model"]
    hypers["cutoff"] = CUTOFF
    hypers["cutoff_width"] = CUTOFF_WIDTH
    hypers["num_neighbors_adaptive"] = adaptive
    hypers["smooth_attention_cutoff"] = True

    dataset_info = DatasetInfo(
        length_unit="Angstrom",
        atomic_types=ATOMIC_TYPES,
        targets={"energy": get_energy_target_info("energy", {"quantity": "energy", "unit": "eV"})},
    )
    return PET(hypers, dataset_info)


def fill(model):
    # Seed by name so the order of the parameters doesn't matter.
    with torch.no_grad():
        for name, p in model.named_parameters():
            rng = np.random.default_rng([SEED, zlib.crc32(name.encode())])
            x = rng.standard_normal(tuple(p.shape))
            if p.ndim >= 2:
                x /= np.sqrt(p.shape[-1])
            elif name.endswith("weight"):
                x = 1.0 + 0.1 * x
            else:
                x = 0.1 * x
            p.copy_(torch.from_numpy(x).to(p.dtype))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", required=True, help="the .ckpt to write")
    ap.add_argument("--adaptive", type=float, default=None, help="num_neighbors_adaptive (default: none)")
    args = ap.parse_args()

    model = make_model(args.adaptive)
    fill(model)
    torch.save(model.get_checkpoint(), args.out)
    print(f"wrote {args.out}: adaptive={args.adaptive}")


if __name__ == "__main__":
    main()
