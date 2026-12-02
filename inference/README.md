# Pak fixed-label CT inference

This is a local reproducibility artifact for the original V588 and its matched four-material angular Gaussian comparator. Neither the original data nor a checkpoint is included. No public release or license for redistribution is asserted by this archive. Use an author-approved copy of the correct checkpoint; its SHA-256 must match the entry in `artifact.json`.

The bundled Python modules carry the same material reference, reversible Haar coordinates, U-Net, inverse process and 64-call budget as the two archived models. Use Python 3.12, NumPy 2, Pillow and a PyTorch build with BF16-capable CUDA. The local verification stack was Python 3.12.13, PyTorch 2.11.0+cu128, NumPy 2.4.6 and Pillow 12.2.0; other hardware/software may not reproduce floating-point outputs bit for bit. Installation and checkpoint distribution are not automated.

From the extracted directory, with no training workspace on the Python path:

```text
python -I -B render.py --model v588 --weights /path/to/checkpoint.pt --fixture --check-input
python -I -B render.py --model v588 --weights /path/to/checkpoint.pt --fixture
python -I -B render.py --model gaussian --weights /path/to/gaussian_ema.pt --fixture
```

The built-in fixture is a made-up indexed mask, not a Pak slice, and writes no CT. It checks model identity, native output shape, label preservation, and the call budget. It is not a scientific benchmark.

To generate a CT from your own mask:

```text
python -I -B render.py --model v588 --weights /path/to/checkpoint.pt --mask /path/to/mask.png --stage NPI-006 --seed 59442 59443 --output new_draws
```

Stages are `Oil`, `WI`, `NPI-006`, `NPI-012`. The mask must be 1024 by 1024, single-channel or indexed, with original class IDs 0–7: background, rock, water, film, corner, droplet, column and cluster. No resizing, hole filling or relabeling is performed. The five oil types share one physical oil condition; the full eight-class target stays unchanged. The tool uses the mask, stage and seeds, not a paired CT, and refuses to overwrite an existing output directory. Outputs are native greyscale PNGs with a run manifest.

This artifact does not train a generator or U-Net, evaluate augmentation, or package the Pak split. Those are separate parts of the manuscript and source data.
