# PhaseTone

PhaseTone renders new micro-CT appearances for existing maps of remaining oil. A stage-specific material image gives the diffusion bridge its starting gray levels. The denoiser generates a native-resolution CT without taking the corresponding measured scan as input. The renders augment segmentation training; the segmenters are evaluated on measured CT.

| Directory | Contents |
|---|---|
| `inference` | Fixed-label rendering, the PhaseTone and Gaussian architectures, and the expected checkpoint identities |
| `training` | Two-stage Pak fitting code and the training schedule for the 104-section experiment |
| `target_fit` | Local gray-level calibration and the shared fitting procedure for Bentheimer and WF1 |
| `pak_utility`, `external_utility` | U-Net training and scoring source for matched augmentation comparisons |
| `one_draw_control` | One-step regression and the single-draw comparison source |

The U-Net and one-draw folders contain source only. The study-specific scoring configurations and fitted models are not included.

## Start here

Use Python 3.12. Install the dependencies in `requirements.txt`, selecting a PyTorch build for your machine. Native rendering and training use BF16-capable CUDA.

```sh
cd training
python -B train_fixed_y.py check
```

See [REPRODUCE.md](REPRODUCE.md) for fitting, rendering and adapting a generator. [DATA_SOURCES.md](DATA_SOURCES.md) links to the original CT scans and the separate eight-class label release.
