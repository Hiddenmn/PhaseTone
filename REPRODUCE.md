# Run PhaseTone

## Train on the Pak sections

In `training`, use `python -B train_fixed_y.py check` to validate the bundled schedule and `python -B train_fixed_y.py fixture` to exercise the trainer with fabricated CPU inputs. For a study replay, follow [the training guide](training/README.md) to supply the processed CT and eight-class map for each fitting section.

## Render a mask

In `inference`, validate the checkpoint and use a new output directory. These paths are examples:

```sh
python -I -B render.py --model v588 --weights model.pt --mask labels.png --stage NPI-006 --seed 59442 59443 --output draws
```

Use a single-channel or indexed 1024 by 1024 PNG with IDs 0 to 7: background, rock, water, film, corner, droplet, column, cluster. The CLI verifies the archived checkpoint hash. [The inference guide](inference/README.md) explains the fixture, input checks and Gaussian comparator.

## Fine-tune on a target core

In `target_fit`, run `python -I -B fit_external.py self-test`. Then follow [the target-core guide](target_fit/TARGET_FIT_README.txt) with one core's authorized input files. Bentheimer and WF1 use separate fitting and image scales. Keep labels on the acquisition grid.

This part calibrates material gray levels and fits the shared generator procedure on each core. The manuscript's supplementary methods describe the subsequent contact adjustments: oil–water contrast during denoising on Bentheimer and short-range texture near rock–water contacts on WF1. The experiment-specific scripts for those adjustments and the resulting checkpoints are not bundled here.

## Train a segmenter

The downstream and control directories include the training, augmentation and scoring implementations. Replaying the scored comparisons requires their matching input maps and study configurations. The CPU fixtures exercise the software on synthetic inputs.
