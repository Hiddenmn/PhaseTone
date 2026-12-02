"""Boundary-resumable execution of the existing fixed-label CT sampler.

This is execution plumbing, not a different diffusion law. It consumes the
same initial and reverse Gaussian streams as sample_fixed_native_ct. Callbacks
may save progress when resources require a pause; completed calls are not
repeated on resume. The original scientific implementation remains unchanged.
"""
from __future__ import annotations

import torch

from poreaug.native_detail_pair_diffusion import pack_labels


@torch.inference_mode()
def resume_fixed_ct_sample(model, process, coordinate, labels, stages, generator,
                           *, calls=64, progress=None, boundary=None, on_call=None):
    fixed = labels.clone()
    phases = pack_labels(fixed)
    schedule = process.schedule(calls)
    if progress is None:
        initial = torch.randn(phases.shape, device=labels.device, generator=generator)
        state = initial if process.arm == "conditional_ddpm" else torch.zeros_like(initial)
        cursor, clips = 0, {}
    else:
        if (progress["schedule"] != schedule or progress["process_arm"] != process.arm
                or progress["state"].shape != phases.shape or progress["cursor"] not in range(calls + 1)):
            raise ValueError("An exact state/cursor from the same original CT sampler")
        cursor = progress["cursor"]
        state = progress["state"].to(labels.device)
        clips = {key: list(value) for key, value in progress["clips"].items()}
        if len(clips.get("clean_clip_fraction_by_step", [])) != cursor:
            raise ValueError("Clipping history must match all completed calls")
        generator.set_state(progress["generator_state"].cpu())

    def checkpoint_boundary():
        if boundary is not None:
            boundary({"state": state, "cursor": cursor, "clips": clips, "schedule": schedule,
                      "process_arm": process.arm, "generator_state": generator.get_state()})

    checkpoint_boundary()
    for current, previous in zip(schedule[cursor:-1], schedule[cursor + 1:]):
        t = torch.full((len(labels),), current, dtype=torch.long, device=labels.device)
        s = torch.full_like(t, previous)
        with torch.autocast(labels.device.type, dtype=torch.bfloat16, enabled=labels.device.type == "cuda"):
            prediction = model(state, phases, t, stages)
        if on_call is not None:
            on_call(cursor, current, previous)
        if not torch.isfinite(prediction).all():
            raise FloatingPointError("Nonfinite CT noise prediction")
        clean = coordinate.clip_clean(process.predict_clean(state, prediction, t), phases, stages, clips)
        noise = torch.randn(state.shape, device=state.device, generator=generator)
        state = process.reverse(state, clean, t, s, noise)
        cursor += 1
        checkpoint_boundary()
    image = coordinate.decode(state, phases, stages)
    if not torch.equal(fixed, labels) or not torch.isfinite(image).all():
        raise RuntimeError("Known labels changed or terminal CT is nonfinite")
    if ((image < -2e-6) | (image > 1 + 2e-6)).any():
        raise RuntimeError("Terminal CT outside the original image bounds")
    return image.clamp(0, 1), fixed, clips["clean_clip_fraction_by_step"]
