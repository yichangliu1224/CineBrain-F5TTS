"""Keep F5 base initialization distinct from loading a trained brain checkpoint."""

import torch


def load_base(model, path):
    state = torch.load(path, map_location="cpu", weights_only=True)["ema_model_state_dict"]
    weights = {
        k.removeprefix("ema_model."): v for k, v in state.items() if k not in {"initted", "update", "step"}
    }
    result = model.load_state_dict(weights, strict=False)
    missing = [k for k in result.missing_keys if k.startswith("transformer.")]
    if missing:
        raise ValueError(f"Incomplete F5 transformer in {path}: {missing[:4]}")
    print(
        f"Loaded F5 base from {path}. New keys {len(result.missing_keys)}, unused {len(result.unexpected_keys)}"
    )


def load_trained(model, path):
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    state = checkpoint["model_state_dict"]
    # CLIP and its temperature parameters are used only in training.
    state = {
        k: v
        for k, v in state.items()
        if not k.startswith("clip_model.") and k not in ("fmri_logit_scale", "eeg_logit_scale")
    }
    model.load_state_dict(state, strict=True)
