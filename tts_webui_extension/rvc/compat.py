"""Makes the rvc and fairseq releases this extension installs work with current PyAV
and torch. Without it every conversion fails."""

import functools

import av
import numpy as np


def load_audio(file, sr: int) -> np.ndarray:
    """The file as mono float32 at sr. rvc.lib.audio.load_audio opens files with
    mode "rb", which PyAV refuses."""
    with av.open(str(file)) as container:
        resampler = av.AudioResampler(format="flt", layout="mono", rate=sr)
        frames = [
            out
            for frame in container.decode(audio=0)
            for out in resampler.resample(frame)
        ]
        frames += resampler.resample(None)
        return np.concatenate([f.to_ndarray().reshape(-1) for f in frames])


def _allow_fairseq_dictionary(load_hubert):
    """hubert_base.pt holds a fairseq Dictionary, which torch.load refuses by default
    since torch 2.6. Allow that one class while the file loads."""

    @functools.wraps(load_hubert)
    def wrapper(*args, **kwargs):
        import torch
        from fairseq.data.dictionary import Dictionary

        with torch.serialization.safe_globals([Dictionary]):
            return load_hubert(*args, **kwargs)

    return wrapper


_patched = False


def patch_rvc() -> None:
    global _patched
    if _patched:
        return
    from rvc.modules.vc import modules

    modules.load_audio = load_audio
    modules.load_hubert = _allow_fairseq_dictionary(modules.load_hubert)
    _patched = True
