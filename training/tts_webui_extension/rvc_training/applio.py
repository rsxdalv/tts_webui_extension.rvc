"""Applio (https://github.com/IAHispano/Applio, MIT), which does the training.

It is not a pip package, so its source is downloaded at one pinned commit on the first
run and its own training scripts are run from there.
"""

import os
import shutil
import sys
import tarfile
import urllib.request

COMMIT = "23af57b680ed0eefff02a1ca106386cb4a142b98"
ARCHIVE_URL = f"https://github.com/IAHispano/Applio/archive/{COMMIT}.tar.gz"

VOCODER = "HiFi-GAN"
EMBEDDER = "contentvec"  # the same features as the hubert_base.pt that conversion uses


def base_dir() -> str:
    return os.path.abspath(os.path.join("data", "models", "rvc_training"))


def source_dir() -> str:
    return os.path.join(base_dir(), f"applio-{COMMIT[:12]}")


def runs_dir() -> str:
    return os.path.join(base_dir(), "runs")


def download_source(log, url: str = ARCHIVE_URL) -> str:
    """Download and unpack Applio once. The folder appears only when it is complete."""
    target = source_dir()
    if os.path.isdir(target):
        return target
    os.makedirs(base_dir(), exist_ok=True)
    archive = target + ".tar.gz"
    staging = target + ".partial"
    shutil.rmtree(staging, ignore_errors=True)
    log(f"Downloading Applio {COMMIT[:12]} from {url}")
    with urllib.request.urlopen(url, timeout=60) as response, open(archive, "wb") as f:
        shutil.copyfileobj(response, f)
    with tarfile.open(archive) as tar:
        tar.extractall(staging, filter="data")
    # a GitHub archive holds one folder, Applio-<commit>
    (top,) = os.listdir(staging)
    os.replace(os.path.join(staging, top), target)
    shutil.rmtree(staging, ignore_errors=True)
    os.remove(archive)
    return target


def environment() -> dict:
    """The environment of Applio's scripts: its data goes under data/, not its source or
    the home folder, and `rvc` is Applio's package."""
    env = dict(os.environ)
    env.update(
        APPLIO_LOGS_DIR=runs_dir(),
        APPLIO_CONFIG_DIR=os.path.join(base_dir(), "config"),
        PYTHONPATH=source_dir(),
        PYTHONUNBUFFERED="1",
        PYTHONIOENCODING="utf-8",
        MPLBACKEND="Agg",
    )
    return env


def _script(*parts) -> list:
    return [sys.executable, os.path.join(source_dir(), "rvc", *parts)]


def steps(name: str, dataset: str, settings: dict, gpu: str, cores: int) -> list:
    """(title, command) for each step of one training run, in order. The arguments are
    positional, as in Applio's core.py at the pinned commit."""
    run = os.path.join(runs_dir(), name)
    rate = str(settings["sample_rate"])
    prerequisites = _script("lib", "tools", "prerequisites_download.py")
    pretrained = os.path.join(source_dir(), "rvc", "models", "pretraineds", "hifi-gan")
    k = settings["sample_rate"] // 1000
    return [
        ("Downloading the pitch and feature models", prerequisites + ["--models"]),
        (
            "Downloading the pretrained voice model",
            prerequisites + ["--vocoder", VOCODER, "--sample-rate", rate],
        ),
        (
            "Preprocessing the recordings",
            _script("train", "preprocess", "preprocess.py")
            + [run, dataset, rate, str(cores), "Automatic", "False", "3.0", "0.3", "post"],
        ),
        (
            "Extracting pitch and features",
            _script("train", "extract", "extract.py")
            + [run, settings["f0_method"], str(cores), gpu, rate, EMBEDDER, "None", "2"],
        ),
        (
            "Training",
            _script("train", "train.py")
            + [
                name,
                str(settings["save_every"]),
                str(settings["epochs"]),
                os.path.join(pretrained, f"f0G{k}k.pth"),
                os.path.join(pretrained, f"f0D{k}k.pth"),
                gpu,
                str(settings["batch_size"]),
                rate,
                "True",  # keep only the latest checkpoint
                "False",  # no weights file at every save, only the final one
                "False",  # no dataset cache on the GPU
                "False",  # no cleanup: that is how a run resumes
                VOCODER,
                "False",  # no gradient checkpointing
            ],
        ),
        (
            "Building the index",
            _script("train", "process", "extract_index.py") + [run, "Auto"],
        ),
    ]
