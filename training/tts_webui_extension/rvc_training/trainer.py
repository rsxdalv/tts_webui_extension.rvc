"""One training job at a time: the recordings go in, a .pth and an .index come out in
data/models/rvc/checkpoints/<name>/, where the RVC page lists them."""

import collections
import glob
import json
import os
import re
import shutil
import subprocess
import threading

import psutil

from . import applio

AUDIO_TYPES = (".wav", ".mp3", ".flac", ".ogg")
SAMPLE_RATES = (32000, 40000, 48000)
F0_METHODS = ("rmvpe", "fcpe", "crepe")
# folders Applio keeps next to the runs
RESERVED_NAMES = ("mute", "mute_spin", "mute_spin-v2", "reference", "zips")
# a tqdm bar, with a total ("45%|") or without one ("12MiB [00:01, ...]")
PROGRESS = re.compile(r"%\||\[\d+:\d\d(:\d\d)?[<,]")
# written into a voice's folder, so that training never overwrites a voice it did not make
MARKER = "trained-here.txt"


class TrainingError(Exception):
    """A message for the person who pressed Start."""


def check_name(name: str) -> str:
    name = (name or "").strip()
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9 _-]{0,62}", name):
        raise TrainingError(
            "Give the voice a name of letters, digits, spaces, - or _ (at most 63)."
        )
    if name.lower() in RESERVED_NAMES:
        raise TrainingError(f"'{name}' is a name Applio uses itself, pick another.")
    return name


def voice_dir(name: str) -> str:
    return os.path.abspath(
        os.path.join("data", "models", "rvc", "checkpoints", name)
    )


def audio_files(folder: str) -> list:
    """The recordings that preprocessing reads: those in the folder itself."""
    return sorted(
        os.path.join(folder, f)
        for f in os.listdir(folder)
        if f.lower().endswith(AUDIO_TYPES)
    )


def prepare_dataset(name: str, uploads, folder: str) -> str:
    """The folder to train on: the uploaded files (copied, so that a later run can use
    them again), a folder on this computer, or the files of the previous run."""
    uploads = [str(u) for u in (uploads or [])]
    folder = (folder or "").strip().strip('"')
    if uploads and folder:
        raise TrainingError("Upload files or give a folder, not both.")

    if folder:
        if not os.path.isdir(folder):
            raise TrainingError(f"There is no folder '{folder}' on this computer.")
        if not audio_files(folder):
            raise TrainingError(f"No wav, mp3, flac or ogg files in '{folder}'.")
        return os.path.abspath(folder)

    stored = os.path.join(applio.base_dir(), "datasets", name)
    if uploads:
        wanted = [u for u in uploads if u.lower().endswith(AUDIO_TYPES)]
        if not wanted:
            raise TrainingError("Upload wav, mp3, flac or ogg files.")
        shutil.rmtree(stored, ignore_errors=True)
        os.makedirs(stored)
        for i, path in enumerate(wanted):
            shutil.copy(path, os.path.join(stored, f"{i:04d}_{os.path.basename(path)}"))
    if not os.path.isdir(stored) or not audio_files(stored):
        raise TrainingError("Upload recordings of the voice, or give a folder.")
    return stored


def prepare_run(name: str, settings: dict, start_over: bool) -> str:
    """The run's folder, ready for preprocessing. The checkpoints stay, so training
    goes on where it stopped; what is made from the recordings is made again."""
    target = voice_dir(name)
    if os.path.exists(os.path.join(target, f"{name}.pth")) and not os.path.exists(
        os.path.join(target, MARKER)
    ):
        raise TrainingError(
            f"A voice called '{name}' is already in the RVC models and was not trained "
            "here. Pick another name."
        )

    run = os.path.join(applio.runs_dir(), name)
    if start_over:
        shutil.rmtree(run, ignore_errors=True)

    state_file = os.path.join(run, "tts_webui.json")
    checkpoints = glob.glob(os.path.join(glob.escape(run), "G_*.pth"))
    if checkpoints and os.path.exists(state_file):
        with open(state_file, encoding="utf-8") as f:
            earlier = json.load(f)
        if earlier["sample_rate"] != settings["sample_rate"]:
            raise TrainingError(
                f"'{name}' was trained at {earlier['sample_rate']} Hz. Keep that rate, "
                "or tick Start over."
            )

    for folder in ("sliced_audios", "f0", "f0_voiced", "extracted", "eval"):
        shutil.rmtree(os.path.join(run, folder), ignore_errors=True)
    # the index is skipped when it exists, and the final model is found by its name
    for pattern in ("*.index", "*e_*s.pth", "filelist.txt", "model_info.json"):
        for path in glob.glob(os.path.join(glob.escape(run), pattern)):
            os.remove(path)

    os.makedirs(run, exist_ok=True)
    with open(state_file, "w", encoding="utf-8") as f:
        json.dump(settings, f)
    return run


def export(name: str, run: str) -> str:
    """Copy the trained voice to where the RVC page looks for it."""
    models = glob.glob(os.path.join(glob.escape(run), f"{glob.escape(name)}_*e_*s.pth"))
    index = os.path.join(run, f"{name}.index")
    if not models:
        raise TrainingError(
            "Training wrote no model. If this voice was already trained for this many "
            "epochs, raise Epochs or tick Start over."
        )
    if not os.path.exists(index):
        raise TrainingError("The index was not built, see the log above.")
    target = voice_dir(name)
    os.makedirs(target, exist_ok=True)
    with open(os.path.join(target, MARKER), "w", encoding="utf-8") as f:
        f.write("Trained with the RVC Training extension. It may overwrite this folder.\n")
    newest = max(models, key=os.path.getmtime)
    shutil.copy(newest, os.path.join(target, f"{name}.pth"))
    shutil.copy(index, os.path.join(target, f"{name}.index"))
    return target


class Job:
    def __init__(self):
        self._lock = threading.Lock()
        self._lines = collections.deque(maxlen=300)
        self._progress = ""
        self._process = None
        self._stopping = False
        self._thread = None
        self.status = "Idle"

    @property
    def running(self) -> bool:
        return self._thread is not None and self._thread.is_alive()

    def log_text(self) -> str:
        with self._lock:
            lines = list(self._lines)
            if self._progress:
                lines.append(self._progress)
        return "\n".join(lines)

    def log(self, line: str) -> None:
        line = line.rstrip()
        if not line:
            return
        with self._lock:
            # a progress bar redraws itself: keep only its last state
            if PROGRESS.search(line):
                self._progress = line
                return
            if self._progress:
                self._lines.append(self._progress)
                self._progress = ""
            self._lines.append(line)
        print(line, flush=True)

    def start(self, name, uploads, folder, settings, gpu, start_over=False) -> None:
        with self._lock:
            if self.running:
                raise TrainingError("A training run is already going, stop it first.")
            name = check_name(name)
            if settings["sample_rate"] not in SAMPLE_RATES:
                raise TrainingError("Unknown sample rate.")
            if settings["f0_method"] not in F0_METHODS:
                raise TrainingError("Unknown pitch method.")
            dataset = prepare_dataset(name, uploads, folder)
            run = prepare_run(name, settings, start_over)
            self._lines.clear()
            self._progress = ""
            self._stopping = False
            self.status = f"Starting '{name}'"
            self._thread = threading.Thread(
                target=self._run,
                args=(name, dataset, run, settings, gpu),
                daemon=True,
            )
            self._thread.start()

    def wait(self) -> None:
        if self._thread is not None:
            self._thread.join()

    def stop(self) -> None:
        with self._lock:
            if not self.running:
                return
            self._stopping = True
            process = self._process
        if process is not None:
            _kill_tree(process)

    def _run(self, name, dataset, run, settings, gpu):
        try:
            applio.download_source(self.log)
            steps = applio.steps(name, dataset, settings, gpu, os.cpu_count() or 1)
            for number, (title, command) in enumerate(steps, 1):
                self.status = f"'{name}': {title} ({number}/{len(steps)})"
                self.log(f"== {title}")
                self._step(title, command)
            target = export(name, run)
            self.status = f"'{name}' is ready: refresh the model list on the RVC page"
            self.log(f"Saved {name}.pth and {name}.index to {target}")
        except Exception as error:
            if self._stopping:
                self.status = f"'{name}' stopped. Start again to continue it."
            else:
                self.status = f"'{name}' failed: {error}"
                self.log(str(error))

    def _step(self, title, command):
        with self._lock:
            if self._stopping:
                raise TrainingError("Stopped.")
            # Same process group as the engine: stopping the engine stops training too.
            process = subprocess.Popen(
                command,
                cwd=applio.source_dir(),
                env=applio.environment(),
                stdin=subprocess.DEVNULL,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                # universal newlines: the \r of a progress bar ends a line too
                text=True,
                encoding="utf-8",
                errors="replace",
            )
            self._process = process
        try:
            for line in process.stdout:
                self.log(line)
            code = process.wait()
        finally:
            with self._lock:
                self._process = None
        if code != 0 or self._stopping:
            raise TrainingError(f"{title} failed (exit code {code}), see the log.")


def _kill_tree(process) -> None:
    """Stop a step and the workers it started, and nothing else."""
    try:
        parent = psutil.Process(process.pid)
        family = parent.children(recursive=True) + [parent]
    except psutil.NoSuchProcess:
        return
    for p in family:
        try:
            p.kill()
        except psutil.NoSuchProcess:
            pass


job = Job()
