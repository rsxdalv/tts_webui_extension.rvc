"""The job around Applio, with fake steps: no torch, gradio or download needed.

    pip install pytest psutil
    cd training && python -m pytest tests
"""

import os
import sys
import time

import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from tts_webui_extension.rvc_training import applio, trainer  # noqa: E402

SETTINGS = {
    "sample_rate": 40000,
    "epochs": 2,
    "batch_size": 4,
    "f0_method": "rmvpe",
    "save_every": 1,
}


@pytest.fixture(autouse=True)
def root(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(applio, "download_source", lambda log: None)
    monkeypatch.setattr(applio, "source_dir", lambda: str(tmp_path))
    return tmp_path


def recordings(root, *names):
    folder = root / "in"
    folder.mkdir(exist_ok=True)
    for name in names:
        (folder / name).write_bytes(b"audio")
    return folder


def write(path, data=b"x"):
    path = os.fspath(path)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "wb") as f:
        f.write(data)


def python(code):
    return [sys.executable, "-c", code]


def fake_steps(monkeypatch, *codes):
    monkeypatch.setattr(
        applio,
        "steps",
        lambda name, *a: [(f"step {i}", python(c)) for i, c in enumerate(codes)],
    )


TRAIN = (
    "import os; run = os.path.join(os.environ['APPLIO_LOGS_DIR'], 'v');"
    "open(os.path.join(run, 'v_2e_10s.pth'), 'w').write('model');"
    "open(os.path.join(run, 'v.index'), 'w').write('index')"
)


@pytest.mark.parametrize("name", ["", "../x", "a/b", "a.b", "mute", "x" * 64])
def test_bad_names(name):
    with pytest.raises(trainer.TrainingError):
        trainer.check_name(name)


def test_good_name():
    assert trainer.check_name("  My Voice_2 ") == "My Voice_2"


def test_dataset_from_uploads_is_kept_for_the_next_run(root):
    folder = recordings(root, "a.wav", "b.MP3", "notes.txt")
    stored = trainer.prepare_dataset("v", [str(p) for p in folder.iterdir()], "")
    assert len(trainer.audio_files(stored)) == 2
    assert trainer.prepare_dataset("v", [], "") == stored


def test_dataset_errors(root):
    with pytest.raises(trainer.TrainingError):
        trainer.prepare_dataset("v", [], "")
    with pytest.raises(trainer.TrainingError):
        trainer.prepare_dataset("v", [], str(root / "nowhere"))
    folder = recordings(root, "a.wav")
    with pytest.raises(trainer.TrainingError):
        trainer.prepare_dataset("v", [str(folder / "a.wav")], str(folder))


def test_a_voice_from_elsewhere_is_not_overwritten(root):
    write(os.path.join(trainer.voice_dir("v"), "v.pth"), b"downloaded")
    with pytest.raises(trainer.TrainingError, match="not trained here"):
        trainer.prepare_run("v", SETTINGS, start_over=True)


def test_resume_keeps_checkpoints_and_remakes_features(root):
    run = trainer.prepare_run("v", SETTINGS, False)
    for f in ("G_2333333.pth", "f0/a.npy", "v.index", "v_1e_5s.pth"):
        write(os.path.join(run, f))
    trainer.prepare_run("v", SETTINGS, False)
    assert os.listdir(run) and os.path.exists(os.path.join(run, "G_2333333.pth"))
    for f in ("f0", "v.index", "v_1e_5s.pth"):
        assert not os.path.exists(os.path.join(run, f))

    other = dict(SETTINGS, sample_rate=48000)
    with pytest.raises(trainer.TrainingError, match="40000 Hz"):
        trainer.prepare_run("v", other, False)
    trainer.prepare_run("v", other, True)
    assert not os.path.exists(os.path.join(run, "G_2333333.pth"))


def test_run_exports_the_voice_and_may_replace_it(root, monkeypatch):
    fake_steps(monkeypatch, "print('hello')", TRAIN)
    folder = recordings(root, "a.wav")
    job = trainer.Job()
    for _ in range(2):
        job.start("v", [], str(folder), SETTINGS, "-")
        job.wait()
        assert "is ready" in job.status, job.log_text()
    assert "hello" in job.log_text()
    target = trainer.voice_dir("v")
    assert sorted(os.listdir(target)) == ["trained-here.txt", "v.index", "v.pth"]


def test_a_failing_step_ends_the_run(root, monkeypatch):
    fake_steps(monkeypatch, "raise SystemExit('boom')", TRAIN)
    job = trainer.Job()
    job.start("v", [], str(recordings(root, "a.wav")), SETTINGS, "-")
    job.wait()
    assert "failed" in job.status and "step 0" in job.status
    assert "boom" in job.log_text()
    assert not os.path.exists(trainer.voice_dir("v"))


def test_stop_ends_the_step_and_its_workers(root, monkeypatch):
    import psutil

    pid_file = root / "worker.pid"
    fake_steps(
        monkeypatch,
        "import subprocess, sys, time;"
        "p = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(60)']);"
        f"open({str(pid_file)!r}, 'w').write(str(p.pid)); time.sleep(60)",
    )
    job = trainer.Job()
    job.start("v", [], str(recordings(root, "a.wav")), SETTINGS, "-")
    deadline = time.time() + 30
    while not (pid_file.exists() and pid_file.read_text()):
        assert time.time() < deadline, job.log_text()
        time.sleep(0.05)
    with pytest.raises(trainer.TrainingError, match="already going"):
        job.start("w", [], "", SETTINGS, "-")
    job.stop()
    job.wait()
    assert "stopped" in job.status
    worker = int(pid_file.read_text())
    deadline = time.time() + 10
    while psutil.pid_exists(worker) and psutil.Process(worker).status() != "zombie":
        assert time.time() < deadline
        time.sleep(0.05)


def test_progress_bars_keep_only_their_last_state(capsys):
    job = trainer.Job()
    for line in (
        "start",
        "  0%|          | 0/8",
        " 50%|#####     | 4/8",
        "Downloading: 3MiB [00:00, 16MiB/s]",
        "Downloading: 9MiB [00:01, 16MiB/s]",
        "done",
    ):
        job.log(line)
    assert job.log_text().splitlines() == [
        "start",
        "Downloading: 9MiB [00:01, 16MiB/s]",
        "done",
    ]
