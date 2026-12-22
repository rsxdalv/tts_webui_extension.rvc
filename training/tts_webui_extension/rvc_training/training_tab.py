import gradio as gr

from .trainer import AUDIO_TYPES, F0_METHODS, SAMPLE_RATES, TrainingError, job


def detect_gpu() -> str:
    """Applio's GPU argument: "0" for the first CUDA or Apple GPU, "-" for the CPU."""
    import torch

    if torch.cuda.is_available() or torch.backends.mps.is_available():
        return "0"
    return "-"


def start_training(
    name, files, folder, sample_rate, epochs, batch_size, f0_method, save_every, start_over
):
    settings = {
        "sample_rate": int(sample_rate),
        "epochs": int(epochs),
        "batch_size": int(batch_size),
        "f0_method": f0_method,
        "save_every": min(int(save_every), int(epochs)),
    }
    try:
        job.start(name, files, folder, settings, detect_gpu(), start_over)
    except TrainingError as error:
        raise gr.Error(str(error))
    return training_status()


def stop_training():
    job.stop()
    job.wait()
    return training_status()


def training_status():
    return job.status, job.log_text()


def training_ui():
    cpu_only = detect_gpu() == "-"
    gr.Markdown(
        "Train an RVC voice with [Applio](https://github.com/IAHispano/Applio). Use "
        "clean recordings of **one** voice that you have permission to use; about 10 "
        "minutes or more is a good start. The first run downloads Applio and about "
        "1 GB of models. See Applio's "
        "[terms of use](https://github.com/IAHispano/Applio/blob/main/TERMS_OF_USE.md)."
        + (
            "\n\n**No GPU was found. Training on the CPU is very slow.**"
            if cpu_only
            else ""
        )
    )
    with gr.Row(equal_height=False):
        with gr.Column():
            name = gr.Textbox(label="Voice name")
            files = gr.File(
                label="Recordings (wav, mp3, flac, ogg)",
                file_count="multiple",
                file_types=list(AUDIO_TYPES),
                type="filepath",
            )
            folder = gr.Textbox(label="…or a folder of recordings on this computer")
            with gr.Row():
                sample_rate = gr.Dropdown(
                    label="Sample rate", choices=list(SAMPLE_RATES), value=40000
                )
                f0_method = gr.Radio(
                    list(F0_METHODS), label="Pitch method", value="rmvpe"
                )
            epochs = gr.Slider(1, 1000, value=200, step=1, label="Epochs")
            batch_size = gr.Slider(
                1, 32, value=8, step=1, label="Batch size (lower it if memory runs out)"
            )
            save_every = gr.Slider(
                1, 100, value=10, step=1, label="Save a checkpoint every N epochs"
            )
            start_over = gr.Checkbox(
                label="Start over (delete earlier training of this voice)"
            )
            with gr.Row():
                start = gr.Button("Train", variant="primary")
                stop = gr.Button("Stop", variant="stop")
        with gr.Column():
            status = gr.Textbox(
                label="Status", lines=2, interactive=False, value=job.status
            )
            log = gr.Textbox(
                label="Log", lines=24, max_lines=24, interactive=False, autoscroll=True
            )

    outputs = [status, log]
    start.click(
        start_training,
        inputs=[
            name,
            files,
            folder,
            sample_rate,
            epochs,
            batch_size,
            f0_method,
            save_every,
            start_over,
        ],
        outputs=outputs,
        api_name="rvc_training_start",
    )
    stop.click(stop_training, outputs=outputs, api_name="rvc_training_stop")
    # the job runs on its own; an open page follows it
    gr.Timer(2).tick(
        training_status, outputs=outputs, api_name="rvc_training_status", show_progress="hidden"
    )
