# RVC Training

Trains an RVC voice from your own recordings and saves it where the RVC extension looks for voices. The training itself is [Applio](https://github.com/IAHispano/Applio) (MIT), run at one pinned commit; see its [terms of use](https://github.com/IAHispano/Applio/blob/main/TERMS_OF_USE.md). Only train voices you have permission to use.

It is a separate extension from RVC because it needs its own Python and packages. Install "RVC Training" from the app's Extensions page, then open its engine page.

## Use

1. Give the voice a name, and upload recordings of **one** speaker (wav, mp3, flac, ogg) or give a folder that holds them. About 10 minutes of clean speech or singing or more is a good start.
2. Press **Train**. An NVIDIA GPU is strongly recommended; the CPU works but is very slow.
3. When it is ready, refresh the model list on the RVC page. The voice is in `data/models/rvc/checkpoints/<name>/`, with its `.index`.

- **Stop** ends the run. Press Train again with the same name to continue from the last checkpoint. To train longer later, raise Epochs.
- Stopping the engine or closing the app stops the training. Keep the page open during a run, so that the app does not treat the engine as idle.
- The first run downloads Applio and about 1 GB of models. A run keeps about 1.3 GB of checkpoints in `data/models/rvc_training/runs/<name>/`; delete it when you are done with the voice's training.

## Tests

```bash
pip install pytest psutil
python -m pytest tests
```

They run the job logic with fake steps. A real run needs the packages in `pyproject.toml`.
