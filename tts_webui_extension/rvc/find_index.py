import glob
import os


def find_index(model_file: str) -> str:
    """The .index that belongs to a model: the one in the model's folder, or "" when
    there is none or it cannot be told which one it is."""
    folder = os.path.dirname(model_file)
    indexes = sorted(glob.glob(os.path.join(glob.escape(folder), "*.index")))
    name = os.path.splitext(os.path.basename(model_file))[0].lower()
    # RVC training leaves "trained_*" next to the "added_*" index that conversion uses.
    for keep in (
        lambda f: name in f,
        lambda f: f.startswith("added_"),
    ):
        if len(indexes) > 1:
            narrowed = [i for i in indexes if keep(os.path.basename(i).lower())]
            indexes = narrowed or indexes
    return indexes[0] if len(indexes) == 1 else ""
