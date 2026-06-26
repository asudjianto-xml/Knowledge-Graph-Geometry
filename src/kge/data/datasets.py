"""Dataset loaders.

We keep loaders self-contained rather than depending on a heavyweight KGE
framework, because the book wants the reader to *see* the protocol: which files
are read, how the vocabulary is formed, what filtering means. Each loader returns
a :class:`~kge.data.triples.TripleFactory`.
"""
from __future__ import annotations

import os

from kge.data.triples import TripleFactory, read_triples_file

# Known on-disk locations. Datasets are not bundled with the package, so the
# root directory holding them is read from the ``KGE_DATA_HOME`` environment
# variable (a sensible local default is kept as a fallback). Any path can also
# be overridden per call via ``root=``.
_DATA_HOME = os.environ.get(
    "KGE_DATA_HOME", "/home/asudjianto/jupyterlab/ga-dag/data"
)
DATASET_PATHS: dict[str, str] = {
    "WN18RR": os.path.join(_DATA_HOME, "WN18RR"),
    "UMLS": os.path.join(_DATA_HOME, "UMLS"),
    "FB15k-237": os.path.join(_DATA_HOME, "FB15k-237"),
}

_SPLIT_FILES = {
    "train": ("train.txt",),
    "valid": ("valid.txt", "dev.txt"),
    "test": ("test.txt",),
}


def _find_split(root: str, split: str) -> str:
    for candidate in _SPLIT_FILES[split]:
        path = os.path.join(root, candidate)
        if os.path.exists(path):
            return path
    raise FileNotFoundError(
        f"Could not find the {split} file for dataset at {root!r}. "
        f"Looked for: {_SPLIT_FILES[split]}"
    )


def load_dataset(
    name: str,
    root: str | None = None,
    add_reciprocal: bool = False,
) -> TripleFactory:
    """Load a standard benchmark by name (e.g. ``"WN18RR"``).

    Pass ``root`` to point at a copy on disk if it is not in ``DATASET_PATHS``.
    """
    if root is None:
        if name not in DATASET_PATHS:
            raise KeyError(
                f"Unknown dataset {name!r}. Known: {sorted(DATASET_PATHS)}. "
                f"Pass root=... to load from an explicit directory."
            )
        root = DATASET_PATHS[name]

    train = read_triples_file(_find_split(root, "train"))
    valid = read_triples_file(_find_split(root, "valid"))
    test = read_triples_file(_find_split(root, "test"))
    return TripleFactory(
        train, valid, test, add_reciprocal=add_reciprocal, name=name
    )
