"""Data package exports with optional datasets loaded lazily.

Importing an unrelated lightweight dataset helper must not require the HDF5
stack used only by M3CV.  The public M3CV names remain unchanged and are
resolved on first access.
"""

from importlib import import_module

__all__ = [
    "M3CVSubjectDataset",
    "build_label_mapping",
    "load_m3cv_metadata",
    "load_tensor_for_pca",
    "make_m3cv_subject_indices",
    "print_subject_summary",
    "select_subject_id_with_most_samples",
    "stratified_split_indices",
]


def __getattr__(name):
    if name in __all__:
        module = import_module("src.body.data.m3cv_subject_dataset")
        return getattr(module, name)
    raise AttributeError(name)
