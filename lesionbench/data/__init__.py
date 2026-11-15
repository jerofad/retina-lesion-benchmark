"""Data layer: raw-dataset indexing, manifests, preprocessing and the PyTorch dataset.

Pipeline::

    raw dataset folder --(DatasetSource.index)--> SampleRecords --(write_manifest)--> CSV
    CSV --(load_records)--> SampleRecords --(LesionSegmentationDataset)--> tensors
"""

from lesionbench.data.augment import build_train_augmentation
from lesionbench.data.dataset import LesionSegmentationDataset
from lesionbench.data.lesions import CORE_LESIONS, Lesion, parse_lesions
from lesionbench.data.manifest import load_records, read_manifest, write_manifest
from lesionbench.data.preprocess import FundusPreprocessor
from lesionbench.data.records import SampleRecord, Split
from lesionbench.data.sources import SOURCES, get_source
from lesionbench.data.splits import SplitPolicy

__all__ = [
    "CORE_LESIONS",
    "SOURCES",
    "FundusPreprocessor",
    "Lesion",
    "LesionSegmentationDataset",
    "SampleRecord",
    "Split",
    "SplitPolicy",
    "build_train_augmentation",
    "get_source",
    "load_records",
    "parse_lesions",
    "read_manifest",
    "write_manifest",
]
