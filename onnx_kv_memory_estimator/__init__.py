"""ONNX KV Memory Estimator: Exact KV-cache VRAM, GQA savings, and concurrency planning."""
from .core import (
    DTYPE_BYTES,
    PRESET_MODELS,
    EstimatorError,
    KvFootprintReport,
    KvMemoryEstimator,
    ModelArchitecture,
)
__version__ = "0.1.0"
