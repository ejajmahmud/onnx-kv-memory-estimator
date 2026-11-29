"""Exact KV-cache VRAM footprint, GQA/MQA savings, and max concurrent batch size estimator."""
import math
from dataclasses import dataclass
from typing import Dict


class EstimatorError(ValueError):
    """Raised on invalid model architecture parameters, unsupported dtype, or invalid VRAM budget."""


DTYPE_BYTES: Dict[str, float] = {
    "fp32": 4.0,
    "fp16": 2.0,
    "bf16": 2.0,
    "fp8": 1.0,
    "int8": 1.0,
    "int4": 0.5,
}


@dataclass(frozen=True)
class ModelArchitecture:
    """Transformer attention geometry for KV-cache sizing."""
    name: str
    num_layers: int
    num_attention_heads: int
    num_kv_heads: int
    head_dim: int
    max_context_len: int = 131072

    def __post_init__(self) -> None:
        if not self.name:
            raise EstimatorError("Model name must be non-empty")
        for val in (self.num_layers, self.num_attention_heads, self.num_kv_heads, self.head_dim, self.max_context_len):
            if val <= 0:
                raise EstimatorError("All architecture dimensions must be positive")
        if self.num_attention_heads % self.num_kv_heads != 0:
            raise EstimatorError(
                f"num_attention_heads ({self.num_attention_heads}) must be divisible by num_kv_heads ({self.num_kv_heads})"
            )

    @property
    def gqa_group_size(self) -> int:
        return self.num_attention_heads // self.num_kv_heads


PRESET_MODELS: Dict[str, ModelArchitecture] = {
    "llama-3-8b": ModelArchitecture("llama-3-8b", num_layers=32, num_attention_heads=32, num_kv_heads=8, head_dim=128),
    "llama-3-70b": ModelArchitecture("llama-3-70b", num_layers=80, num_attention_heads=64, num_kv_heads=8, head_dim=128),
    "qwen-2.5-7b": ModelArchitecture("qwen-2.5-7b", num_layers=28, num_attention_heads=28, num_kv_heads=4, head_dim=128),
}


@dataclass(frozen=True)
class KvFootprintReport:
    """KV-cache memory footprint and GQA savings breakdown."""
    model_name: str
    kv_dtype: str
    batch_size: int
    seq_len: int
    bytes_per_token: float
    raw_bytes: int
    paged_bytes: int
    raw_mib: float
    raw_gb: float
    paged_gb: float
    mha_baseline_gb: float
    gqa_reduction_factor: float
    gqa_savings_pct: float


class KvMemoryEstimator:
    """Computes exact KV-cache VRAM footprints and max concurrent batch capacity."""

    @staticmethod
    def _dtype_size(kv_dtype: str) -> float:
        key = kv_dtype.lower()
        if key not in DTYPE_BYTES:
            raise EstimatorError(f"Unsupported kv_dtype {kv_dtype!r}; expected one of {sorted(DTYPE_BYTES)}")
        return DTYPE_BYTES[key]

    def kv_bytes_per_token(self, arch: ModelArchitecture, kv_dtype: str = "fp16") -> float:
        """Return KV-cache bytes per token across K and V tensors for all layers."""
        b = self._dtype_size(kv_dtype)
        return 2.0 * arch.num_layers * arch.num_kv_heads * arch.head_dim * b

    def estimate_footprint(
        self,
        arch: ModelArchitecture,
        batch_size: int,
        seq_len: int,
        kv_dtype: str = "fp16",
        page_block_size: int = 16,
    ) -> KvFootprintReport:
        """Calculate raw & PagedAttention-aligned KV VRAM footprint and GQA savings vs MHA."""
        if batch_size <= 0 or seq_len <= 0 or page_block_size <= 0:
            raise EstimatorError("batch_size, seq_len, and page_block_size must be positive")
        dtype_b = self._dtype_size(kv_dtype)
        bpt = self.kv_bytes_per_token(arch, kv_dtype)
        raw_bytes = int(math.ceil(bpt * batch_size * seq_len))

        aligned_seq = math.ceil(seq_len / page_block_size) * page_block_size
        paged_bytes = int(math.ceil(bpt * batch_size * aligned_seq))

        mha_bpt = 2.0 * arch.num_layers * arch.num_attention_heads * arch.head_dim * dtype_b
        mha_bytes = mha_bpt * batch_size * seq_len
        factor = arch.gqa_group_size
        savings_pct = (1.0 - (1.0 / factor)) * 100.0

        gib = 1024 ** 3
        mib = 1024 ** 2
        return KvFootprintReport(
            model_name=arch.name,
            kv_dtype=kv_dtype.lower(),
            batch_size=batch_size,
            seq_len=seq_len,
            bytes_per_token=bpt,
            raw_bytes=raw_bytes,
            paged_bytes=paged_bytes,
            raw_mib=round(raw_bytes / mib, 4),
            raw_gb=round(raw_bytes / gib, 6),
            paged_gb=round(paged_bytes / gib, 6),
            mha_baseline_gb=round(mha_bytes / gib, 6),
            gqa_reduction_factor=float(factor),
            gqa_savings_pct=round(savings_pct, 2),
        )

    def max_concurrent_batch(
        self,
        arch: ModelArchitecture,
        available_kv_vram_gb: float,
        seq_len: int,
        kv_dtype: str = "fp16",
        headroom_ratio: float = 0.05,
        page_block_size: int = 16,
    ) -> int:
        """Calculate maximum concurrent sequences fitting inside available_kv_vram_gb."""
        if available_kv_vram_gb <= 0 or seq_len <= 0 or page_block_size <= 0:
            raise EstimatorError("available_kv_vram_gb, seq_len, and page_block_size must be positive")
        if not (0.0 <= headroom_ratio < 1.0):
            raise EstimatorError("headroom_ratio must be in [0.0, 1.0)")

        usable_bytes = available_kv_vram_gb * (1024 ** 3) * (1.0 - headroom_ratio)
        single = self.estimate_footprint(
            arch, batch_size=1, seq_len=seq_len, kv_dtype=kv_dtype, page_block_size=page_block_size
        )
        return int(usable_bytes // single.paged_bytes)

    def compare_precisions(
        self,
        arch: ModelArchitecture,
        batch_size: int,
        seq_len: int,
        page_block_size: int = 16,
    ) -> Dict[str, KvFootprintReport]:
        """Compare KV footprint across all supported precisions."""
        return {
            dt: self.estimate_footprint(arch, batch_size, seq_len, kv_dtype=dt, page_block_size=page_block_size)
            for dt in ("fp32", "fp16", "fp8", "int4")
        }
