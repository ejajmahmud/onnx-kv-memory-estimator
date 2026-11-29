"""CLI for ONNX KV Memory Estimator."""
import argparse
import json
from dataclasses import asdict
from typing import List, Optional
from .core import PRESET_MODELS, KvMemoryEstimator


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Estimate KV-cache VRAM footprint and max concurrent batch size")
    parser.add_argument("--preset", default="llama-3-8b", choices=sorted(PRESET_MODELS), help="Model architecture preset")
    parser.add_argument("--batch-size", type=int, default=8, help="Batch size")
    parser.add_argument("--seq-len", type=int, default=8192, help="Sequence length")
    parser.add_argument("--dtype", default="fp16", help="KV precision (fp32/fp16/bf16/fp8/int8/int4)")
    parser.add_argument("--vram-gb", type=float, default=16.0, help="Available KV VRAM in GiB")
    args = parser.parse_args(argv)

    arch = PRESET_MODELS[args.preset]
    est = KvMemoryEstimator()
    report = est.estimate_footprint(arch, batch_size=args.batch_size, seq_len=args.seq_len, kv_dtype=args.dtype)
    max_batch = est.max_concurrent_batch(arch, available_kv_vram_gb=args.vram_gb, seq_len=args.seq_len, kv_dtype=args.dtype)
    print(json.dumps({"footprint": asdict(report), "max_concurrent_batch": max_batch}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
