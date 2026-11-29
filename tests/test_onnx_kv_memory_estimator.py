import io
import json
import unittest
from contextlib import redirect_stdout
from onnx_kv_memory_estimator import (
    PRESET_MODELS,
    EstimatorError,
    KvMemoryEstimator,
    ModelArchitecture,
)
from onnx_kv_memory_estimator.cli import main as cli_main


class TestOnnxKvMemoryEstimator(unittest.TestCase):
    def test_exact_kv_bytes_per_token_and_gqa_savings(self):
        # Llama-3-8B: 2 * 32 layers * 8 kv_heads * 128 head_dim * 2 bytes = 131,072 bytes/token (128 KiB)
        arch = PRESET_MODELS["llama-3-8b"]
        est = KvMemoryEstimator()
        self.assertEqual(est.kv_bytes_per_token(arch, "fp16"), 131072.0)
        rep = est.estimate_footprint(arch, batch_size=1, seq_len=8192, kv_dtype="fp16")
        self.assertEqual(rep.raw_bytes, 131072 * 8192)  # exactly 1 GiB
        self.assertEqual(rep.raw_gb, 1.0)
        self.assertEqual(rep.mha_baseline_gb, 4.0)
        self.assertEqual(rep.gqa_savings_pct, 75.0)

    def test_precision_scaling_fp16_fp8_int4(self):
        arch = PRESET_MODELS["llama-3-8b"]
        est = KvMemoryEstimator()
        comp = est.compare_precisions(arch, batch_size=4, seq_len=4096)
        self.assertEqual(comp["fp16"].raw_bytes, comp["fp8"].raw_bytes * 2)
        self.assertEqual(comp["fp8"].raw_bytes, comp["int4"].raw_bytes * 2)
        self.assertEqual(comp["fp32"].raw_bytes, comp["fp16"].raw_bytes * 2)

    def test_max_concurrent_batch_and_paged_alignment(self):
        arch = PRESET_MODELS["llama-3-8b"]
        est = KvMemoryEstimator()
        # 1 seq @ 8192 FP16 = 1 GiB; with 16 GiB & 5% headroom (15.2 GiB) -> 15 concurrent
        max_b = est.max_concurrent_batch(arch, available_kv_vram_gb=16.0, seq_len=8192, kv_dtype="fp16", headroom_ratio=0.05)
        self.assertEqual(max_b, 15)
        # Non-block-aligned seq_len=17 pads up to 32 in paged_bytes
        rep = est.estimate_footprint(arch, batch_size=1, seq_len=17, kv_dtype="fp16", page_block_size=16)
        self.assertGreater(rep.paged_bytes, rep.raw_bytes)
        self.assertEqual(rep.paged_bytes, int(rep.bytes_per_token * 32))

    def test_validation_errors(self):
        with self.assertRaises(EstimatorError):
            ModelArchitecture("bad-gqa", num_layers=32, num_attention_heads=32, num_kv_heads=5, head_dim=128)
        est = KvMemoryEstimator()
        with self.assertRaises(EstimatorError):
            est.estimate_footprint(PRESET_MODELS["llama-3-8b"], batch_size=1, seq_len=128, kv_dtype="fp4")
        with self.assertRaises(EstimatorError):
            est.max_concurrent_batch(PRESET_MODELS["llama-3-8b"], available_kv_vram_gb=-1.0, seq_len=128)

    def test_cli_main_outputs_footprint_and_concurrency(self):
        buf = io.StringIO()
        with redirect_stdout(buf):
            rc = cli_main(["--preset", "llama-3-8b", "--batch-size", "8", "--seq-len", "8192", "--dtype", "fp8", "--vram-gb", "16"])
        self.assertEqual(rc, 0)
        data = json.loads(buf.getvalue())
        self.assertEqual(data["footprint"]["raw_gb"], 4.0)
        self.assertEqual(data["max_concurrent_batch"], 30)


if __name__ == "__main__":
    unittest.main()
