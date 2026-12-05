import io
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import gpu_panel


METRICS = """
# HELP vllm:generation_tokens_total Generated tokens.
vllm:generation_tokens_total{engine="0",model_name="example-model"} 120
vllm:prompt_tokens_total{engine="0",model_name="example-model"} 1000
vllm:prompt_tokens_by_source_total{source="local_compute"} 700
vllm:prompt_tokens_by_source_total{source="local_cache_hit"} 200
vllm:prompt_tokens_by_source_total{source="external_kv_transfer"} 100
vllm:num_requests_running{engine="0"} 2
vllm:num_requests_waiting{engine="0"} 1
vllm:kv_cache_usage_perc{engine="0"} 0.25
vllm:cache_config_info{kv_cache_size_tokens="1000000",kv_cache_max_concurrency="1.9",cache_dtype="fp8"} 1
vllm:time_to_first_token_seconds_sum{engine="0"} 3
vllm:time_to_first_token_seconds_count{engine="0"} 4
vllm:spec_decode_num_draft_tokens_total{engine="0"} 100
vllm:spec_decode_num_accepted_tokens_total{engine="0"} 36
"""


class VllmSamplerTest(unittest.TestCase):
    def make_sampler(self, responses):
        sampler = gpu_panel.VllmSampler("http://127.0.0.1:8000", max_num_seqs=4)

        def urlopen(url, timeout):
            if url.endswith("/v1/models"):
                return io.BytesIO(b'{"data":[{"id":"example-model","max_model_len":524288}]}')
            return io.BytesIO(next(responses).encode())

        return sampler, urlopen

    def test_capacity_cache_and_history(self):
        sampler, urlopen = self.make_sampler(iter([METRICS]))
        with patch("gpu_panel.urllib.request.urlopen", side_effect=urlopen):
            report = sampler.sample()
        self.assertEqual(report["context_limit"], 524288)
        self.assertEqual(report["max_num_seqs"], 4)
        self.assertEqual(report["kv_pool_tokens"], 1000000)
        self.assertEqual(report["kv_max_concurrency"], 1.9)
        self.assertEqual(report["running"], 2)
        self.assertEqual(report["waiting"], 1)
        self.assertEqual(report["prefix_cache_hit_pct"], 30)
        self.assertEqual(report["eng_ttft_mean"], 0.75)
        self.assertEqual(report["spec_acceptance_pct"], 36)
        counters = sampler.history_counters()
        self.assertEqual((counters["pt"], counters["ct"]), (700, 300))
        self.assertEqual(counters["gt"], 120)

    def test_rates_on_counter_restart(self):
        next_text = METRICS.replace('model_name="example-model"} 120', 'model_name="example-model"} 200')
        restart = METRICS.replace('model_name="example-model"} 120', 'model_name="example-model"} 5')
        sampler, urlopen = self.make_sampler(iter([METRICS, next_text, restart]))
        with patch("gpu_panel.urllib.request.urlopen", side_effect=urlopen):
            with patch("gpu_panel.time.monotonic", side_effect=[2, 4, 6]):
                first, second, third = (sampler.sample() for _ in range(3))
        self.assertIsNone(first["tot_recent_tps"])
        self.assertEqual(second["tot_recent_tps"], 40)
        self.assertIsNone(third["tot_recent_tps"])


if __name__ == "__main__":
    unittest.main()
