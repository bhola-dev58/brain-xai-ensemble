"""
src/metrics.py
==============
Lightweight, zero-dependency Prometheus exposition metrics collector.

Uses bisect.bisect_left over sorted latency bounds for O(log B) histogram
bucket recording and a single lock-protected dictionary store.
"""

from bisect import bisect_left
from collections import defaultdict
import threading
from typing import Dict, Tuple

from src.cache import inference_cache


LATENCY_BUCKETS: Tuple[float, ...] = (0.05, 0.1, 0.25, 0.5, 1.0, 2.5, 5.0, 10.0)


class MetricsRegistry:
    """Thread-safe Prometheus metrics store."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._http_requests: Dict[Tuple[str, str, str], int] = defaultdict(int)
        self._http_bucket_counts = [0] * (len(LATENCY_BUCKETS) + 1)  # +1 for +Inf
        self._http_duration_sum = 0.0
        self._http_duration_count = 0
        self._inference_outcomes: Dict[str, int] = defaultdict(int)
        self._predictions_by_class: Dict[str, int] = defaultdict(int)
        self._rate_limit_rejections = 0

    def record_http(self, method: str, path: str, status_code: int, duration_seconds: float) -> None:
        idx = bisect_left(LATENCY_BUCKETS, max(0.0, duration_seconds))
        with self._lock:
            self._http_requests[(method, path, str(status_code))] += 1
            self._http_bucket_counts[idx] += 1
            self._http_duration_sum += max(0.0, duration_seconds)
            self._http_duration_count += 1

    def record_inference_outcome(self, outcome: str, class_name: str = "") -> None:
        with self._lock:
            self._inference_outcomes[outcome] += 1
            if class_name:
                self._predictions_by_class[class_name] += 1

    def record_rate_limit_rejection(self) -> None:
        with self._lock:
            self._rate_limit_rejections += 1

    def reset(self) -> None:
        with self._lock:
            self._http_requests.clear()
            self._http_bucket_counts = [0] * (len(LATENCY_BUCKETS) + 1)
            self._http_duration_sum = 0.0
            self._http_duration_count = 0
            self._inference_outcomes.clear()
            self._predictions_by_class.clear()
            self._rate_limit_rejections = 0

    def render_prometheus(self) -> str:
        """Formats metrics in standard Prometheus text exposition format (0.0.4)."""
        cache_stats = inference_cache.stats()
        lines = [
            "# HELP braintumorxai_http_requests_total Total HTTP requests processed.",
            "# TYPE braintumorxai_http_requests_total counter",
        ]
        with self._lock:
            for (method, path, status), count in sorted(self._http_requests.items()):
                lines.append(
                    f'braintumorxai_http_requests_total{{method="{method}",path="{path}",status="{status}"}} {count}'
                )

            lines.extend([
                "# HELP braintumorxai_http_request_duration_seconds HTTP request latency histogram.",
                "# TYPE braintumorxai_http_request_duration_seconds histogram",
            ])
            cumulative = 0
            for i, bound in enumerate(LATENCY_BUCKETS):
                cumulative += self._http_bucket_counts[i]
                lines.append(
                    f'braintumorxai_http_request_duration_seconds_bucket{{le="{bound}"}} {cumulative}'
                )
            cumulative += self._http_bucket_counts[-1]
            lines.append(f'braintumorxai_http_request_duration_seconds_bucket{{le="+Inf"}} {cumulative}')
            lines.append(f"braintumorxai_http_request_duration_seconds_sum {self._http_duration_sum:.6f}")
            lines.append(f"braintumorxai_http_request_duration_seconds_count {self._http_duration_count}")

            lines.extend([
                "# HELP braintumorxai_inference_requests_total Inference requests by outcome.",
                "# TYPE braintumorxai_inference_requests_total counter",
            ])
            for outcome, count in sorted(self._inference_outcomes.items()):
                lines.append(f'braintumorxai_inference_requests_total{{outcome="{outcome}"}} {count}')

            lines.extend([
                "# HELP braintumorxai_inference_predictions_total Completed predictions by tumor class.",
                "# TYPE braintumorxai_inference_predictions_total counter",
            ])
            for cls_name, count in sorted(self._predictions_by_class.items()):
                lines.append(f'braintumorxai_inference_predictions_total{{class_name="{cls_name}"}} {count}')

            lines.extend([
                "# HELP braintumorxai_rate_limit_rejections_total Total HTTP 429 rate-limit rejections.",
                "# TYPE braintumorxai_rate_limit_rejections_total counter",
                f"braintumorxai_rate_limit_rejections_total {self._rate_limit_rejections}",
            ])

        lines.extend([
            "# HELP braintumorxai_cache_entries Current cached inference payload count.",
            "# TYPE braintumorxai_cache_entries gauge",
            f"braintumorxai_cache_entries {cache_stats['size']}",
            "# HELP braintumorxai_cache_hits_total SHA-256 inference cache hits.",
            "# TYPE braintumorxai_cache_hits_total counter",
            f"braintumorxai_cache_hits_total {cache_stats['hits']}",
            "# HELP braintumorxai_cache_misses_total SHA-256 inference cache misses.",
            "# TYPE braintumorxai_cache_misses_total counter",
            f"braintumorxai_cache_misses_total {cache_stats['misses']}",
        ])
        return "\n".join(lines) + "\n"


metrics_registry = MetricsRegistry()
