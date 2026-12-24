"""SFT data pipeline for the looped-Glimmer adapter (plan §2).

  pools.py      task pools and the bucket mix (math / logic / coding / agent-tool / retention)
  verifiers.py  deterministic checks: exact/sympy math, logic solvers, AST + subprocess code tests,
                structural validator for agent/tool traces
  teacher.py    DeepSeek V4.1 Flash supervisor client (JSON verdict accept|fix|reject)
  sampler.py    on-policy Glummer sampler client (:8011 OpenAI-compatible server)
  dedup.py      benchmark zero-contamination gate (loopedqwen BenchmarkDedup)
  build.py      CLI: pools -> sampler -> verifier -> teacher -> items.jsonl + dedup_report.json + run log
"""

from .dedup import BenchmarkDedup, norm_text, ngrams
from .verifiers import VerifierResult, verify
from .pools import TaskItem, bucket_counts, sample_tasks
from .teacher import TeacherClient, parse_verdict
from .sampler import SamplerClient, split_trace

__all__ = [
    "BenchmarkDedup",
    "norm_text",
    "ngrams",
    "VerifierResult",
    "verify",
    "TaskItem",
    "bucket_counts",
    "sample_tasks",
    "TeacherClient",
    "parse_verdict",
    "SamplerClient",
    "split_trace",
]
