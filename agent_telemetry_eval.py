"""
TraceRoot AI Agent Telemetry & Latency Evaluation Example
Demonstrates structured span tracing, latency bottleneck detection,
and automated root-cause tagging for multi-step AI agent pipelines.
"""
import time
import functools
from dataclasses import dataclass, field
from typing import List, Dict, Any

@dataclass
class TraceSpan:
    name: str
    start_ms: float
    end_ms: float = 0.0
    status: str = "OK"
    metadata: Dict[str, Any] = field(default_factory=dict)

    @property
    def duration_ms(self) -> float:
        return round(self.end_ms - self.start_ms, 3)

class AgentTraceSession:
    def __init__(self, session_id: str, latency_threshold_ms: float = 150.0):
        self.session_id = session_id
        self.latency_threshold_ms = latency_threshold_ms
        self.spans: List[TraceSpan] = []

    def trace_step(self, step_name: str):
        def decorator(func):
            @functools.wraps(func)
            def wrapper(*args, **kwargs):
                span = TraceSpan(name=step_name, start_ms=time.perf_counter() * 1000.0)
                try:
                    result = func(*args, **kwargs)
                    span.end_ms = time.perf_counter() * 1000.0
                    if span.duration_ms > self.latency_threshold_ms:
                        span.status = "WARN_HIGH_LATENCY"
                    self.spans.append(span)
                    return result
                except Exception as exc:
                    span.end_ms = time.perf_counter() * 1000.0
                    span.status = f"ERROR: {type(exc).__name__}"
                    self.spans.append(span)
                    raise
            return wrapper
        return decorator

    def summary(self) -> Dict[str, Any]:
        bottlenecks = [s.name for s in self.spans if s.status != "OK"]
        return {
            "session_id": self.session_id,
            "total_steps": len(self.spans),
            "bottlenecks": bottlenecks,
            "spans": [
                {"step": s.name, "ms": s.duration_ms, "status": s.status}
                for s in self.spans
            ],
        }

if __name__ == "__main__":
    tracer = AgentTraceSession(session_id="eval-run-001", latency_threshold_ms=50.0)

    @tracer.trace_step("retrieve_context")
    def retrieve():
        time.sleep(0.02)
        return ["doc_1", "doc_2"]

    @tracer.trace_step("llm_reasoning")
    def reason(docs):
        time.sleep(0.07)
        return f"Analyzed {len(docs)} sources"

    docs = retrieve()
    _ = reason(docs)
    print(tracer.summary())
