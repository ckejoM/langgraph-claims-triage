from opentelemetry import trace
from opentelemetry.sdk.resources import Resource
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import ConsoleSpanExporter, SimpleSpanProcessor

TRACER_NAME = "langgraph-claims-triage"

def setup_tracing() -> None:
    provider = TracerProvider(resource=Resource.create({"service.name": TRACER_NAME}))
    provider.add_span_processor(SimpleSpanProcessor(ConsoleSpanExporter()))
    trace.set_tracer_provider(provider)

def get_tracer():
    return trace.get_tracer(TRACER_NAME)

def traced_node(name: str, fn):
    def wrapped(state):
        with get_tracer().start_as_current_span(f"node.{name}") as span:
            span.set_attribute("triage.step_in", state.get("steps", 0))
            out = fn(state)
            if isinstance(out, dict):
                if "steps" in out:
                    span.set_attribute("triage.step_out", out["steps"])
                if "decision" in out:
                    span.set_attribute("triage.decision", out["decision"].action)
            return out
    return wrapped