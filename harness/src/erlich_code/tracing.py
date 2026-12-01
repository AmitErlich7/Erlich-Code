"""Recording one request as a trace and sending it to Respan."""

import json
import uuid
from datetime import datetime, timezone

import httpx

URL = "https://api.respan.ai/api/v1/traces/ingest"
TIMEOUT_SECONDS = 15
WORKFLOW = "erlich-request"


def now():
    return datetime.now(timezone.utc)


class Trace:
    """Spans for one request: the request, its model calls and their tool calls."""

    def __init__(self, model, request):
        self.id = uuid.uuid4().hex
        self.model = model
        self.root = self.span(None, "agent", WORKFLOW, request, now())
        self.spans = [self.root]

    def span(self, parent, log_type, name, given, started):
        return {
            "trace_unique_id": self.id,
            "span_unique_id": uuid.uuid4().hex,
            "span_parent_id": parent,
            "span_workflow_name": WORKFLOW,
            "span_name": name,
            "log_type": log_type,
            "input": given,
            "start_time": started.isoformat(),
        }

    def close(self, span, output, ok=True):
        ended = now()
        started = datetime.fromisoformat(span["start_time"])
        span["output"] = output
        span["status"] = "success" if ok else "error"
        span["timestamp"] = ended.isoformat()
        span["latency"] = (ended - started).total_seconds()

    def model_call(self, started, messages, reply=None, error=None):
        """Record a call and return its span ID, the parent of its tool calls."""
        span = self.span(
            self.root["span_unique_id"],
            "chat",
            "model call",
            json.dumps(messages),
            started,
        )
        span["model"] = self.model
        if reply is None:
            self.close(span, str(error), ok=False)
        else:
            if reply.output_tokens is not None:
                span["usage"] = {"completion_tokens": reply.output_tokens}
            if reply.cost is not None:
                span["cost"] = reply.cost
            self.close(span, json.dumps(reply.message))
        self.spans.append(span)
        return span["span_unique_id"]

    def tool_call(self, started, parent, call_id, name, arguments, result):
        given = json.dumps({"tool_call_id": call_id, "arguments": arguments})
        span = self.span(parent, "tool", name, given, started)
        self.close(span, result, ok=not result.startswith("Error:"))
        self.spans.append(span)

    def finish(self, summary, ok):
        self.close(self.root, summary, ok)

    def send(self, api_key, secrets=(), transport=None):
        """Send the spans. Return why it failed, or None."""
        body = json.dumps(self.spans)
        for secret in (api_key, *secrets):
            if secret:
                # Compare in the same escaped form the secret has inside JSON
                body = body.replace(json.dumps(secret)[1:-1], "[redacted]")
        headers = {
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
        }
        try:
            with httpx.Client(transport=transport, timeout=TIMEOUT_SECONDS) as client:
                response = client.post(URL, headers=headers, content=body)
        except httpx.HTTPError as error:
            return f"could not reach Respan: {error}"
        if not response.is_success:
            return f"Respan answered {response.status_code}"
        return None
