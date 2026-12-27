import json
import unittest
from unittest.mock import patch

from jitai_voice.llm import FallbackLLM, LLMUnavailable, OpenAICompatibleLLM


class StubLLM:
    def __init__(self, *, events=(), error=None):
        self.events = list(events)
        self.error = error
        self.calls = []

    async def stream(self, messages, tools=None, max_tokens=160):
        self.calls.append((messages, tools, max_tokens))
        if self.error:
            raise self.error
        for event in self.events:
            yield event


class LLMFallbackTests(unittest.IsolatedAsyncioTestCase):
    async def test_fallback_keeps_messages_and_tool_schema_identical(self):
        schema = [{"type": "function", "function": {
            "name": "create_task", "parameters": {"type": "object", "properties": {"description": {"type": "string"}}}
        }}]
        messages = [{"role": "user", "content": "Add a task to buy milk"}]
        call_event = {"choices": [{"delta": {"tool_calls": [{
            "index": 0, "id": "call-1", "type": "function",
            "function": {"name": "create_task", "arguments": '{"description":"buy milk"}'},
        }]}}]}
        primary = StubLLM(error=LLMUnavailable("connection refused"))
        fallback = StubLLM(events=[call_event])
        client = FallbackLLM(primary, fallback, cooldown_seconds=60)

        events = [event async for event in client.stream(messages, schema, max_tokens=220)]

        self.assertEqual(events, [call_event])
        self.assertIs(primary.calls[0][0], messages)
        self.assertIs(primary.calls[0][1], schema)
        self.assertIs(fallback.calls[0][0], messages)
        self.assertIs(fallback.calls[0][1], schema)
        self.assertEqual(fallback.calls[0][2], 220)

    async def test_cooldown_sends_next_turn_directly_to_fallback(self):
        primary = StubLLM(error=LLMUnavailable("connection refused"))
        fallback = StubLLM(events=[{"choices": [{"delta": {"content": "API answer"}}]}])
        client = FallbackLLM(primary, fallback, cooldown_seconds=60)

        await anext(client.stream([], []))
        await anext(client.stream([], []))

        self.assertEqual(len(primary.calls), 1)
        self.assertEqual(len(fallback.calls), 2)

    async def test_no_fallback_after_streamed_output_starts(self):
        class PartialThenFailure(StubLLM):
            async def stream(self, messages, tools=None, max_tokens=160):
                self.calls.append((messages, tools, max_tokens))
                yield {"choices": [{"delta": {"content": "Partial answer."}}]}
                raise LLMUnavailable("connection reset")

        primary = PartialThenFailure()
        fallback = StubLLM(events=[{"choices": [{"delta": {"content": "Second answer."}}]}])
        client = FallbackLLM(primary, fallback)

        with self.assertRaises(LLMUnavailable):
            _ = [event async for event in client.stream([], [])]
        self.assertEqual(fallback.calls, [])

    async def test_configuration_errors_do_not_trigger_fallback(self):
        primary = StubLLM(error=LLMUnavailable("HTTP 404 model missing", retryable=False))
        fallback = StubLLM(events=[{"choices": [{"delta": {"content": "API answer"}}]}])
        client = FallbackLLM(primary, fallback)

        with self.assertRaises(LLMUnavailable):
            _ = [event async for event in client.stream([], [])]
        self.assertEqual(fallback.calls, [])

    async def test_non_ollama_request_omits_think_option(self):
        class Response:
            def __enter__(self): return self
            def __exit__(self, *args): pass
            def __iter__(self):
                yield b'data: [DONE]\n'

        request_payloads = []
        user_agents = []
        def capture_request(request, timeout):
            request_payloads.append(json.loads(request.data.decode("utf-8")))
            user_agents.append(request.get_header("User-agent"))
            return Response()

        client = OpenAICompatibleLLM("https://api.groq.com/openai/v1", "test-model", "secret", think=None)
        with patch("jitai_voice.llm.urlopen", side_effect=capture_request):
            _ = [event async for event in client.stream([], [])]
        self.assertNotIn("think", request_payloads[0])
        self.assertEqual(user_agents, ["jitai-voice/0.1.0"])


if __name__ == "__main__":
    unittest.main()
