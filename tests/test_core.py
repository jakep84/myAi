import asyncio
import json
import tempfile
import unittest
from pathlib import Path

import httpx

from agent.engine import Agent
from agent.session import Session
from agent.tool_runtime import ToolRuntime
from agent.types import ChatMessage, ToolCall
from providers.common import ProviderError
from providers.ollama_provider import OllamaProvider
from providers.openai_provider import OpenAIProvider
from tools import register_all


def allow(*_):
    return True


def deny(*_):
    return False


class FileAndRuntimeTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.workspace = self.root / "workspace"
        self.outputs = self.root / "outputs"
        self.runtime = ToolRuntime()
        register_all(self.runtime, self.workspace, self.outputs)

    def call(self, name, args, approve=allow):
        return self.runtime.call(name, args, approve=approve)

    def test_specs_and_arguments(self):
        spec = self.runtime.specs()[0]
        self.assertEqual(spec["type"], "function")
        self.assertEqual(spec["function"]["name"], "ingest_files")
        for args in ('{broken', [], {"name": "../outside", "data": 1},
                     {"name": "valid"}, {"name": "valid", "data": 1, "extra": True}):
            with self.subTest(args=args):
                self.assertIn("error", self.call("save_json", args))
        self.assertIn("error", self.call("unknown", {}))

    def test_denied_write(self):
        self.assertIn("error", self.call("save_json", {"name": "denied", "data": 1}, deny))
        self.assertFalse((self.outputs / "denied.json").exists())

    def test_output_no_overwrite(self):
        args = {"name": "result", "data": {"ok": True}}
        self.assertEqual(self.call("save_json", args)["filename"], "result.json")
        self.assertIn("error", self.call("save_json", {**args, "data": "changed"}))
        self.assertEqual(json.loads((self.outputs / "result.json").read_text()), {"ok": True})

    def test_file_paths_and_text(self):
        (self.workspace / "notes.txt").write_text("hello", encoding="utf-8")
        outside = self.root / "private.txt"
        outside.write_text("private")
        (self.workspace / ".env").write_text("private")
        result = self.call("ingest_files", {"paths": ["notes.txt", "../private.txt", str(outside), ".env"]})
        self.assertEqual(result["ingested"][0]["text"], "hello")
        self.assertTrue(all("error" in row for row in result["ingested"][1:]))
        self.assertNotIn("private", result["ingested"][1].get("text", ""))

    def test_symlink_paths(self):
        outside = self.root / "outside.txt"
        outside.write_text("private")
        try:
            (self.workspace / "link.txt").symlink_to(outside)
            (self.outputs / "link.json").symlink_to(outside)
        except (OSError, NotImplementedError):
            self.skipTest("Symlink creation not supported.")
        self.assertIn("error", self.call("ingest_files", {"paths": ["link.txt"]})["ingested"][0])
        self.assertIn("error", self.call("save_json", {"name": "link", "data": 1}))
        self.assertEqual(outside.read_text(), "private")

    def test_artifacts(self):
        from pypdf import PdfReader
        from PIL import Image
        for name, args, ext in [
            ("save_csv", {"name": "report", "rows": [{"value": "=1+1", "n": 3}]}, "csv"),
            ("save_pdf", {"name": "report", "text": "Here is a test " * 80}, "pdf"),
            ("save_chart", {"name": "report", "series": [1, 7, 2]}, "png"),
        ]:
            self.assertEqual(self.call(name, args)["filename"], "report." + ext)
        self.assertIn("'=1+1", (self.outputs / "report.csv").read_text(encoding="utf-8-sig"))
        self.assertIn("Here is a test", PdfReader(self.outputs / "report.pdf").pages[0].extract_text())
        with Image.open(self.outputs / "report.png") as image:
            self.assertEqual(image.size, (800, 400))

    def test_session_legacy_and_validation(self):
        d = self.root / "sessions"
        d.mkdir()
        (d / "legacy.json").write_text('[{"role":"user","content":"Hello"}]')
        session = Session("legacy", d)
        self.assertEqual(session.messages[0].content, "Hello")
        session.add("assistant", "World")
        self.assertEqual(Session("legacy", d).messages[-1].content, "World")
        for sid in ("../escape", "foo/bar", "/tmp/escape"):
            with self.assertRaises(ValueError):
                Session(sid, d)


class ProviderTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.runtime = ToolRuntime()
        register_all(self.runtime, self.root / "in", self.root / "out")

    async def test_openai_multi_step_loop(self):
        requests = []
        def handler(request):
            body = json.loads(request.content)
            requests.append(body)
            self.assertEqual(request.url.path, "/v1/chat/completions")
            self.assertEqual(len(body["tools"]), 5)
            i = len(requests)
            if i <= 2:
                if i == 2:
                    self.assertEqual(body["messages"][-1]["role"], "tool")
                    self.assertEqual(body["messages"][-1]["tool_call_id"], "call1")
                    self.assertEqual(json.loads(body["messages"][-1]["content"])["filename"], "first.json")
                message = {"role": "assistant", "content": None, "tool_calls": [
                    {"id": "call" + str(i), "type": "function", "function": {
                        "name": "save_json", "arguments": json.dumps({"name": ["first", "second"][i-1], "data": i})}}]}
                reason = "tool_calls"
            else:
                self.assertEqual(body["messages"][-1]["tool_call_id"], "call2")
                message, reason = {"role": "assistant", "content": "Both files created."}, "stop"
            return httpx.Response(200, json={"choices": [{"message": message, "finish_reason": reason}]})
        provider = OpenAIProvider(api_key="fake", transport=httpx.MockTransport(handler))
        agent = Agent(provider, self.runtime, allow)
        turn = await agent.run([], "Create two files")
        self.assertEqual(turn[-1].content, "Both files created.")
        self.assertEqual([m.role for m in turn], ["user", "assistant", "tool", "assistant", "tool", "assistant"])
        self.assertTrue((self.root / "out" / "second.json").exists())
        session = Session("demo", self.root / "sessions")
        session.extend(turn)
        self.assertEqual(Session("demo", self.root / "sessions").messages[2].tool_call_id, "call1")

    async def test_openai_stream_multiple_calls(self):
        events = [
            {"choices": [{"index": 0, "delta": {"content": "Working "}}]},
            {"choices": [{"index": 0, "delta": {"tool_calls": [
                {"index": 0, "id": "c1", "function": {"name": "save_json", "arguments": '{"name":'}},
                {"index": 1, "id": "c2", "function": {"name": "save_json", "arguments": '{"name":"b","data":2}'}}]}}]},
            {"choices": [{"index": 0, "delta": {"tool_calls": [
                {"index": 0, "function": {"arguments": '"a","data":1}'}}]}}]},
            {"choices": [{"index": 0, "delta": {}, "finish_reason": "tool_calls"}]}
        ]
        def handler(req):
            self.assertTrue(json.loads(req.content)["stream"])
            content = "".join("data: " + json.dumps(e) + "\n\n" for e in events) + "data: [DONE]\n\n"
            return httpx.Response(200, text=content)
        provider = OpenAIProvider(api_key="fake", transport=httpx.MockTransport(handler))
        pieces = []
        reply = await provider.chat([ChatMessage(role="user", content="run")], self.runtime.specs(), on_text=pieces.append)
        self.assertEqual(pieces, ["Working "])
        self.assertEqual([c.id for c in reply.tool_calls], ["c1", "c2"])
        self.assertEqual(json.loads(reply.tool_calls[0].arguments)["name"], "a")

    async def test_ollama_tool_loop(self):
        requests = []
        def handler(req):
            body = json.loads(req.content)
            self.assertEqual(req.url.path, "/api/chat")
            self.assertEqual(body["options"]["temperature"], 0.3)
            requests.append(body)
            if len(requests) == 1:
                message = {"role": "assistant", "content": "", "tool_calls": [
                    {"function": {"name": "save_json", "arguments": {"name": "ollama", "data": True}}}]}
            else:
                self.assertEqual(body["messages"][-1]["tool_name"], "save_json")
                self.assertEqual(body["messages"][-2]["tool_calls"][0]["function"]["arguments"]["name"], "ollama")
                message = {"role": "assistant", "content": "Saved."}
            return httpx.Response(200, json={"message": message, "done": True, "done_reason": "stop"})
        provider = OllamaProvider(transport=httpx.MockTransport(handler))
        result = await Agent(provider, self.runtime, allow).run([], "save a file")
        self.assertEqual(result[-1].content, "Saved.")

    async def test_ollama_stream(self):
        events = [{"message": {"content": "Hello ", "thinking": "private"}, "done": False},
                  {"message": {"content": "world"}, "done": False},
                  {"message": {"content": "", "tool_calls": [{"function": {"name": "save_json",
                    "arguments": {"name": "a", "data": 1}}}]}, "done": True, "done_reason": "stop"}]
        provider = OllamaProvider(transport=httpx.MockTransport(
            lambda _: httpx.Response(200, text="\n".join(json.dumps(e) for e in events))))
        pieces = []
        reply = await provider.chat([], self.runtime.specs(), on_text=pieces.append)
        self.assertEqual("".join(pieces), "Hello world")
        self.assertEqual(reply.tool_calls[0].name, "save_json")
        self.assertEqual(reply.thinking, "private")

    async def test_incomplete_streams_fail(self):
        for provider in (
            OpenAIProvider(api_key="fake", transport=httpx.MockTransport(lambda _: httpx.Response(
                200, text='data: {"choices":[{"delta":{"content":"partial"}}]}\n\n'))),
            OllamaProvider(transport=httpx.MockTransport(lambda _: httpx.Response(
                200, text='{"message":{"content":"partial"},"done":false}\n'))),
        ):
            with self.subTest(provider=type(provider).__name__):
                with self.assertRaises(ProviderError):
                    await provider.chat([], [], on_text=lambda _: None)

    async def test_bounded_loop(self):
        class Endless:
            async def chat(self, *_args, **_kwargs):
                return ChatMessage(role="assistant", tool_calls=[
                    ToolCall(name="save_json", arguments='{"name":"a","data":1}'),
                    ToolCall(name="save_json", arguments='{"name":"b","data":2}')])
        turn = await Agent(Endless(), self.runtime, allow, max_calls=1).run([], "run")
        self.assertTrue((self.root / "out" / "a.json").exists())
        self.assertFalse((self.root / "out" / "b.json").exists())
        self.assertIn("limit", turn[-1].content)
        self.assertIn("error", json.loads(turn[-2].content))


if __name__ == "__main__":
    unittest.main()
