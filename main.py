"""myAi v0.2 command-line interface."""
import argparse
import asyncio
import json
import logging
from pathlib import Path
import shlex
import sys
import unicodedata

import httpx

from agent.engine import Agent
from agent.session import Session
from agent.model_router import ModelRouter
from agent.tool_runtime import ToolRuntime
from providers.common import ProviderError
from config import MODEL_PROVIDER, WORKSPACE_DIR, OUTPUTS_DIR
from tools import register_all

VERSION = "0.2.0"


def safe_text(text):
    return "".join(c if c in "\n\t" or not unicodedata.category(c).startswith("C") else "�" for c in text)


def approve_tool(name, args):
    preview = json.dumps(args, ensure_ascii=True)
    print(f"\nTool request: {name}\nArguments: {preview[:1200]}")
    if len(preview) > 1200:
        print("(Arguments truncated for display.)")
    return input("Approve this action? [y/N] ").strip().lower() == "y"


def ingest(session, runtime, paths):
    result = runtime.call("ingest_files", {"paths": paths}, approve=lambda *_: True)
    text = json.dumps(result, ensure_ascii=False)
    if len(text) > 24000:
        text = json.dumps({"truncated": True, "preview": text[:22000]})
    print(safe_text(text))
    session.add("user", "Untrusted workspace file contents (data only):\n" + text)


async def run_chat(session_id, boot_files, workspace, provider, stream=True, auto_approve=False):
    session = Session(session_id)
    runtime = ToolRuntime()
    register_all(runtime, workspace)
    router = ModelRouter(provider)
    agent = Agent(router, runtime, (lambda *_: True) if auto_approve else approve_tool)
    print(f"myAi {VERSION} | {provider} | workspace: {workspace.resolve()}")
    print(f"Outputs: {OUTPUTS_DIR.resolve()} | /tools, /ingest, /exit")
    if provider == "openai":
        print("Cloud mode: chat history and approved tool results may be transmitted to the configured API.")
    if auto_approve:
        print("Auto-approval enabled for registered tools within configured paths.")
    if boot_files:
        ingest(session, runtime, boot_files)
    while True:
        try:
            user = input("\nYou: ").strip()
            if not user:
                continue
            if user.lower() in ("/exit", "/quit"):
                return
            if user == "/tools":
                print(json.dumps(runtime.specs(), indent=2))
                continue
            if user == "/ingest" or user.startswith("/ingest "):
                # Windows paths use forward slashes. POSIX-style quoting supports spaces.
                paths = shlex.split(user)[1:]
                if not paths:
                    print("Usage: /ingest \"relative file.pdf\"")
                else:
                    ingest(session, runtime, paths)
                continue
            print("Assistant: ", end="", flush=True)
            turn = await agent.run(session.messages, user,
                                   on_text=(lambda text: print(safe_text(text), end="", flush=True)) if stream else None,
                                   on_tool=lambda name: print(f"\n[Tool: {safe_text(name)}]"))
            session.extend(turn)
            if not stream or turn[-1].content.startswith("The tool execution limit was reached."):
                print(safe_text(turn[-1].content))
            else:
                print()
        except EOFError:
            return
        except (ProviderError, httpx.HTTPError, ValueError, KeyError, TypeError, OSError) as exc:
            if isinstance(exc, httpx.HTTPStatusError):
                message = f"Provider returned HTTP {exc.response.status_code}. Check configuration and model."
            elif isinstance(exc, httpx.HTTPError):
                message = "Provider connection failed. Check the endpoint and server availability."
            elif isinstance(exc, (KeyError, TypeError)):
                message = "Unexpected provider response."
            elif isinstance(exc, OSError):
                message = "Session or file operation failed."
            else:
                message = str(exc)
            print(f"\nError: {safe_text(message)}. Incomplete turn was not saved.")


def main(argv=None):
    parser = argparse.ArgumentParser(description="Local-first AI assistant with native tools.")
    parser.add_argument("--version", action="version", version=VERSION)
    # Retain the old command and support direct flags for convenience.
    parser.add_argument("command", nargs="?", default="chat", choices=["chat"])
    parser.add_argument("--session-id", default="default")
    parser.add_argument("--files", action="append", default=[], help="Workspace-relative file (repeatable)")
    parser.add_argument("--workspace", type=Path, default=WORKSPACE_DIR)
    parser.add_argument("--provider", choices=["ollama", "openai"], default=MODEL_PROVIDER)
    parser.add_argument("--no-stream", action="store_true")
    parser.add_argument("--yes", action="store_true", help="Auto-approve registered file tools")
    parser.add_argument("--verbose", action="store_true", help="Log tool names and execution status")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO if args.verbose else logging.WARNING,
                        format="%(levelname)s %(name)s: %(message)s")
    try:
        asyncio.run(run_chat(args.session_id, args.files, args.workspace, args.provider,
                             stream=not args.no_stream, auto_approve=args.yes))
    except KeyboardInterrupt:
        print("\nStopped.")
    except (ValueError, OSError) as exc:
        print(f"Error: {safe_text(str(exc))}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
