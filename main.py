# main.py
import asyncio, json
from typing import Optional, List
import typer
from rich.console import Console
from rich.panel import Panel

from agent.session import Session
from agent.model_router import ModelRouter
from agent.tool_runtime import ToolRuntime
from tools import register_all

app = typer.Typer(no_args_is_help=True)
console = Console()

def info(msg: str):
    console.print(Panel(msg, title="AI Agent", subtitle="CLI", expand=False))

@app.command()  # registers the 'chat' subcommand
def chat(
    session_id: str = typer.Option("default", help="Session name to load/save"),
    files: Optional[List[str]] = typer.Option(None, help="Paths to ingest at start"),
):
    """Start an interactive chat loop. Inside the loop:
       /tools  – list tools
       /ingest – ingest files (PDF/CSV/images)
       /exit   – quit
    """
    asyncio.run(run_chat(session_id, files or []))

async def run_chat(session_id: str, boot_files: List[str]):
    session = Session(session_id=session_id)
    tools = ToolRuntime()
    register_all(tools)
    router = ModelRouter()

    info("Welcome! Type your message. Use /tools, /ingest, /exit.")
    if boot_files:
        r = tools.call("ingest_files", {"paths": boot_files})
        session.add("user", f"(system ingested files) {json.dumps(r)[:5000]}")
        console.print("[green]Ingested files at start.[/green]")

    while True:
        user = console.input("[bold cyan]You[/bold cyan]: ").strip()
        if not user:
            continue
        if user.lower() in ("/exit", "/quit"):
            break
        if user.lower().startswith("/tools"):
            console.print_json(data=tools.specs()); continue
        if user.lower().startswith("/ingest"):
            parts = user.split()
            paths = parts[1:] if len(parts) > 1 else []
            r = tools.call("ingest_files", {"paths": paths})
            console.print_json(data=r)
            session.add("user", f"(ingest) {json.dumps(r)[:5000]}")
            continue

        session.add("user", user)

        msg_list = [m for m in session.messages]
        tool_specs = tools.specs()
        model_reply = await router.chat(session, msg_list, tool_specs)

        if isinstance(model_reply, dict) and "tool_call" in model_reply:
            call = model_reply["tool_call"]
            name = call.get("name")
            args = call.get("arguments", {})
            result = tools.call(name, args)
            session.add("assistant", f"[TOOL {name} RESULT]\n{json.dumps(result)[:5000]}")
            console.print("[magenta]# Tool executed:[/magenta] ", name)
            console.print_json(data=result)
            summary = await router.chat(session, [*msg_list, {"role":"assistant","content": json.dumps(result)}], tool_specs)
            text = summary.get("content","") if isinstance(summary, dict) else str(summary)
            session.add("assistant", text)
            console.print(Panel(text, title="Assistant"))
        else:
            text = model_reply.get("content","") if isinstance(model_reply, dict) else str(model_reply)
            session.add("assistant", text)
            console.print(Panel(text, title="Assistant"))

if __name__ == "__main__":
    app()
