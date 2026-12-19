"""Wire-format helpers for the native provider APIs."""
import json
from agent.types import ChatMessage, ToolCall


class ProviderError(RuntimeError):
    pass


def arguments_string(value):
    return value if isinstance(value, str) else json.dumps(value, ensure_ascii=False)


def calls_from_wire(calls):
    result = []
    for call in calls or []:
        function = call["function"]
        fields = {"name": function["name"], "arguments": arguments_string(function.get("arguments", ""))}
        if call.get("id"):
            fields["id"] = call["id"]
        result.append(ToolCall(**fields))
    return result


def openai_message(message: ChatMessage):
    result = {"role": message.role, "content": message.content}
    if message.tool_calls:
        result["tool_calls"] = [
            {"id": call.id, "type": "function",
             "function": {"name": call.name, "arguments": call.arguments}}
            for call in message.tool_calls
        ]
    if message.role == "tool":
        result["tool_call_id"] = message.tool_call_id
    return result


def ollama_message(message: ChatMessage):
    result = {"role": message.role, "content": message.content}
    if message.thinking:
        result["thinking"] = message.thinking
    if message.tool_calls:
        calls = []
        for call in message.tool_calls:
            try:
                args = json.loads(call.arguments)
                if not isinstance(args, dict):
                    args = {}
            except ValueError:
                args = {}
            calls.append({"function": {"name": call.name, "arguments": args}})
        result["tool_calls"] = calls
    if message.role == "tool":
        result["tool_name"] = message.name
    return result


def check_openai_finish(reason):
    if reason not in ("stop", "tool_calls"):
        raise ProviderError(f"OpenAI returned an incomplete or unsupported response ({reason}).")
