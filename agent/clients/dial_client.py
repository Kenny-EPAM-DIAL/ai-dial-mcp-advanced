import json
from collections import defaultdict
from typing import Any

from openai import AsyncAzureOpenAI

from agent.clients.custom_mcp_client import CustomMCPClient
from agent.clients.mcp_client import MCPClient
from agent.models.message import Message, Role


class DialClient:
    """Thin wrapper around DIAL/OpenAI client with MCP tool integration."""

    def __init__(
        self,
        api_key: str,
        endpoint: str,
        tools: list[dict[str, Any]],
        tool_name_client_map: dict[str, MCPClient | CustomMCPClient],
    ) -> None:
        self.tools = tools
        self.tool_name_client_map = tool_name_client_map
        self.openai = AsyncAzureOpenAI(
            api_key=api_key,
            azure_endpoint=endpoint,
            api_version="",  # handled by DIAL gateway
        )

    @staticmethod
    def _merge_tool_deltas(tool_deltas: list[Any]) -> list[dict[str, Any]]:
        """Reassemble streaming tool-call chunks into full tool-call objects."""
        merged: dict[int, dict[str, Any]] = defaultdict(
            lambda: {"id": None, "function": {"name": None, "arguments": ""}, "type": None},
        )

        for delta in tool_deltas:
            idx = delta.index
            entry = merged[idx]
            if delta.id:
                entry["id"] = delta.id
            if delta.function.name:
                entry["function"]["name"] = delta.function.name
            if delta.function.arguments:
                entry["function"]["arguments"] += delta.function.arguments
            if delta.type:
                entry["type"] = delta.type

        return list(merged.values())

    async def _stream_completion(self, messages: list[Message]) -> Message:
        """Stream assistant reply and collect any tool call instructions."""
        stream = await self.openai.chat.completions.create(
            model="gpt-4o",
            messages=[m.to_dict() for m in messages],
            tools=self.tools,
            temperature=0.0,
            stream=True,
        )

        text_buffer = ""
        tool_deltas: list[Any] = []

        print("🤖: ", end="", flush=True)

        async for chunk in stream:
            delta = chunk.choices[0].delta

            if delta.content:
                print(delta.content, end="", flush=True)
                text_buffer += delta.content

            if delta.tool_calls:
                tool_deltas.extend(delta.tool_calls)

        print()
        return Message(
            role=Role.AI,
            content=text_buffer,
            tool_calls=self._merge_tool_deltas(tool_deltas) if tool_deltas else [],
        )

    async def get_completion(self, messages: list[Message]) -> Message:
        """Main entrypoint: run model, execute tools if any, recurse if needed."""
        ai_msg = await self._stream_completion(messages)

        if ai_msg.tool_calls:
            messages.append(ai_msg)
            await self._execute_tools(ai_msg, messages)
            return await self.get_completion(messages)

        return ai_msg

    async def _execute_tools(self, ai_message: Message, messages: list[Message]) -> None:
        """Execute each requested tool and append its output as a TOOL message."""
        for call in ai_message.tool_calls or []:
            tool_name = call["function"]["name"]
            raw_args = call["function"]["arguments"]

            try:
                args = json.loads(raw_args) if raw_args else {}
            except json.JSONDecodeError:
                args = {}
            try:
                client = self.tool_name_client_map.get(tool_name)
                if not client:
                    raise RuntimeError(f"Unable to call {tool_name}: MCP client not found.")

                result = await client.call_tool(tool_name, args)

                messages.append(
                    Message(
                        role=Role.TOOL,
                        content=str(result),
                        tool_call_id=call["id"],
                    ),
                )
            except Exception as exc:
                err = f"Error while calling {tool_name}: {exc}"
                print(err)
                messages.append(
                    Message(
                        role=Role.TOOL,
                        content=err,
                        tool_call_id=call["id"],
                    ),
                )
