import asyncio
import json
import os

from agent.clients.custom_mcp_client import CustomMCPClient
from agent.clients.dial_client import DialClient
from agent.clients.mcp_client import MCPClient
from agent.models.message import Message, Role


async def _gather_tools(
    client: MCPClient | CustomMCPClient,
    tools: list[dict],
    tool_name_client_map: dict[str, MCPClient | CustomMCPClient],
) -> None:
    """Fetch tools from a given client and extend the shared tool list + mapping."""
    client_tools = await client.get_tools()
    for tool in client_tools:
        tools.append(tool)
        name = tool.get("function", {}).get("name")
        if name:
            tool_name_client_map[name] = client
        print(json.dumps(tool, indent=2))


async def main() -> None:
    tools: list[dict] = []
    tool_name_client_map: dict[str, MCPClient | CustomMCPClient] = {}

    # Local UMS MCP server (your FastAPI/uvicorn instance)
    ums_client = await MCPClient.create("http://localhost:8006/mcp")
    await _gather_tools(ums_client, tools, tool_name_client_map)

    # Remote Fetch MCP server (hosted)
    fetch_client = await CustomMCPClient.create("https://remote.mcpservers.org/fetch/mcp")
    await _gather_tools(fetch_client, tools, tool_name_client_map)

    dial_client = DialClient(
        api_key=os.getenv("DIAL_API_KEY"),
        endpoint="https://ai-proxy.lab.epam.com",
        tools=tools,
        tool_name_client_map=tool_name_client_map,
    )

    history: list[Message] = [
        Message(
            role=Role.SYSTEM,
            content="You are an advanced AI agent. Use MCP tools when they are useful to help the user.",
        )
    ]

    print("MCP-based Agent is ready. Type your query or 'exit' to quit.")
    while True:
        user_text = input("\n> ").strip()
        if user_text.lower() == "exit":
            break

        history.append(Message(role=Role.USER, content=user_text))
        reply = await dial_client.get_completion(history)
        history.append(reply)


if __name__ == "__main__":
    asyncio.run(main())

# Scenario to try:
# "Check if Arkadiy Dobkin is present as a user; if not, search information about him on the web and add him."
