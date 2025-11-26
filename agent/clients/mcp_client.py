from typing import Optional, Any

from mcp import ClientSession
from mcp.client.streamable_http import streamablehttp_client
from mcp.types import CallToolResult, TextContent


class MCPClient:
    """Client for interacting with an MCP-compliant server over streamable HTTP."""

    def __init__(self, server_url: str) -> None:
        self.server_url = server_url
        self.session: Optional[ClientSession] = None
        self._http_context = None
        self._session_context = None

    @classmethod
    async def create(cls, server_url: str) -> "MCPClient":
        """Factory wrapper that constructs and connects a client."""
        instance = cls(server_url)
        await instance.connect()
        return instance

    async def connect(self) -> None:
        """Establish the async HTTP stream and initialize MCP session."""
        self._http_context = streamablehttp_client(self.server_url)
        read_stream, write_stream, _ = await self._http_context.__aenter__()

        self._session_context = ClientSession(read_stream, write_stream)
        self.session = await self._session_context.__aenter__()

        init_result = await self.session.initialize()
        print(init_result.model_dump_json(indent=2))

    async def get_tools(self) -> list[dict[str, Any]]:
        """Return a list of tools exposed by the MCP server."""
        if not self.session:
            raise RuntimeError("Client not connected.")

        tools_response = await self.session.list_tools()
        tools = []
        for tool in tools_response.tools:
            tools.append(
                {
                    "type": "function",
                    "function": {
                        "name": tool.name,
                        "description": tool.description,
                        "parameters": tool.inputSchema,
                    },
                }
            )
        return tools

    async def call_tool(self, tool_name: str, tool_args: dict[str, Any]):
        """Invoke a tool on the MCP server and return text result."""
        if not self.session:
            raise RuntimeError("Client not connected.")

        print(f"    Calling `{tool_name}` with args: {tool_args}")

        call_result: CallToolResult = await self.session.call_tool(tool_name, tool_args)
        content = call_result.content

        print(f"    ⚙️  Raw content: {content}\n")

        if isinstance(content, TextContent):
            return content.text

        return content
