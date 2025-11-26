import asyncio
import uuid

from mcp_server.models.request import MCPRequest
from mcp_server.models.response import MCPResponse, ErrorResponse
from mcp_server.tools.users.create_user_tool import CreateUserTool
from mcp_server.tools.users.delete_user_tool import DeleteUserTool
from mcp_server.tools.users.get_user_by_id_tool import GetUserByIdTool
from mcp_server.tools.users.search_users_tool import SearchUsersTool
from mcp_server.tools.users.update_user_tool import UpdateUserTool
from mcp_server.tools.users.user_client import UserClient


class MCPSession:
    """Lightweight session holder used by MCPServer."""

    def __init__(self, session_id: str) -> None:
        self.session_id = session_id
        self.ready_for_operation: bool = False
        loop = asyncio.get_event_loop()
        self.created_at: float = loop.time()
        self.last_activity: float = self.created_at


class MCPServer:
    """Implements MCP tools/list and tools/call over a user service."""

    def __init__(self) -> None:
        self.protocol_version: str = "2024-11-05"
        self.server_info: dict[str, str] = {
            "name": "custom-ums-mcp-server",
            "version": "1.0.0",
        }
        self.sessions: dict[str, MCPSession] = {}
        self.tools: dict[str, object] = {}
        self._register_tools()

    def _register_tools(self) -> None:
        """Instantiate and register all UMS-related tools."""
        user_client = UserClient()
        tool_instances = [
            GetUserByIdTool(user_client),
            SearchUsersTool(user_client),
            CreateUserTool(user_client),
            UpdateUserTool(user_client),
            DeleteUserTool(user_client),
        ]
        for tool in tool_instances:
            self.tools[tool.name] = tool

    def _negotiate_protocol_version(self, client_version: str) -> str:
        """Return supported version closest to client's request."""
        supported_versions = {"2024-11-05"}
        return client_version if client_version in supported_versions else self.protocol_version

    def get_session(self, session_id: str) -> MCPSession | None:
        """Lookup an existing MCP session and refresh its activity timestamp."""
        session = self.sessions.get(session_id)
        if session is not None:
            session.last_activity = asyncio.get_event_loop().time()
        return session

    def handle_initialize(self, request: MCPRequest) -> tuple[MCPResponse, str]:
        """Create a new session and return MCP initialize response."""
        new_session_id = uuid.uuid4().hex
        session = MCPSession(new_session_id)
        self.sessions[new_session_id] = session

        raw_version = request.params.get("protocolVersion") if request.params else self.protocol_version
        protocol_version = self._negotiate_protocol_version(raw_version)

        response = MCPResponse(
            id=request.id,
            result={
                "protocolVersion": protocol_version,
                "capabilities": {
                    "tools": {"listChanged": True},
                    "resources": None,
                    "prompts": None,
                },
                "serverInfo": self.server_info,
            },
        )
        return response, new_session_id

    def handle_tools_list(self, request: MCPRequest) -> MCPResponse:
        """Return the list of registered tools in MCP format."""
        tools_list = [tool.to_mcp_tool() for tool in self.tools.values()]
        return MCPResponse(
            id=request.id,
            result={"tools": tools_list},
        )

    async def handle_tools_call(self, request: MCPRequest) -> MCPResponse:
        """Execute a given tool and wrap its result in MCP content structure."""
        if not request.params:
            return MCPResponse(
                id=request.id,
                error=ErrorResponse(
                    code=-32602,
                    message="Missing parameters",
                ),
            )

        tool_name = request.params.get("name")
        arguments = request.params.get("arguments", {}) or {}
        print(request)

        if not tool_name:
            return MCPResponse(
                id=request.id,
                error=ErrorResponse(
                    code=-32602,
                    message="Missing required parameter: name",
                ),
            )

        tool = self.tools.get(tool_name)
        if tool is None:
            return MCPResponse(
                id=request.id,
                error=ErrorResponse(
                    code=-32601,
                    message=f"Tool '{tool_name}' not found",
                ),
            )

        try:
            result_text = await tool.execute(arguments)
            return MCPResponse(
                id=request.id,
                result={
                    "content": [
                        {
                            "type": "text",
                            "text": result_text,
                        }
                    ]
                },
            )
        except Exception as exc:  # noqa: BLE001
            return MCPResponse(
                id=request.id,
                result={
                    "content": [
                        {
                            "type": "text",
                            "text": f"Tool execution error: {exc}",
                        }
                    ],
                    "isError": True,
                },
            )
