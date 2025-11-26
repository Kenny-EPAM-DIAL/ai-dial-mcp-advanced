import json
import uuid
from typing import Optional, Any

import aiohttp

MCP_SESSION_ID_HEADER = "Mcp-Session-Id"


class CustomMCPClient:
    """Minimal JSON-RPC MCP client supporting SSE responses."""

    def __init__(self, server_url: str) -> None:
        self.server_url = server_url
        self.session_id: Optional[str] = None
        self.http_session: Optional[aiohttp.ClientSession] = None

    @classmethod
    async def create(cls, server_url: str) -> "CustomMCPClient":
        """Factory that constructs and connects the client."""
        client = cls(server_url)
        await client.connect()
        return client

    async def _send_request(
        self,
        method: str,
        params: Optional[dict[str, Any]] = None,
    ) -> dict[str, Any]:
        """Send a single MCP JSON-RPC request; parse JSON or SSE."""
        if not self.http_session:
            raise RuntimeError("Client not initialized.")

        payload: dict[str, Any] = {
            "jsonrpc": "2.0",
            "id": str(uuid.uuid4()),
            "method": method,
        }
        if params:
            payload["params"] = params

        headers = {
            "Content-Type": "application/json",
            "Accept": "application/json, text/event-stream",
        }
        if method != "initialize" and self.session_id:
            headers[MCP_SESSION_ID_HEADER] = self.session_id

        async with self.http_session.post(
            self.server_url,
            json=payload,
            headers=headers,
        ) as resp:
            # Capture session id from headers if present
            if (
                not self.session_id
                and MCP_SESSION_ID_HEADER in resp.headers
            ):
                self.session_id = resp.headers[MCP_SESSION_ID_HEADER]

            # Notifications may respond with 202 and no body
            if resp.status == 202:
                return {}

            content_type = resp.headers.get("content-type", "").lower()
            if "text/event-stream" in content_type:
                return await self._parse_sse(resp)

            data = await resp.json()

            if "error" in data and data["error"]:
                err = data["error"]
                raise RuntimeError(f"MCP Error {err['code']}: {err['message']}")

            return data

    async def _parse_sse(self, response: aiohttp.ClientResponse) -> dict[str, Any]:
        """Read first valid JSON object from SSE stream."""
        async for chunk in response.content:
            line = chunk.decode("utf-8").strip()
            if not line or line.startswith(":"):
                continue
            if not line.startswith("data:"):
                continue

            payload = line[5:].strip()
            if payload in ("", "[DONE]"):
                continue

            try:
                return json.loads(payload)
            except json.JSONDecodeError:
                continue

        raise RuntimeError("No valid JSON data found in SSE stream.")

    async def connect(self) -> None:
        """Open HTTP session, call initialize, then notifications/initialized."""
        self.http_session = aiohttp.ClientSession(
            timeout=aiohttp.ClientTimeout(total=30, connect=10),
            connector=aiohttp.TCPConnector(limit_per_host=10),
        )

        try:
            init_params = {
                "protocolVersion": "2024-11-05",
                "capabilities": {"tools": {}},
                "clientInfo": {"name": "custom-client", "version": "1.0.0"},
            }
            init_result = await self._send_request("initialize", init_params)
            print(json.dumps(init_result, indent=2))

            await self._send_notification("notifications/initialized")
        except Exception as exc:
            raise RuntimeError(f"Failed to connect to remote MCP: {exc}")

    async def _send_notification(self, method: str) -> None:
        """Send a notification (no id, ignore body)."""
        if not self.http_session:
            raise RuntimeError("Client not initialized.")

        payload: dict[str, Any] = {
            "jsonrpc": "2.0",
            "method": method,
        }
        headers = {
            "Content-Type": "application/json",
            "Accept": "application/json, text/event-stream",
        }
        if self.session_id:
            headers[MCP_SESSION_ID_HEADER] = self.session_id

        async with self.http_session.post(
            self.server_url,
            json=payload,
            headers=headers,
        ) as resp:
            if MCP_SESSION_ID_HEADER in resp.headers:
                self.session_id = resp.headers[MCP_SESSION_ID_HEADER]

    async def get_tools(self) -> list[dict[str, Any]]:
        """Return tools from the remote MCP server in DIAL format."""
        if not self.http_session:
            raise RuntimeError("Client not initialized.")

        response = await self._send_request("tools/list")
        tools = response.get("result", {}).get("tools", []) or []

        dial_tools: list[dict[str, Any]] = []
        for tool in tools:
            dial_tools.append(
                {
                    "type": "function",
                    "function": {
                        "name": tool["name"],
                        "description": tool.get("description", ""),
                        "parameters": tool.get("inputSchema", {}),
                    },
                }
            )
        return dial_tools

    async def call_tool(self, tool_name: str, tool_args: dict[str, Any]) -> Any:
        """Invoke a named tool on the remote MCP server."""
        if not self.http_session:
            raise RuntimeError("Client not initialized.")

        print(f"    Calling `{tool_name}` with {tool_args}")

        params = {
            "name": tool_name,
            "arguments": tool_args,
        }
        response = await self._send_request("tools/call", params)

        result = response.get("result", {}) or {}
        content_items = result.get("content", []) or []
        if content_items:
            text = content_items[0].get("text", "")
            print(f"    ⚙️: {text}\n")
            return text

        return "Unexpected empty tool response"
