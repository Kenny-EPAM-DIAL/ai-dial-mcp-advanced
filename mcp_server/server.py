import json
from typing import Optional

import uvicorn
from fastapi import FastAPI, Header, Response
from fastapi.responses import StreamingResponse

from mcp_server.services.mcp_server import MCPServer
from mcp_server.models.request import MCPRequest
from mcp_server.models.response import MCPResponse, ErrorResponse

MCP_SESSION_ID_HEADER = "Mcp-Session-Id"

app = FastAPI(title="MCP Tools Server", version="1.0.0")
mcp_server = MCPServer()


def _accepts_json_and_sse(accept_header: Optional[str]) -> bool:
    """Check that client declared support for both JSON and SSE."""
    if not accept_header:
        return False

    parts = [entry.strip().lower() for entry in accept_header.split(",")]
    supports_json = any("application/json" in p for p in parts)
    supports_sse = any("text/event-stream" in p for p in parts)
    return supports_json and supports_sse


async def _sse_stream(messages: list[MCPResponse]):
    """Yield MCP responses as Server-Sent Events."""
    for msg in messages:
        payload = json.dumps(msg.model_dump(exclude_none=True))
        yield f"data: {payload}\n\n".encode("utf-8")

    yield b"data: [DONE]\n\n"


@app.post("/mcp")
async def handle_mcp_request(
    request: MCPRequest,
    response: Response,
    accept: Optional[str] = Header(None),
    mcp_session_id: Optional[str] = Header(None, alias=MCP_SESSION_ID_HEADER),
):
    """Unified MCP endpoint implementing initialize, tools/list, tools/call, and notifications."""
    if not _accepts_json_and_sse(accept):
        error_body = MCPResponse(
            id="server-error",
            error=ErrorResponse(
                code=-32600,
                message="Client must accept both application/json and text/event-stream",
            ),
        )
        return Response(
            status_code=406,
            content=error_body.model_dump_json(),
            media_type="application/json",
        )

    # First-time initialization does not require an existing session.
    if request.method == "initialize":
        mcp_response, new_session_id = mcp_server.handle_initialize(request)
        if new_session_id:
            response.headers[MCP_SESSION_ID_HEADER] = new_session_id
            mcp_session_id = new_session_id
    else:
        # For all other methods a valid session header is mandatory.
        if not mcp_session_id:
            error_body = MCPResponse(
                id="server-error",
                error=ErrorResponse(
                    code=-32600,
                    message="Missing session ID",
                ),
            )
            return Response(
                status_code=400,
                content=error_body.model_dump_json(),
                media_type="application/json",
            )

        session = mcp_server.get_session(mcp_session_id)
        if session is None:
            return Response(
                status_code=400,
                content="No valid session ID provided",
                media_type="text/plain",
            )

        # Handle client notification that initialization is complete.
        if request.method == "notifications/initialized":
            session.ready_for_operation = True
            return Response(
                status_code=202,
                headers={MCP_SESSION_ID_HEADER: session.session_id},
            )

        # No tool operations before notification.
        if not session.ready_for_operation:
            error_body = MCPResponse(
                id="server-error",
                error=ErrorResponse(
                    code=-32600,
                    message="Missing session ID",
                ),
            )
            return Response(
                status_code=400,
                content=error_body.model_dump_json(),
                media_type="application/json",
            )

        # Route tool operations.
        if request.method == "tools/list":
            mcp_response = mcp_server.handle_tools_list(request)
        elif request.method == "tools/call":
            mcp_response = await mcp_server.handle_tools_call(request)
        else:
            mcp_response = MCPResponse(
                id=request.id,
                error=ErrorResponse(
                    code=-32602,
                    message=f"Method '{request.method}' not found",
                ),
            )

    return StreamingResponse(
        content=_sse_stream([mcp_response]),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            MCP_SESSION_ID_HEADER: mcp_session_id or "",
        },
    )


if __name__ == "__main__":
    uvicorn.run(
        "mcp_server.server:app",
        host="0.0.0.0",
        port=8006,
        reload=True,
        log_level="debug",
    )


