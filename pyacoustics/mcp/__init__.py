"""Standard MCP (Model Context Protocol) server for acoustics-agent."""

from pyacoustics.mcp.server import (
    RESOURCE_DEFINITIONS,
    TOOL_DEFINITIONS,
    create_mcp_server,
    dispatch_tool,
    read_resource,
    serve_mcp,
)

__all__ = [
    "RESOURCE_DEFINITIONS",
    "TOOL_DEFINITIONS",
    "create_mcp_server",
    "dispatch_tool",
    "read_resource",
    "serve_mcp",
]
