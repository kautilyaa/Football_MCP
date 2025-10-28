# src/mcp_server/client_config.py
MCP_CONFIG = {
    "mcpServers": {
        "football-reid": {
            "command": "python",
            "args": ["-m", "src.mcp_server.football_mcp"],
            "env": {
                "PYTHONPATH": ".",
                "MODEL_PATH": "data/models/best.pt"
            }
        },
        "football-reid-sse": {
            "command": "npx",
            "args": ["-y", "supergateway", "--stdio", "python -m src.mcp_server.football_mcp", "--port", "8000", "--cors"],
            "env": {
                "PYTHONPATH": ".",
                "MODEL_PATH": "data/models/best.pt"
            }
        }
    }
}

# SSE Configuration for direct HTTP/SSE access
SSE_CONFIG = {
    "base_url": "http://localhost:8000",
    "sse_endpoint": "/sse",
    "message_endpoint": "/message",
    "health_endpoint": "/health"
}