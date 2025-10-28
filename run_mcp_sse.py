#!/usr/bin/env python3
"""
Script to run the Football MCP server with SSE support using Supergateway.
This script provides an easy way to start the MCP server with Server-Sent Events.
"""

import subprocess
import sys
import os
from pathlib import Path

def run_mcp_with_sse(port=8000, log_level="info", enable_cors=True):
    """
    Run the MCP server with SSE support using Supergateway.
    
    Args:
        port (int): Port number for the SSE server (default: 8000)
        log_level (str): Logging level - "info" or "none" (default: "info")
        enable_cors (bool): Enable CORS support (default: True)
    """
    
    # Get the project root directory
    project_root = Path(__file__).parent
    os.chdir(project_root)
    
    # Build the Supergateway command
    cmd = [
        "npx", "-y", "supergateway",
        "--stdio", f"python -m src.mcp_server.football_mcp",
        "--port", str(port),
        "--logLevel", log_level
    ]
    
    if enable_cors:
        cmd.append("--cors")
    
    print(f"🚀 Starting Football MCP Server with SSE support...")
    print(f"📡 Port: {port}")
    print(f"🔗 SSE Endpoint: http://localhost:{port}/sse")
    print(f"📨 Message Endpoint: http://localhost:{port}/message")
    print(f"🏥 Health Check: http://localhost:{port}/health")
    print(f"📋 Command: {' '.join(cmd)}")
    print("-" * 60)
    
    try:
        # Run the Supergateway command
        subprocess.run(cmd, check=True)
    except subprocess.CalledProcessError as e:
        print(f"❌ Error running Supergateway: {e}")
        sys.exit(1)
    except KeyboardInterrupt:
        print("\n🛑 Server stopped by user")
        sys.exit(0)

if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description="Run Football MCP Server with SSE support")
    parser.add_argument("--port", type=int, default=8000, help="Port number (default: 8000)")
    parser.add_argument("--log-level", choices=["info", "none"], default="info", help="Log level (default: info)")
    parser.add_argument("--no-cors", action="store_true", help="Disable CORS support")
    
    args = parser.parse_args()
    
    run_mcp_with_sse(
        port=args.port,
        log_level=args.log_level,
        enable_cors=not args.no_cors
    )
