#!/usr/bin/env python3
"""
Script to run the Football MCP Server with debug mode enabled.
This demonstrates how to enable debug logging for troubleshooting.
"""

import os
import sys
import subprocess
from pathlib import Path

def main():
    """Run the MCP server with debug mode enabled"""
    
    # Set debug environment variable
    os.environ["DEBUG"] = "true"
    
    print("=" * 60)
    print("Football MCP Server - Debug Mode")
    print("=" * 60)
    print("Debug mode is ENABLED")
    print("Detailed logs will be written to: football_mcp_debug.log")
    print("Console output will show INFO and DEBUG level messages")
    print("=" * 60)
    print()
    
    # Get the path to the football_mcp.py file
    script_dir = Path(__file__).parent
    mcp_script = script_dir / "src" / "mcp_server" / "football_mcp.py"
    
    if not mcp_script.exists():
        print(f"Error: Could not find {mcp_script}")
        print("Make sure you're running this from the project root directory")
        sys.exit(1)
    
    print(f"Running: python {mcp_script}")
    print("Press Ctrl+C to stop the server")
    print("-" * 60)
    print()
    
    try:
        # Run the MCP server
        subprocess.run([sys.executable, str(mcp_script)], check=True)
    except KeyboardInterrupt:
        print("\nServer stopped by user")
    except subprocess.CalledProcessError as e:
        print(f"Server exited with error code: {e.returncode}")
    except Exception as e:
        print(f"Error running server: {e}")

if __name__ == "__main__":
    main()
