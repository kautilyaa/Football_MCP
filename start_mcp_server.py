#!/usr/bin/env python3
"""
Script to start the MCP server with Supergateway for HTTP/SSE access
"""
import subprocess
import sys
import time
import requests
from pathlib import Path

def check_server_running():
    """Check if MCP server is already running"""
    try:
        response = requests.get("http://localhost:8000/health", timeout=2)
        return response.status_code == 200
    except:
        return False

def start_mcp_server():
    """Start the MCP server using Supergateway"""
    if check_server_running():
        print("✅ MCP server is already running on http://localhost:8000")
        return True
    
    print("🚀 Starting MCP server with Supergateway...")
    print("This will start the server on http://localhost:8000")
    print("Press Ctrl+C to stop the server")
    
    try:
        # Start the server
        cmd = [
            "npx", "-y", "supergateway",
            "--stdio", "python -m src.mcp_server.football_mcp",
            "--port", "8000",
            "--cors"
        ]
        
        process = subprocess.Popen(cmd, cwd=Path(__file__).parent)
        
        # Wait a moment for server to start
        time.sleep(3)
        
        # Check if server started successfully
        if check_server_running():
            print("✅ MCP server started successfully!")
            print("🌐 Server available at: http://localhost:8000")
            print("📡 SSE endpoint: http://localhost:8000/sse")
            print("🔧 Message endpoint: http://localhost:8000/message")
            print("\nYou can now run the Streamlit app:")
            print("streamlit run src/ui/streamlit_app.py")
            
            # Wait for the process
            process.wait()
        else:
            print("❌ Failed to start MCP server")
            process.terminate()
            return False
            
    except KeyboardInterrupt:
        print("\n🛑 Stopping MCP server...")
        process.terminate()
        print("✅ MCP server stopped")
    except Exception as e:
        print(f"❌ Error starting MCP server: {e}")
        return False
    
    return True

if __name__ == "__main__":
    start_mcp_server()
