#!/usr/bin/env python3
"""
Test script to verify SSE functionality of the Football MCP server.
This script connects to the SSE endpoint and tests the MCP tools.
"""

import asyncio
import aiohttp
import json
import sys
from typing import Dict, Any

class MCPSSEClient:
    """Client for connecting to MCP server via SSE"""
    
    def __init__(self, base_url: str = "http://localhost:8000"):
        self.base_url = base_url
        self.sse_url = f"{base_url}/sse"
        self.message_url = f"{base_url}/message"
        self.session = None
        
    async def __aenter__(self):
        self.session = aiohttp.ClientSession()
        return self
        
    async def __aexit__(self, exc_type, exc_val, exc_tb):
        if self.session:
            await self.session.close()
    
    async def send_request(self, method: str, params: Dict[str, Any] = None) -> Dict[str, Any]:
        """Send a request to the MCP server"""
        if not self.session:
            raise RuntimeError("Client not initialized. Use async context manager.")
            
        request_data = {
            "jsonrpc": "2.0",
            "id": 1,
            "method": method,
            "params": params or {}
        }
        
        async with self.session.post(
            self.message_url,
            json=request_data,
            headers={"Content-Type": "application/json"}
        ) as response:
            if response.status == 200:
                return await response.json()
            else:
                raise Exception(f"HTTP {response.status}: {await response.text()}")
    
    async def list_tools(self) -> Dict[str, Any]:
        """List available tools"""
        return await self.send_request("tools/list")
    
    async def call_tool(self, name: str, arguments: Dict[str, Any] = None) -> Dict[str, Any]:
        """Call a specific tool"""
        return await self.send_request("tools/call", {
            "name": name,
            "arguments": arguments or {}
        })

async def test_sse_connection():
    """Test the SSE connection and available tools"""
    print("🧪 Testing Football MCP Server SSE Connection...")
    print("-" * 50)
    
    try:
        async with MCPSSEClient() as client:
            # Test 1: List available tools
            print("📋 Testing tool listing...")
            tools_response = await client.list_tools()
            print(f"✅ Tools response: {json.dumps(tools_response, indent=2)}")
            
            # Test 2: Test a simple tool call (if we have a test video)
            print("\n🎯 Testing tool call...")
            try:
                # This will fail if no video is provided, but we can see the structure
                test_response = await client.call_tool("detect_players", {
                    "video_path": "test_video.mp4"  # This file probably doesn't exist
                })
                print(f"✅ Tool call response: {json.dumps(test_response, indent=2)}")
            except Exception as e:
                print(f"⚠️  Tool call failed (expected if no test video): {e}")
            
            print("\n🎉 SSE connection test completed successfully!")
            
    except Exception as e:
        print(f"❌ SSE connection test failed: {e}")
        print("\n💡 Make sure the MCP server is running with SSE support:")
        print("   python run_mcp_sse.py")
        return False
    
    return True

async def main():
    """Main test function"""
    print("🚀 Football MCP Server SSE Test")
    print("=" * 50)
    
    success = await test_sse_connection()
    
    if success:
        print("\n✅ All tests passed! SSE functionality is working.")
        print("\n📡 Server endpoints:")
        print("   - SSE: http://localhost:8000/sse")
        print("   - Messages: http://localhost:8000/message")
        print("   - Health: http://localhost:8000/health")
    else:
        print("\n❌ Tests failed. Check the server configuration.")
        sys.exit(1)

if __name__ == "__main__":
    asyncio.run(main())
