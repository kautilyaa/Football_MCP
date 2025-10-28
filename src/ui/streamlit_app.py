# src/ui/streamlit_app.py
import streamlit as st
import cv2
import numpy as np
from pathlib import Path
import asyncio
import json
import subprocess
import requests
import time
import os
import sys

# Initialize MCP client via subprocess
@st.cache_resource
def init_mcp_client():
    """Initialize MCP client using subprocess communication"""
    try:
        # Check if MCP server process is running
        result = subprocess.run(['pgrep', '-f', 'supergateway'], capture_output=True, text=True)
        if result.returncode == 0:
            return MCPClient()
        else:
            st.warning("MCP server not running. Please start it with:")
            st.code("npx -y supergateway --stdio \"python -m src.mcp_server.football_mcp\" --port 8000")
            return None
    except Exception as e:
        st.warning(f"MCP server not running or connection failed: {e}")
        st.warning("Please start it with:")
        st.code("npx -y supergateway --stdio \"python -m src.mcp_server.football_mcp\" --port 8000")
        return None

class MCPClient:
    """MCP client using subprocess communication"""
    
    def __init__(self):
        self.base_url = "http://localhost:8001"
    
    async def call_tool(self, tool_name: str, arguments: dict, debug_mode: bool = True):
        """Call MCP tool via subprocess"""
        try:
            if debug_mode:
                st.info(f"🔧 DEBUG: Calling MCP tool '{tool_name}' with arguments: {arguments}")
            
            # Create a simple test script to call the MCP tool
            script_content = f"""
import sys
import asyncio
import json
from pathlib import Path

# Add project root to path
project_root = Path(__file__).parent
sys.path.insert(0, str(project_root))

# Import the MCP server module
from src.mcp_server.football_mcp import {tool_name}

async def main():
    try:
        result = await {tool_name}(**{json.dumps(arguments)})
        print(json.dumps(result))
    except Exception as e:
        print(json.dumps({{"error": str(e)}}))

if __name__ == "__main__":
    asyncio.run(main())
"""
            
            # Write script to temp file
            script_path = Path("temp_mcp_call.py")
            script_path.parent.mkdir(exist_ok=True)
            with open(script_path, "w") as f:
                f.write(script_content)
            
            if debug_mode:
                st.info(f"🔧 DEBUG: Created temporary script at {script_path}")
            
            # Run the script
            result = subprocess.run(
                [sys.executable, str(script_path)],
                capture_output=True,
                text=True,
                cwd=Path(__file__).parent.parent.parent
            )
            
            if debug_mode:
                st.info(f"🔧 DEBUG: Script execution completed with return code: {result.returncode}")
                if result.stdout:
                    st.info(f"🔧 DEBUG: Script stdout: {result.stdout[:500]}...")
                if result.stderr:
                    st.warning(f"🔧 DEBUG: Script stderr: {result.stderr[:500]}...")
            
            # Clean up
            script_path.unlink()
            
            if result.returncode == 0:
                return json.loads(result.stdout)
            else:
                return {"error": f"Script failed: {result.stderr}"}
                
        except Exception as e:
            if debug_mode:
                st.error(f"🔧 DEBUG: Exception in call_tool: {str(e)}")
            return {"error": str(e)}

def main():
    st.set_page_config(
        page_title="Football Player Re-ID System",
        page_icon="⚽",
        layout="wide"
    )
    
    st.title("⚽ Football Player Re-Identification System")
    st.markdown("### AI-Powered Player Tracking & Analysis")
    
    # Sidebar
    with st.sidebar:
        st.header("Configuration")
        
        # Upload video
        uploaded_file = st.file_uploader(
            "Upload Match Video",
            type=['mp4', 'avi', 'mov'],
            help="Upload a football match video for analysis"
        )
        
        # Settings
        st.subheader("Detection Settings")
        confidence = st.slider("Detection Confidence", 0.0, 1.0, 0.5)
        similarity_threshold = st.slider("Re-ID Similarity", 0.0, 1.0, 0.8)
        
        # Analysis options
        st.subheader("Analysis Options")
        track_players = st.checkbox("Enable Player Tracking", value=True)
        detect_reentries = st.checkbox("Detect Re-entries", value=True)
        generate_stats = st.checkbox("Generate Statistics", value=False)
        
        # Debug options
        st.subheader("Debug Options")
        debug_mode = st.checkbox("Enable Debug Mode", value=False)
    
    # Main content area
    col1, col2 = st.columns([2, 1])
    
    with col1:
        st.subheader("Video Analysis")
        
        if uploaded_file is not None:
            # Save uploaded video
            video_path = Path("temp") / uploaded_file.name
            video_path.parent.mkdir(exist_ok=True)
            
            with open(video_path, "wb") as f:
                f.write(uploaded_file.getbuffer())
            
            # Display original video first
            st.video(str(video_path))
            
            # Display video placeholder for annotated version
            video_placeholder = st.empty()
            
            # Process button
            if st.button("🚀 Start Analysis", type="primary"):
                with st.spinner("Processing video..."):
                    if debug_mode:
                        st.info(f"🔧 DEBUG: Starting analysis with debug mode enabled")
                        st.info(f"🔧 DEBUG: Video path: {video_path}")
                        st.info(f"🔧 DEBUG: Video file size: {video_path.stat().st_size / (1024*1024):.2f} MB")
                        st.info(f"🔧 DEBUG: Settings - Confidence: {confidence}, Similarity: {similarity_threshold}")
                        st.info(f"🔧 DEBUG: Options - Track players: {track_players}, Detect reentries: {detect_reentries}, Generate stats: {generate_stats}")
                    
                    client = init_mcp_client()
                    
                    if client is None:
                        st.error("❌ MCP server is not running. Please start it first using:")
                        st.code("python start_mcp_server.py")
                        st.stop()
                    
                    tracks = None
                    reentries = None
                    
                    # Detection
                    if track_players:
                        tracks = asyncio.run(
                            client.call_tool("track_players", {
                                "video_path": str(video_path)
                            }, debug_mode)
                        )
                        if 'error' in tracks:
                            st.error(f"❌ Error in player tracking: {tracks['error']}")
                        else:
                            st.success(f"Detected {len(tracks.get('tracks', []))} unique players")
                    
                    # Re-entry detection
                    if detect_reentries:
                        reentries = asyncio.run(
                            client.call_tool("find_reentries", {
                                "video_path": str(video_path),
                                "similarity_threshold": similarity_threshold
                            }, debug_mode)
                        )
                        
                        if 'error' in reentries:
                            st.error(f"❌ Error in re-entry detection: {reentries['error']}")
                        elif reentries.get('reentries'):
                            st.info(f"Found {len(reentries['reentries'])} re-entry events")
                    
                    # Visualize results
                    if tracks and 'tracks' in tracks:
                        with st.spinner("Creating annotated video with bounding boxes and player details..."):
                            annotated_video = create_annotated_video(
                                video_path, 
                                tracks['tracks'],
                                debug_mode
                            )
                        st.success("✅ Annotated video created successfully!")
                        video_placeholder.video(annotated_video)
    
    with col2:
        st.subheader("Analysis Results")
        
        if uploaded_file is not None:
            # Player list
            st.markdown("#### Detected Players")
            if 'tracks' in locals() and tracks and 'tracks' in tracks:
                # Flatten tracks from all frames to get unique players
                all_tracks = []
                for frame_tracks in tracks['tracks']:
                    all_tracks.extend(frame_tracks)
                
                # Get unique players by ID and calculate their stats
                unique_players = {}
                player_stats = {}
                
                for track in all_tracks:
                    player_id = track.get('id', -1)
                    if player_id not in unique_players:
                        unique_players[player_id] = track
                        player_stats[player_id] = {
                            'frame_count': 0,
                            'total_confidence': 0.0,
                            'first_frame': track.get('first_frame', 0),
                            'last_frame': track.get('last_frame', 0)
                        }
                    
                    # Accumulate stats
                    player_stats[player_id]['frame_count'] += 1
                    player_stats[player_id]['total_confidence'] += track.get('confidence', 0.0)
                    player_stats[player_id]['last_frame'] = max(
                        player_stats[player_id]['last_frame'], 
                        track.get('last_frame', 0)
                    )
                
                # Show first 10 unique players
                for track in list(unique_players.values())[:10]:
                    player_id = track.get('id', -1)
                    stats = player_stats.get(player_id, {})
                    avg_confidence = (stats.get('total_confidence', 0) / stats.get('frame_count', 1)) * 100
                    frame_span = stats.get('last_frame', 0) - stats.get('first_frame', 0) + 1
                    
                    with st.expander(f"Player #{player_id}"):
                        st.write(f"Frames visible: {stats.get('frame_count', 0)}")
                        st.write(f"Frame span: {frame_span}")
                        st.write(f"Average confidence: {avg_confidence:.1f}%")
                        st.write(f"First frame: {stats.get('first_frame', 0)}")
                        st.write(f"Last frame: {stats.get('last_frame', 0)}")
                        
                        if generate_stats and client is not None:
                            detailed_stats = asyncio.run(
                                client.call_tool("get_player_statistics", {
                                    "video_path": str(video_path),
                                    "player_id": track.get('id', -1)
                                }, debug_mode)
                            )
                            if 'error' in detailed_stats:
                                st.error(f"Error getting stats: {detailed_stats['error']}")
                            else:
                                st.json(detailed_stats.get('statistics', {}))
            
            # Re-entry events
            if 'reentries' in locals() and reentries and reentries.get('reentries'):
                st.markdown("#### Re-entry Events")
                for event in reentries['reentries']:
                    st.write(f"Player #{event.get('player_id', 'Unknown')}")
                    st.write(f"Exit: Frame {event.get('exit_frame', 'N/A')}")
                    st.write(f"Re-enter: Frame {event.get('reentry_frame', 'N/A')}")
                    st.write(f"Confidence: {event.get('confidence', 0):.2%}")
                    st.divider()
    
    # Debug Information Section
    if debug_mode:
        st.subheader("🔧 Debug Information")
        
        with st.expander("System Information", expanded=False):
            st.write(f"**Python Version:** {sys.version}")
            st.write(f"**Working Directory:** {os.getcwd()}")
            st.write(f"**Streamlit Version:** {st.__version__}")
            
            # Check MCP server status
            try:
                result = subprocess.run(['pgrep', '-f', 'supergateway'], capture_output=True, text=True)
                if result.returncode == 0:
                    st.success("✅ MCP Server (supergateway) is running")
                    st.write(f"**Process ID:** {result.stdout.strip()}")
                else:
                    st.error("❌ MCP Server (supergateway) is not running")
            except Exception as e:
                st.error(f"❌ Error checking MCP server: {e}")
        
        with st.expander("Video Information", expanded=False):
            if uploaded_file is not None:
                st.write(f"**File Name:** {uploaded_file.name}")
                st.write(f"**File Size:** {uploaded_file.size / (1024*1024):.2f} MB")
                st.write(f"**File Type:** {uploaded_file.type}")
                
                # Try to get video properties
                try:
                    cap = cv2.VideoCapture(str(video_path))
                    if cap.isOpened():
                        fps = cap.get(cv2.CAP_PROP_FPS)
                        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
                        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
                        frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
                        duration = frame_count / fps if fps > 0 else 0
                        
                        st.write(f"**Resolution:** {width}x{height}")
                        st.write(f"**FPS:** {fps:.2f}")
                        st.write(f"**Frame Count:** {frame_count}")
                        st.write(f"**Duration:** {duration:.2f} seconds")
                        cap.release()
                    else:
                        st.warning("Could not open video file for analysis")
                except Exception as e:
                    st.error(f"Error analyzing video: {e}")
            else:
                st.info("No video uploaded")
        
        with st.expander("MCP Tool Results", expanded=False):
            if 'tracks' in locals() and tracks:
                st.write("**Player Tracking Results:**")
                st.json(tracks)
            
            if 'reentries' in locals() and reentries:
                st.write("**Re-entry Detection Results:**")
                st.json(reentries)
    
    # Query Interface
    st.subheader("🤖 AI Query Interface")
    query = st.text_input(
        "Ask about the match",
        placeholder="e.g., 'Which player spent the most time on screen?'"
    )
    
    if query and st.button("Submit Query"):
        with st.spinner("Analyzing..."):
            # Process natural language query through MCP
            if 'video_path' in locals() and video_path:
                response = process_nl_query(query, video_path)
                st.write(response)
            else:
                st.warning("Please upload a video first before submitting queries.")

def create_annotated_video(video_path, tracks, debug_mode=False):
    """Create video with enhanced bounding boxes and detailed player information"""
    if debug_mode:
        st.info(f"🔧 DEBUG: Creating annotated video from {video_path}")
        st.info(f"🔧 DEBUG: Number of track frames: {len(tracks) if tracks else 0}")
    
    cap = cv2.VideoCapture(str(video_path))
    fps = int(cap.get(cv2.CAP_PROP_FPS))
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    
    if debug_mode:
        st.info(f"🔧 DEBUG: Video properties - FPS: {fps}, Resolution: {width}x{height}")
    
    output_path = "temp/annotated_output.mp4"
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    out = cv2.VideoWriter(output_path, fourcc, fps, (width, height))
    
    frame_idx = 0
    total_frames = 0
    annotated_frames = 0
    
    # Color palette for different players
    colors = [
        (0, 255, 0),    # Green
        (255, 0, 0),    # Blue
        (0, 0, 255),    # Red
        (255, 255, 0),  # Cyan
        (255, 0, 255),  # Magenta
        (0, 255, 255),  # Yellow
        (128, 0, 128),  # Purple
        (255, 165, 0),  # Orange
        (0, 128, 128),  # Teal
        (128, 128, 0),  # Olive
    ]
    
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        
        total_frames += 1
        
        # Draw tracks for this frame
        if tracks and frame_idx < len(tracks) and tracks[frame_idx]:
            annotated_frames += 1
            
            # Draw summary info in top-right corner
            players_in_frame = len(tracks[frame_idx])
            cv2.putText(
                frame,
                f"Players: {players_in_frame}",
                (width - 150, 30),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7, (255, 255, 255), 2
            )
            
            for track in tracks[frame_idx]:
                bbox = track['bbox']
                player_id = track['id']
                confidence = track.get('confidence', 0.0)
                hits = track.get('hits', 0)
                misses = track.get('misses', 0)
                
                # Choose color based on player ID
                color = colors[player_id % len(colors)]
                
                # Draw bounding box with thicker line
                cv2.rectangle(
                    frame,
                    (int(bbox[0]), int(bbox[1])),
                    (int(bbox[2]), int(bbox[3])),
                    color, 3
                )
                
                # Prepare text information
                player_text = f"Player #{player_id}"
                confidence_text = f"Conf: {confidence:.1%}"
                tracking_text = f"Hits: {hits}, Misses: {misses}"
                
                # Calculate text positions
                text_x = int(bbox[0])
                text_y = int(bbox[1]) - 10
                
                # Draw background rectangle for text
                text_size = cv2.getTextSize(player_text, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)[0]
                cv2.rectangle(
                    frame,
                    (text_x - 2, text_y - text_size[1] - 5),
                    (text_x + text_size[0] + 2, text_y + 5),
                    color,
                    -1
                )
                
                # Draw player ID
                cv2.putText(
                    frame,
                    player_text,
                    (text_x, text_y),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.6, (255, 255, 255), 2
                )
                
                # Draw confidence below the bbox
                conf_y = int(bbox[3]) + 20
                cv2.putText(
                    frame,
                    confidence_text,
                    (text_x, conf_y),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.5, color, 2
                )
                
                # Draw tracking info below confidence
                track_y = conf_y + 20
                cv2.putText(
                    frame,
                    tracking_text,
                    (text_x, track_y),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.4, color, 1
                )
                
                # Draw frame number and legend in top-left corner
                if frame_idx == 0 or frame_idx % 30 == 0:  # Update every 30 frames
                    # Frame number
                    cv2.putText(
                        frame,
                        f"Frame: {frame_idx}",
                        (10, 30),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.7, (255, 255, 255), 2
                    )
                    
                    # Legend
                    legend_y = 60
                    cv2.putText(
                        frame,
                        "Legend:",
                        (10, legend_y),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.5, (255, 255, 255), 2
                    )
                    
                    legend_y += 25
                    cv2.putText(
                        frame,
                        "• Player #ID - Player identifier",
                        (10, legend_y),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.4, (255, 255, 255), 1
                    )
                    
                    legend_y += 20
                    cv2.putText(
                        frame,
                        "• Conf: Detection confidence",
                        (10, legend_y),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.4, (255, 255, 255), 1
                    )
                    
                    legend_y += 20
                    cv2.putText(
                        frame,
                        "• Hits/Misses: Tracking quality",
                        (10, legend_y),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.4, (255, 255, 255), 1
                    )
        
        out.write(frame)
        frame_idx += 1
    
    cap.release()
    out.release()
    
    if debug_mode:
        st.info(f"🔧 DEBUG: Video annotation complete - Total frames: {total_frames}, Annotated frames: {annotated_frames}")
        st.info(f"🔧 DEBUG: Output saved to: {output_path}")
    
    return output_path

def process_nl_query(query, video_path):
    """Process natural language query through LLM + MCP tools"""
    # This would integrate with your LLM of choice
    # For now, returning a placeholder
    return "Query processing would happen here via LLM + MCP tools"

if __name__ == "__main__":
    main()