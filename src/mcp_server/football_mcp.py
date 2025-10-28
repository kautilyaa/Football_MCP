import sys
from pathlib import Path
from typing import Any, Dict, List
import cv2
import numpy as np
import asyncio
import json
import logging
import os

# Add project root to path
project_root = Path(__file__).parent.parent.parent
sys.path.insert(0, str(project_root))

from mcp.server import Server
from mcp.server.stdio import stdio_server
from mcp.types import Tool, TextContent

from src.tracking.yolo_detector import YOLODetector
from src.tracking.kalman_tracker import KalmanTracker
from src.reid.feature_extractor import FeatureExtractor

# Initialize logging and debug mode
DEBUG_MODE = os.getenv("DEBUG", "true").lower() == "true"

# Configure logging
log_level = logging.DEBUG if DEBUG_MODE else logging.INFO
logging.basicConfig(
    level=log_level,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    handlers=[
        logging.StreamHandler(sys.stdout),
        logging.FileHandler('football_mcp_debug.log') if DEBUG_MODE else logging.NullHandler()
    ]
)
logger = logging.getLogger("football-mcp-server")

# Initialize MCP server
server = Server("football-reid-server")

# Initialize components (lazy loaded)
detector = None
tracker = None
reid = None


def get_detector():
    """Lazy load detector"""
    global detector
    if detector is None:
        logger.debug("Initializing YOLO detector with model: data/models/best.pt")
        detector = YOLODetector("data/models/best.pt")
        logger.info("YOLO detector initialized successfully")
    return detector


def get_tracker():
    """Lazy load tracker"""
    global tracker
    if tracker is None:
        logger.debug("Initializing Kalman tracker")
        tracker = KalmanTracker()
        logger.info("Kalman tracker initialized successfully")
    return tracker


def get_reid():
    """Lazy load reid"""
    global reid
    if reid is None:
        logger.debug("Initializing Feature Extractor for ReID")
        reid = FeatureExtractor()
        logger.info("Feature Extractor initialized successfully")
    return reid


@server.list_tools()
async def list_tools() -> List[Tool]:
    """List available tools"""
    logger.debug("Listing available tools")
    tools = [
        Tool(
            name="detect_players",
            description="Detect players in video frames",
            inputSchema={
                "type": "object",
                "properties": {
                    "video_path": {
                        "type": "string",
                        "description": "Path to the video file"

                    },
                    "target_fps": {
                        "type": "number",
                        "description": "Target processing rate in frames per second (default: 2.0)",
                        "default": 2.0
                    }
                },
                "required": ["video_path"]
            }
        ),
        Tool(
            name="track_players",
            description="Track players across video with re-identification",
            inputSchema={
                "type": "object",
                "properties": {
                    "video_path": {
                        "type": "string",
                        "description": "Path to the video file"
                    },
                    "target_fps": {
                        "type": "number",
                        "description": "Target processing rate in frames per second (default: 2.0)",
                        "default": 2.0
                    }
                },
                "required": ["video_path"]
            }
        ),
        Tool(
            name="find_reentries",
            description="Find players who left and re-entered the frame",
            inputSchema={
                "type": "object",
                "properties": {
                    "video_path": {
                        "type": "string",
                        "description": "Path to the video file"
                    },
                    "similarity_threshold": {
                        "type": "number",
                        "description": "Similarity threshold for re-identification",
                        "default": 0.8
                    },
                    "target_fps": {
                        "type": "number",
                        "description": "Target processing rate in frames per second (default: 2.0)",
                        "default": 2.0
                    }
                },
                "required": ["video_path"]
            }
        ),
        Tool(
            name="get_player_statistics",
            description="Get statistics for a specific player",
            inputSchema={
                "type": "object",
                "properties": {
                    "video_path": {
                        "type": "string",
                        "description": "Path to the video file"
                    },
                    "player_id": {
                        "type": "integer",
                        "description": "Player ID to get statistics for"
                    }
                },
                "required": ["video_path", "player_id"]
            }
        )
    ]
    logger.info(f"Returning {len(tools)} available tools")
    return tools

@server.call_tool()
async def call_tool(name: str, arguments: Dict[str, Any]) -> List[TextContent]:
    """Handle tool calls"""
    logger.info(f"Tool called: {name} with arguments: {arguments}")
    try:
        if name == "detect_players":
            logger.debug(f"Starting player detection for video: {arguments['video_path']}")
            target_fps = arguments.get("target_fps", 2.0)
            result = await detect_players(arguments["video_path"], target_fps)
        elif name == "track_players":
            logger.debug(f"Starting player tracking for video: {arguments['video_path']}")
            target_fps = arguments.get("target_fps", 2.0)
            result = await track_players(arguments["video_path"], target_fps)
        elif name == "find_reentries":
            similarity_threshold = arguments.get("similarity_threshold", 0.8)
            target_fps = arguments.get("target_fps", 2.0)
            logger.debug(f"Finding reentries for video: {arguments['video_path']} with threshold: {similarity_threshold}")
            result = await find_reentries(arguments["video_path"], similarity_threshold, target_fps)
        elif name == "get_player_statistics":
            logger.debug(f"Getting statistics for player {arguments['player_id']} in video: {arguments['video_path']}")
            result = await get_player_statistics(arguments["video_path"], arguments["player_id"])
        else:
            logger.warning(f"Unknown tool requested: {name}")
            result = {"error": f"Unknown tool: {name}"}
        
        logger.info(f"Tool {name} completed successfully")
        return [TextContent(type="text", text=json.dumps(result))]
    except Exception as e:
        logger.error(f"Error in tool {name}: {str(e)}", exc_info=DEBUG_MODE)
        return [TextContent(type="text", text=json.dumps({"error": str(e)}))]

async def detect_players(video_path: str, target_fps: float = 2.0) -> Dict[str, Any]:
    """Detect players in video frames"""
    logger.debug(f"Starting player detection for video: {video_path} at {target_fps} FPS")
    det = get_detector()
    logger.debug("Running detection on video")
    detections = det.detect_video(video_path, target_fps=target_fps)
    logger.info(f"Detection completed. Found {len(detections.get('detections', []))} total detections")
    return {
        "status": "success",
        "total_detections": len(detections.get('detections', [])),
        "video_info": detections.get('video_info', {})
    }

async def track_players(video_path: str, target_fps: float = 2.0) -> Dict[str, Any]:
    """Track players across video with re-identification"""
    logger.debug(f"Starting player tracking for video: {video_path} at {target_fps} FPS")
    det = get_detector()
    trk = get_tracker()
    reid_ext = get_reid()

    tracks = []
    cap = cv2.VideoCapture(video_path)
    
    # Get video properties
    fps = int(cap.get(cv2.CAP_PROP_FPS))
    skip_frames = max(0, int(fps / target_fps) - 1)
    logger.info(f"Video FPS: {fps}, Target FPS: {target_fps}, Skip frames: {skip_frames}")
    
    frame_count = 0

    logger.debug("Starting video processing loop")
    while True:
        ret, frame = cap.read()
        if not ret:
            break

        frame_count += 1
        
        # Skip frames if specified
        if skip_frames > 0 and frame_count % (skip_frames + 1) != 0:
            continue
            
        if DEBUG_MODE and frame_count % 100 == 0:
            logger.debug(f"Processing frame {frame_count}")

        # Detect
        detections = det.detect_frame(frame)
        if DEBUG_MODE:
            logger.debug(f"Frame {frame_count}: Found {len(detections)} detections")

        # Track
        active_tracks = trk.update(detections)
        if DEBUG_MODE:
            logger.debug(f"Frame {frame_count}: {len(active_tracks)} active tracks")

        # Extract ReID features for each track and add frame information
        for track in active_tracks:
            if 'kf' in track:
                bbox = track['kf'].x[:4].flatten()
                crop = crop_player(frame, bbox)
                features = reid_ext.extract(crop)
                if 'embeddings' not in track:
                    track['embeddings'] = []
                track['embeddings'].append(features)
                
                # Add frame tracking information
                if 'first_frame' not in track:
                    track['first_frame'] = frame_count
                track['last_frame'] = frame_count
                
                # Calculate average confidence from detections
                if 'confidence_sum' not in track:
                    track['confidence_sum'] = 0.0
                    track['confidence_count'] = 0
                
                # Find matching detection for confidence
                for detection in detections:
                    if hasattr(detection, 'bbox'):
                        detection_bbox = detection.bbox
                        detection_conf = detection.confidence
                    else:
                        detection_bbox = detection
                        detection_conf = 0.5  # Default confidence
                    
                    # Simple overlap check
                    if _bbox_overlap(bbox, detection_bbox) > 0.3:
                        track['confidence_sum'] += detection_conf
                        track['confidence_count'] += 1
                        break
                
                # Calculate average confidence
                if track['confidence_count'] > 0:
                    track['confidence'] = track['confidence_sum'] / track['confidence_count']
                else:
                    track['confidence'] = 0.5  # Default confidence

        tracks.append(active_tracks)

    cap.release()
    logger.info(f"Tracking completed. Processed {frame_count} frames with {len(tracks)} track sets")
    
    # Flatten tracks from all frames into a single list
    all_tracks = []
    for frame_tracks in tracks:
        all_tracks.extend(frame_tracks)
    
    return {
        "status": "success",
        "total_tracks": len(all_tracks),
        "tracks": serialize_tracks_by_frame(tracks)
    }

async def find_reentries(video_path: str, similarity_threshold: float = 0.8, target_fps: float = 2.0) -> Dict[str, Any]:
    """Find players who left and re-entered the frame"""
    logger.debug(f"Finding reentries for video: {video_path} with threshold: {similarity_threshold}")
    reentries = []
    
    # Get raw tracking data (not serialized)
    det = get_detector()
    trk = get_tracker()
    reid_ext = get_reid()

    tracks = []
    cap = cv2.VideoCapture(video_path)
    
    # Get video properties
    fps = int(cap.get(cv2.CAP_PROP_FPS))
    skip_frames = max(0, int(fps / target_fps) - 1)
    logger.info(f"Video FPS: {fps}, Target FPS: {target_fps}, Skip frames: {skip_frames}")
    
    frame_count = 0

    logger.debug("Starting video processing loop for reentry detection")
    while True:
        ret, frame = cap.read()
        if not ret:
            break

        frame_count += 1
        
        # Skip frames if specified
        if skip_frames > 0 and frame_count % (skip_frames + 1) != 0:
            continue
            
        if DEBUG_MODE and frame_count % 100 == 0:
            logger.debug(f"Processing frame {frame_count}")

        # Detect
        detections = det.detect_frame(frame)
        if DEBUG_MODE:
            logger.debug(f"Frame {frame_count}: Found {len(detections)} detections")

        # Track
        active_tracks = trk.update(detections)
        if DEBUG_MODE:
            logger.debug(f"Frame {frame_count}: {len(active_tracks)} active tracks")

        # Extract ReID features for each track and add frame information
        for track in active_tracks:
            if 'kf' in track:
                bbox = track['kf'].x[:4].flatten()
                crop = crop_player(frame, bbox)
                features = reid_ext.extract(crop)
                if 'embeddings' not in track:
                    track['embeddings'] = []
                track['embeddings'].append(features)
                
                # Add frame tracking information
                if 'first_frame' not in track:
                    track['first_frame'] = frame_count
                track['last_frame'] = frame_count
                
                # Calculate average confidence from detections
                if 'confidence_sum' not in track:
                    track['confidence_sum'] = 0.0
                    track['confidence_count'] = 0
                
                # Find matching detection for confidence
                for detection in detections:
                    if hasattr(detection, 'bbox'):
                        detection_bbox = detection.bbox
                        detection_conf = detection.confidence
                    else:
                        detection_bbox = detection
                        detection_conf = 0.5  # Default confidence
                    
                    # Simple overlap check
                    if _bbox_overlap(bbox, detection_bbox) > 0.3:
                        track['confidence_sum'] += detection_conf
                        track['confidence_count'] += 1
                        break
                
                # Calculate average confidence
                if track['confidence_count'] > 0:
                    track['confidence'] = track['confidence_sum'] / track['confidence_count']
                else:
                    track['confidence'] = 0.5  # Default confidence

        tracks.append(active_tracks)

    cap.release()
    
    # Flatten tracks from all frames into a single list
    all_tracks = []
    for frame_tracks in tracks:
        all_tracks.extend(frame_tracks)

    logger.debug(f"Analyzing {len(all_tracks)} tracks for reentries")
    
    # Group tracks by player ID to find potential reentries
    tracks_by_player = {}
    for track in all_tracks:
        player_id = track.get('id', -1)
        if player_id not in tracks_by_player:
            tracks_by_player[player_id] = []
        tracks_by_player[player_id].append(track)
    
    # For each player, check if they have multiple track segments (indicating reentry)
    for player_id, player_tracks in tracks_by_player.items():
        if len(player_tracks) > 1:
            # Sort tracks by frame number (if available) or by order
            player_tracks.sort(key=lambda t: t.get('first_frame', 0))
            
            # Check for gaps between track segments
            for i in range(len(player_tracks) - 1):
                current_track = player_tracks[i]
                next_track = player_tracks[i + 1]
                
                # Calculate gap between tracks
                exit_frame = current_track.get('last_frame', 0)
                reentry_frame = next_track.get('first_frame', 0)
                gap = reentry_frame - exit_frame
                
                # Only consider it a reentry if there's a significant gap (e.g., > 10 frames)
                if gap > 10:  # Adjust threshold as needed
                    # Verify with embedding similarity if available
                    if is_same_player(current_track, next_track, similarity_threshold):
                        logger.debug(f"Found reentry: player {player_id}, gap: {gap} frames")
                        reentries.append({
                            "player_id": player_id,
                            "exit_frame": exit_frame,
                            "reentry_frame": reentry_frame,
                            "gap_frames": gap,
                            "confidence": compute_confidence(current_track, next_track)
                        })

    logger.info(f"Found {len(reentries)} reentries")
    return {
        "status": "success",
        "reentries": reentries
    }

async def get_player_statistics(video_path: str, player_id: int) -> Dict[str, Any]:
    """Get statistics for a specific player"""
    logger.debug(f"Getting statistics for player {player_id} in video: {video_path}")
    
    # Get raw tracking data (not serialized)
    det = get_detector()
    trk = get_tracker()
    reid_ext = get_reid()

    tracks = []
    cap = cv2.VideoCapture(video_path)
    
    # Get video properties
    fps = int(cap.get(cv2.CAP_PROP_FPS))
    skip_frames = max(0, int(fps / 2.0) - 1)  # Default to 2 FPS
    
    frame_count = 0
    player_positions = []

    logger.debug("Starting video processing loop for player statistics")
    while True:
        ret, frame = cap.read()
        if not ret:
            break

        frame_count += 1
        
        # Skip frames if specified
        if skip_frames > 0 and frame_count % (skip_frames + 1) != 0:
            continue

        # Detect
        detections = det.detect_frame(frame)
        
        # Track
        active_tracks = trk.update(detections)
        
        # Check if our target player is in this frame
        for track in active_tracks:
            if track.get('id') == player_id and 'kf' in track:
                # Extract position from Kalman filter state
                state = track['kf'].x[:4].flatten()
                cx, cy, w, h = state
                # Convert to [x1, y1, x2, y2] format
                x1 = cx - w/2
                y1 = cy - h/2
                x2 = cx + w/2
                y2 = cy + h/2
                player_positions.append([x1, y1, x2, y2])

    cap.release()
    
    if not player_positions:
        logger.warning(f"Player {player_id} not found in video")
        return {"status": "error", "message": "Player not found"}

    logger.debug(f"Calculating statistics for player {player_id} with {len(player_positions)} positions")
    
    stats = {
        "player_id": player_id,
        "total_frames_visible": len(player_positions),
        "avg_speed": calculate_speed(player_positions),
        "total_distance": calculate_distance(player_positions),
        "heatmap": generate_heatmap(player_positions)
    }

    logger.info(f"Statistics calculated for player {player_id}")
    return {"status": "success", "statistics": stats}


# Helper functions
def _bbox_overlap(bbox1: List[float], bbox2: List[float]) -> float:
    """Calculate overlap ratio between two bounding boxes"""
    # Convert bbox1 from [cx, cy, w, h] to [x1, y1, x2, y2] if needed
    if len(bbox1) == 4:
        if bbox1[2] > bbox1[0] and bbox1[3] > bbox1[1]:  # Already in [x1, y1, x2, y2] format
            x1_1, y1_1, x2_1, y2_1 = bbox1
        else:  # Convert from [cx, cy, w, h] to [x1, y1, x2, y2]
            cx, cy, w, h = bbox1
            x1_1, y1_1 = cx - w/2, cy - h/2
            x2_1, y2_1 = cx + w/2, cy + h/2
    else:
        return 0.0
    
    x1_2, y1_2, x2_2, y2_2 = bbox2
    
    # Calculate intersection
    x1_i = max(x1_1, x1_2)
    y1_i = max(y1_1, y1_2)
    x2_i = min(x2_1, x2_2)
    y2_i = min(y2_1, y2_2)
    
    if x2_i <= x1_i or y2_i <= y1_i:
        return 0.0
    
    intersection = (x2_i - x1_i) * (y2_i - y1_i)
    area1 = (x2_1 - x1_1) * (y2_1 - y1_1)
    area2 = (x2_2 - x1_2) * (y2_2 - y1_2)
    union = area1 + area2 - intersection
    
    return intersection / (union + 1e-10)

def crop_player(frame: np.ndarray, bbox: List[float]) -> np.ndarray:
    """Crop player region from frame"""
    x1, y1, x2, y2 = map(int, bbox)
    h, w = frame.shape[:2]
    x1, y1 = max(0, x1), max(0, y1)
    x2, y2 = min(w, x2), min(h, y2)
    return frame[y1:y2, x1:x2]


def serialize_tracks(tracks: List) -> List[Dict]:
    """Serialize track data for JSON response"""
    serialized = []
    for track in tracks:
        # Extract position from Kalman filter state
        positions = []
        if 'kf' in track:
            # Get current position from Kalman filter state [cx, cy, w, h]
            state = track['kf'].x[:4].flatten()
            cx, cy, w, h = state
            # Convert to [x1, y1, x2, y2] format
            x1 = cx - w/2
            y1 = cy - h/2
            x2 = cx + w/2
            y2 = cy + h/2
            positions = [[x1, y1, x2, y2]]
        
        serialized.append({
            'id': track.get('id', -1),
            'positions': positions,
            'hits': track.get('hits', 0),
            'misses': track.get('misses', 0),
            'embeddings_count': len(track.get('embeddings', []))
        })
    return serialized


def serialize_tracks_by_frame(tracks_by_frame: List[List]) -> List[List[Dict]]:
    """Serialize track data organized by frame for video annotation"""
    serialized_frames = []
    for frame_tracks in tracks_by_frame:
        frame_data = []
        for track in frame_tracks:
            if 'kf' in track:
                # Get current position from Kalman filter state [cx, cy, w, h]
                state = track['kf'].x[:4].flatten()
                cx, cy, w, h = state
                # Convert to [x1, y1, x2, y2] format for bounding box
                x1 = cx - w/2
                y1 = cy - h/2
                x2 = cx + w/2
                y2 = cy + h/2
                
                frame_data.append({
                    'id': track.get('id', -1),
                    'bbox': [x1, y1, x2, y2],
                    'confidence': track.get('confidence', 0.0),
                    'hits': track.get('hits', 0),
                    'misses': track.get('misses', 0)
                })
        serialized_frames.append(frame_data)
    return serialized_frames


def is_same_player(track1: Dict, track2: Dict, threshold: float) -> bool:
    """Check if two tracks belong to same player using embeddings"""
    if 'embeddings' not in track1 or 'embeddings' not in track2:
        return False

    if not track1['embeddings'] or not track2['embeddings']:
        return False

    # Compare average embeddings
    emb1 = np.mean(track1['embeddings'], axis=0)
    emb2 = np.mean(track2['embeddings'], axis=0)

    # Cosine similarity
    similarity = np.dot(emb1, emb2) / (np.linalg.norm(emb1) * np.linalg.norm(emb2) + 1e-10)
    return similarity > threshold


def compute_confidence(track1: Dict, track2: Dict) -> float:
    """Compute confidence score for track matching"""
    if 'embeddings' not in track1 or 'embeddings' not in track2:
        return 0.0

    if not track1['embeddings'] or not track2['embeddings']:
        return 0.0

    emb1 = np.mean(track1['embeddings'], axis=0)
    emb2 = np.mean(track2['embeddings'], axis=0)
    similarity = np.dot(emb1, emb2) / (np.linalg.norm(emb1) * np.linalg.norm(emb2) + 1e-10)
    return float(similarity)


def calculate_speed(positions: List) -> float:
    """Calculate average speed from positions"""
    if len(positions) < 2:
        return 0.0

    total_distance = sum(
        np.linalg.norm(np.array(positions[i+1]) - np.array(positions[i]))
        for i in range(len(positions) - 1)
    )
    return total_distance / len(positions)


def calculate_distance(positions: List) -> float:
    """Calculate total distance traveled"""
    if len(positions) < 2:
        return 0.0

    return sum(
        np.linalg.norm(np.array(positions[i+1]) - np.array(positions[i]))
        for i in range(len(positions) - 1)
    )


def generate_heatmap(positions: List) -> List[List[int]]:
    """Generate position heatmap"""
    if not positions:
        return [[0] * 100 for _ in range(100)]

    # Simple binning of positions
    heatmap = np.zeros((100, 100), dtype=int)

    for pos in positions:
        if len(pos) >= 2:
            x, y = int(abs(pos[0]) % 100), int(abs(pos[1]) % 100)
            heatmap[y, x] += 1

    return heatmap.tolist()


async def main():
    """Main function to run the MCP server"""
    logger.info("Starting Football MCP Server")
    logger.info(f"Debug mode: {'ENABLED' if DEBUG_MODE else 'DISABLED'}")
    
    if DEBUG_MODE:
        logger.debug("Debug logging enabled - detailed logs will be written to football_mcp_debug.log")
        logger.debug("Server configuration:")
        logger.debug(f"  - Project root: {project_root}")
        logger.debug(f"  - Model path: data/models/best.pt")
        logger.debug(f"  - Log level: {logging.getLevelName(log_level)}")
    
    async with stdio_server() as (read_stream, write_stream):
        logger.info("MCP server running with stdio transport")
        await server.run(read_stream, write_stream, server.create_initialization_options())

if __name__ == "__main__":
    # Run the MCP server using stdio transport
    # To use SSE, run this server with Supergateway:
    # npx -y supergateway --stdio "python -m src.mcp_server.football_mcp" --port 8000
    
    print("Football MCP Server")
    print("==================")
    print(f"Debug mode: {'ENABLED' if DEBUG_MODE else 'DISABLED'}")
    print("MCP server running with stdio transport")
    print("To use SSE, run with Supergateway:")
    print("npx -y supergateway --stdio \"python -m src.mcp_server.football_mcp\" --port 8000")
    print("")
    print("To enable debug mode, set environment variable:")
    print("export DEBUG=true")
    print("")
    
    asyncio.run(main())
