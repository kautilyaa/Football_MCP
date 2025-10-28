import json
import asyncio
import sys
from pathlib import Path
from typing import Any, Dict, List
import cv2
import numpy as np

# Add project root to path
project_root = Path(__file__).parent.parent.parent
sys.path.insert(0, str(project_root))

from mcp.server import Server
from mcp import Tool, Resource
from mcp.server.models import InitializationOptions
import mcp.types as types

from src.tracking.yolo_detector import YOLODetector
from src.tracking.kalman_tracker import KalmanTracker
from src.reid.feature_extractor import FeatureExtractor

class FootballMCPServer:
    def __init__(self):
        self.server = Server("football-reid-server")
        self.detector = YOLODetector("data/models/best.pt")
        self.tracker = KalmanTracker()
        self.reid = FeatureExtractor()
        self.setup_tools()
        
    def setup_tools(self):
        @self.server.tool()
        async def detect_players(video_path: str) -> Dict[str, Any]:
            """Detect players in video frames"""
            detections = self.detector.detect_video(video_path)
            return {
                "status": "success",
                "total_detections": len(detections),
                "detections": detections
            }
        
        @self.server.tool()
        async def track_players(video_path: str) -> Dict[str, Any]:
            """Track players across video with re-identification"""
            tracks = []
            cap = cv2.VideoCapture(video_path)
            
            while True:
                ret, frame = cap.read()
                if not ret:
                    break
                
                # Detect
                detections = self.detector.detect_frame(frame)
                
                # Track
                active_tracks = self.tracker.update(detections)
                
                # Extract ReID features for each track
                for track in active_tracks:
                    bbox = track['kf'].x[:4].flatten()
                    crop = self.crop_player(frame, bbox)
                    features = self.reid.extract(crop)
                    track['embeddings'].append(features)
                
                tracks.append(active_tracks)
            
            cap.release()
            return {
                "status": "success",
                "total_tracks": len(tracks),
                "tracks": self.serialize_tracks(tracks)
            }
        
        @self.server.tool()
        async def find_reentries(video_path: str, similarity_threshold: float = 0.8) -> Dict[str, Any]:
            """Find players who left and re-entered the frame"""
            reentries = []
            all_tracks = await self.track_players(video_path)
            
            # Compare embeddings across tracks
            for i, track1 in enumerate(all_tracks['tracks']):
                for j, track2 in enumerate(all_tracks['tracks'][i+1:], i+1):
                    if self.is_same_player(track1, track2, similarity_threshold):
                        reentries.append({
                            "player_id": track1['id'],
                            "exit_frame": track1['last_frame'],
                            "reentry_frame": track2['first_frame'],
                            "confidence": self.compute_confidence(track1, track2)
                        })
            
            return {
                "status": "success",
                "reentries": reentries
            }
        
        @self.server.tool()
        async def get_player_statistics(video_path: str, player_id: int) -> Dict[str, Any]:
            """Get statistics for a specific player"""
            tracks = await self.track_players(video_path)
            player_track = next((t for t in tracks['tracks'] if t['id'] == player_id), None)
            
            if not player_track:
                return {"status": "error", "message": "Player not found"}
            
            stats = {
                "player_id": player_id,
                "total_frames_visible": len(player_track['positions']),
                "avg_speed": self.calculate_speed(player_track['positions']),
                "total_distance": self.calculate_distance(player_track['positions']),
                "heatmap": self.generate_heatmap(player_track['positions'])
            }
            
            return {"status": "success", "statistics": stats}

    def crop_player(self, frame: np.ndarray, bbox: List[float]) -> np.ndarray:
        """Crop player region from frame"""
        x1, y1, x2, y2 = map(int, bbox)
        h, w = frame.shape[:2]
        x1, y1 = max(0, x1), max(0, y1)
        x2, y2 = min(w, x2), min(h, y2)
        return frame[y1:y2, x1:x2]

    def serialize_tracks(self, tracks: List) -> List[Dict]:
        """Serialize track data for JSON response"""
        serialized = []
        for track in tracks:
            serialized.append({
                'id': track.get('id', -1),
                'positions': [list(pos) for pos in track.get('positions', [])],
                'first_frame': track.get('first_frame', 0),
                'last_frame': track.get('last_frame', 0),
            })
        return serialized

    def is_same_player(self, track1: Dict, track2: Dict, threshold: float) -> bool:
        """Check if two tracks belong to same player using embeddings"""
        if 'embeddings' not in track1 or 'embeddings' not in track2:
            return False

        # Compare average embeddings
        emb1 = np.mean(track1['embeddings'], axis=0)
        emb2 = np.mean(track2['embeddings'], axis=0)

        # Cosine similarity
        similarity = np.dot(emb1, emb2) / (np.linalg.norm(emb1) * np.linalg.norm(emb2))
        return similarity > threshold

    def compute_confidence(self, track1: Dict, track2: Dict) -> float:
        """Compute confidence score for track matching"""
        emb1 = np.mean(track1['embeddings'], axis=0)
        emb2 = np.mean(track2['embeddings'], axis=0)
        similarity = np.dot(emb1, emb2) / (np.linalg.norm(emb1) * np.linalg.norm(emb2))
        return float(similarity)

    def calculate_speed(self, positions: List) -> float:
        """Calculate average speed from positions"""
        if len(positions) < 2:
            return 0.0

        total_distance = sum(
            np.linalg.norm(np.array(positions[i+1]) - np.array(positions[i]))
            for i in range(len(positions) - 1)
        )
        return total_distance / len(positions)

    def calculate_distance(self, positions: List) -> float:
        """Calculate total distance traveled"""
        if len(positions) < 2:
            return 0.0

        return sum(
            np.linalg.norm(np.array(positions[i+1]) - np.array(positions[i]))
            for i in range(len(positions) - 1)
        )

    def generate_heatmap(self, positions: List) -> List[List[int]]:
        """Generate position heatmap"""
        # Simple binning of positions
        heatmap = np.zeros((100, 100), dtype=int)

        for pos in positions:
            x, y = int(pos[0] % 100), int(pos[1] % 100)
            heatmap[y, x] += 1

        return heatmap.tolist()

    async def run(self):
        async with self.server:
            await self.server.wait_for_shutdown()


async def main():
    """Main entry point for MCP server"""
    server = FootballMCPServer()
    await server.run()


if __name__ == "__main__":
    asyncio.run(main())