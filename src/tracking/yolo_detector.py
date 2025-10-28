# src/detection/detector.py
"""
YOLOv11 Player Detection Module
Handles player detection in football videos
"""

import cv2
import numpy as np
from ultralytics import YOLO
from pathlib import Path
from typing import List, Dict, Tuple, Optional
import torch
import supervision as sv
from dataclasses import dataclass
import logging

# Set up logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

@dataclass
class Detection:
    """Single detection result"""
    bbox: List[float]  # [x1, y1, x2, y2]
    confidence: float
    class_id: int
    class_name: str
    frame_id: int

class YOLODetector:
    """
    YOLOv11 Player Detector
    Optimized for football player detection
    """
    
    def __init__(self, model_path: str = None, device: str = 'auto'):
        """
        Initialize YOLO detector
        
        Args:
            model_path: Path to trained model weights
            device: 'cuda', 'cpu', or 'auto'
        """
        self.device = self._setup_device(device)
        self.model = self._load_model(model_path)
        self.tracker = sv.ByteTrack()
        
        # Detection settings
        self.conf_threshold = 0.5
        self.iou_threshold = 0.45
        self.max_det = 30  # Max players on field
        
        logger.info(f"Detector initialized on {self.device}")
    
    def _setup_device(self, device: str) -> str:
        """Setup computation device"""
        if device == 'auto':
            return 'cuda' if torch.cuda.is_available() else 'cpu'
        return device
    
    def _load_model(self, model_path: Optional[str]) -> YOLO:
        """Load YOLO model"""
        if model_path and Path(model_path).exists():
            logger.info(f"Loading custom model from {model_path}")
            model = YOLO(model_path)
        else:
            logger.info("Loading pretrained YOLOv11 model")
            model = YOLO('yolov11n.pt')  # Download if not exists
        
        model.to(self.device)
        return model
    
    def detect_frame(self, frame: np.ndarray) -> List[Detection]:
        """
        Detect players in a single frame
        
        Args:
            frame: Input frame (BGR format)
        
        Returns:
            List of Detection objects
        """
        # Run inference
        results = self.model(
            frame,
            conf=self.conf_threshold,
            iou=self.iou_threshold,
            max_det=self.max_det,
            device=self.device,
            verbose=False
        )
        
        detections = []
        if results[0].boxes is not None:
            boxes = results[0].boxes
            for i in range(len(boxes)):
                # Extract detection info
                bbox = boxes.xyxy[i].cpu().numpy().tolist()
                conf = boxes.conf[i].cpu().numpy().item()
                cls = int(boxes.cls[i].cpu().numpy().item())
                
                detection = Detection(
                    bbox=bbox,
                    confidence=conf,
                    class_id=cls,
                    class_name='player',
                    frame_id=-1  # Set by caller
                )
                detections.append(detection)
        
        return detections
    
    def detect_video(self, video_path: str, 
                    skip_frames: int = 0,
                    target_fps: float = None,
                    show_progress: bool = True) -> Dict:
        """
        Detect players throughout entire video
        
        Args:
            video_path: Path to video file
            skip_frames: Process every N frames (0 = all frames)
            target_fps: Target processing rate in frames per second (overrides skip_frames)
            show_progress: Show progress bar
        
        Returns:
            Dictionary with detection results
        """
        cap = cv2.VideoCapture(video_path)
        
        # Get video properties
        fps = int(cap.get(cv2.CAP_PROP_FPS))
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        
        # Calculate skip_frames based on target_fps if provided
        if target_fps is not None:
            skip_frames = max(0, int(fps / target_fps) - 1)
            logger.info(f"Target FPS: {target_fps}, Video FPS: {fps}, Skip frames: {skip_frames}")
        
        logger.info(f"Processing video: {total_frames} frames @ {fps} FPS")
        
        all_detections = []
        frame_count = 0
        
        # Progress tracking
        if show_progress:
            from tqdm import tqdm
            pbar = tqdm(total=total_frames, desc="Detecting players")
        
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            
            # Skip frames if specified
            if skip_frames > 0 and frame_count % (skip_frames + 1) != 0:
                frame_count += 1
                if show_progress:
                    pbar.update(1)
                continue
            
            # Detect players
            detections = self.detect_frame(frame)
            
            # Add frame ID
            for det in detections:
                det.frame_id = frame_count
            
            all_detections.extend(detections)
            frame_count += 1
            
            if show_progress:
                pbar.update(1)
        
        cap.release()
        
        if show_progress:
            pbar.close()
        
        return {
            'detections': all_detections,
            'video_info': {
                'fps': fps,
                'total_frames': total_frames,
                'width': width,
                'height': height,
                'processed_frames': frame_count
            }
        }
    
    def detect_and_track(self, video_path: str, 
                        output_path: Optional[str] = None) -> Dict:
        """
        Detect and track players with visualization
        
        Args:
            video_path: Input video path
            output_path: Optional output video path for annotated video
        
        Returns:
            Tracking results
        """
        cap = cv2.VideoCapture(video_path)
        
        # Video writer setup if output requested
        if output_path:
            fps = int(cap.get(cv2.CAP_PROP_FPS))
            width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
            height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
            fourcc = cv2.VideoWriter_fourcc(*'mp4v')
            out = cv2.VideoWriter(output_path, fourcc, fps, (width, height))
        
        # Initialize annotator
        box_annotator = sv.BoxAnnotator()
        
        tracks = []
        frame_id = 0
        
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            
            # Detect
            results = self.model(frame)[0]
            
            # Convert to supervision format
            detections = sv.Detections.from_ultralytics(results)
            
            # Track
            detections = self.tracker.update_with_detections(detections)
            
            # Store tracking info
            if len(detections) > 0:
                frame_tracks = []
                for i in range(len(detections.xyxy)):
                    frame_tracks.append({
                        'track_id': detections.tracker_id[i] if detections.tracker_id is not None else -1,
                        'bbox': detections.xyxy[i].tolist(),
                        'confidence': detections.confidence[i] if detections.confidence is not None else 1.0,
                        'frame_id': frame_id
                    })
                tracks.append(frame_tracks)
            
            # Annotate frame if output requested
            if output_path:
                labels = [f"#{t_id}" for t_id in detections.tracker_id] if detections.tracker_id is not None else []
                annotated_frame = box_annotator.annotate(
                    scene=frame.copy(),
                    detections=detections,
                    labels=labels
                )
                out.write(annotated_frame)
            
            frame_id += 1
        
        cap.release()
        if output_path:
            out.release()
            logger.info(f"Annotated video saved to {output_path}")
        
        return {
            'tracks': tracks,
            'total_frames': frame_id
        }
    
    def train_on_custom_data(self, data_yaml: str, **kwargs):
        """
        Train YOLOv11 on custom football dataset
        
        Args:
            data_yaml: Path to dataset configuration
            **kwargs: Additional training arguments
        """
        # Default training configuration
        train_args = {
            'data': data_yaml,
            'epochs': 100,
            'imgsz': 640,
            'batch': 16,
            'device': self.device,
            'patience': 20,
            'save': True,
            'plots': True,
            'val': True,
            'name': 'football_player_model'
        }
        
        # Override with custom args
        train_args.update(kwargs)
        
        logger.info(f"Starting training with config: {train_args}")
        
        # Train model
        results = self.model.train(**train_args)
        
        # Save best model
        best_model_path = Path('runs/detect') / train_args['name'] / 'weights/best.pt'
        logger.info(f"Training complete! Best model saved to {best_model_path}")
        
        return results
    
    def evaluate(self, data_yaml: str) -> Dict:
        """
        Evaluate model performance
        
        Args:
            data_yaml: Path to test dataset
        
        Returns:
            Evaluation metrics
        """
        results = self.model.val(data=data_yaml)
        
        return {
            'mAP50': results.box.map50,
            'mAP50_95': results.box.map,
            'precision': results.box.mp,
            'recall': results.box.mr,
            'f1': 2 * (results.box.mp * results.box.mr) / (results.box.mp + results.box.mr + 1e-10)
        }
    
    def export_model(self, format: str = 'onnx'):
        """
        Export model for deployment
        
        Args:
            format: Export format (onnx, tflite, coreml, etc.)
        """
        export_path = self.model.export(format=format)
        logger.info(f"Model exported to {export_path}")
        return export_path


# Utility functions
def crop_player(frame: np.ndarray, bbox: List[float]) -> np.ndarray:
    """
    Crop player from frame
    
    Args:
        frame: Input frame
        bbox: Bounding box [x1, y1, x2, y2]
    
    Returns:
        Cropped player image
    """
    x1, y1, x2, y2 = map(int, bbox)
    
    # Ensure bbox is within frame bounds
    h, w = frame.shape[:2]
    x1 = max(0, x1)
    y1 = max(0, y1)
    x2 = min(w, x2)
    y2 = min(h, y2)
    
    return frame[y1:y2, x1:x2]


def calculate_iou(box1: List[float], box2: List[float]) -> float:
    """
    Calculate Intersection over Union
    
    Args:
        box1, box2: Bounding boxes [x1, y1, x2, y2]
    
    Returns:
        IoU score
    """
    x1 = max(box1[0], box2[0])
    y1 = max(box1[1], box2[1])
    x2 = min(box1[2], box2[2])
    y2 = min(box1[3], box2[3])
    
    intersection = max(0, x2 - x1) * max(0, y2 - y1)
    area1 = (box1[2] - box1[0]) * (box1[3] - box1[1])
    area2 = (box2[2] - box2[0]) * (box2[3] - box2[1])
    union = area1 + area2 - intersection
    
    return intersection / (union + 1e-10)


if __name__ == "__main__":
    # Test the detector
    detector = YOLODetector()
    
    # Test on sample video
    test_video = "data/raw_videos/sample_match.mp4"
    if Path(test_video).exists():
        results = detector.detect_and_track(
            test_video,
            output_path="data/outputs/tracked_match.mp4"
        )
        print(f"Tracked {len(results['tracks'])} frames")
    else:
        print("Please add a sample video to test")