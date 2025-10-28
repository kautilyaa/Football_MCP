#!/usr/bin/env python3
"""
YOLO Inference Script for Football Player Detection
Runs inference on a sample video using the trained model
"""

import os
import sys
import argparse
import logging
from pathlib import Path
from typing import Optional
import cv2
import numpy as np
from ultralytics import YOLO
import supervision as sv

# Add src to path to import our detector
sys.path.append(str(Path(__file__).parent / "src"))
from src.tracking.yolo_detector import YOLODetector

# Setup logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

def run_simple_inference(video_path: str, model_path: str, output_path: Optional[str] = None):
    """
    Run simple inference on video using YOLO directly
    
    Args:
        video_path: Path to input video
        model_path: Path to trained model
        output_path: Optional output video path
    """
    logger.info(f"Loading model from {model_path}")
    model = YOLO(model_path)
    
    logger.info(f"Processing video: {video_path}")
    
    # Open video
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise ValueError(f"Could not open video: {video_path}")
    
    # Get video properties
    fps = int(cap.get(cv2.CAP_PROP_FPS))
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    
    logger.info(f"Video properties: {width}x{height} @ {fps} FPS, {total_frames} frames")
    
    # Setup video writer if output requested
    out = None
    if output_path:
        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
        out = cv2.VideoWriter(output_path, fourcc, fps, (width, height))
        logger.info(f"Output video will be saved to: {output_path}")
    
    # Setup annotator
    box_annotator = sv.BoxAnnotator()
    
    frame_count = 0
    total_detections = 0
    
    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            
            # Run inference
            results = model(frame, conf=0.5, verbose=False)[0]
            
            # Convert to supervision format for visualization
            detections = sv.Detections.from_ultralytics(results)
            
            # Count detections
            if len(detections) > 0:
                total_detections += len(detections)
            
            # Annotate frame
            if output_path or frame_count % 30 == 0:  # Show every 30th frame
                labels = [
                    f"Player {i+1}: {conf:.2f}" 
                    for i, conf in enumerate(detections.confidence) 
                    if detections.confidence is not None
                ]
                
                annotated_frame = box_annotator.annotate(
                    scene=frame.copy(),
                    detections=detections
                )
                
                # Add labels manually
                if len(detections) > 0 and detections.xyxy is not None:
                    for i, (bbox, label) in enumerate(zip(detections.xyxy, labels)):
                        x1, y1, x2, y2 = bbox.astype(int)
                        cv2.putText(annotated_frame, label, 
                                   (x1, y1 - 10), cv2.FONT_HERSHEY_SIMPLEX, 
                                   0.5, (0, 255, 0), 2)
                
                # Add frame info
                cv2.putText(annotated_frame, f"Frame: {frame_count}", 
                           (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
                cv2.putText(annotated_frame, f"Detections: {len(detections)}", 
                           (10, 70), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
                
                if output_path:
                    out.write(annotated_frame)
                
                # Show frame (optional)
                if frame_count % 30 == 0:
                    cv2.imshow('YOLO Inference', annotated_frame)
                    if cv2.waitKey(1) & 0xFF == ord('q'):
                        logger.info("Stopping inference...")
                        break
            
            frame_count += 1
            
            # Progress update
            if frame_count % 100 == 0:
                progress = (frame_count / total_frames) * 100
                logger.info(f"Progress: {progress:.1f}% ({frame_count}/{total_frames} frames)")
    
    except KeyboardInterrupt:
        logger.info("Inference interrupted by user")
    
    finally:
        # Cleanup
        cap.release()
        if out:
            out.release()
        cv2.destroyAllWindows()
    
    logger.info(f"Inference complete!")
    logger.info(f"Processed {frame_count} frames")
    logger.info(f"Total detections: {total_detections}")
    logger.info(f"Average detections per frame: {total_detections/frame_count:.2f}")

def run_advanced_inference(video_path: str, model_path: str, output_path: Optional[str] = None):
    """
    Run advanced inference using the YOLODetector class with tracking
    
    Args:
        video_path: Path to input video
        model_path: Path to trained model
        output_path: Optional output video path
    """
    logger.info("Using advanced YOLODetector with tracking")
    
    # Initialize detector
    detector = YOLODetector(model_path=model_path)
    
    # Run detection and tracking
    results = detector.detect_and_track(
        video_path=video_path,
        output_path=output_path
    )
    
    logger.info(f"Tracking complete!")
    logger.info(f"Processed {results['total_frames']} frames")
    logger.info(f"Total track frames: {len(results['tracks'])}")

def main():
    """Main inference pipeline"""
    parser = argparse.ArgumentParser(description="Run YOLO inference on football video")
    parser.add_argument('--video', type=str, default='temp/video.mp4',
                       help='Path to input video')
    parser.add_argument('--model', type=str, default='data/models/best.pt',
                       help='Path to trained model')
    parser.add_argument('--output', type=str, default='output_inference.mp4',
                       help='Path to output video')
    parser.add_argument('--no-output', action='store_true',
                       help='Skip saving output video')
    parser.add_argument('--advanced', action='store_true',
                       help='Use advanced detector with tracking')
    parser.add_argument('--conf', type=float, default=0.5,
                       help='Confidence threshold')
    
    args = parser.parse_args()
    
    # Validate inputs
    if not Path(args.video).exists():
        logger.error(f"Video file not found: {args.video}")
        sys.exit(1)
    
    if not Path(args.model).exists():
        logger.error(f"Model file not found: {args.model}")
        sys.exit(1)
    
    output_path = None if args.no_output else args.output
    
    try:
        logger.info("=" * 60)
        logger.info("YOLO Football Player Detection Inference")
        logger.info("=" * 60)
        logger.info(f"Input video: {args.video}")
        logger.info(f"Model: {args.model}")
        logger.info(f"Output: {output_path or 'None'}")
        logger.info(f"Confidence threshold: {args.conf}")
        logger.info(f"Mode: {'Advanced (with tracking)' if args.advanced else 'Simple'}")
        logger.info("=" * 60)
        
        if args.advanced:
            run_advanced_inference(args.video, args.model, output_path)
        else:
            run_simple_inference(args.video, args.model, output_path)
        
        logger.info("✅ Inference completed successfully!")
        
    except Exception as e:
        logger.error(f"❌ Inference failed: {e}")
        sys.exit(1)

if __name__ == "__main__":
    main()
