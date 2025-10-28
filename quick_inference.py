#!/usr/bin/env python3
"""
Quick YOLO Inference Script
Simple script to run inference on a video with minimal output
"""

import sys
from pathlib import Path
from ultralytics import YOLO
import cv2

def quick_inference(video_path: str, model_path: str):
    """Run quick inference without saving output video"""
    print(f"Loading model: {model_path}")
    model = YOLO(model_path)
    
    print(f"Processing video: {video_path}")
    
    # Open video
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        print(f"Error: Could not open video {video_path}")
        return
    
    frame_count = 0
    total_detections = 0
    
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        
        # Run inference
        results = model(frame, conf=0.5, verbose=False)[0]
        
        # Count detections
        if results.boxes is not None:
            detections = len(results.boxes)
            total_detections += detections
            
            # Print detection info every 50 frames
            if frame_count % 50 == 0:
                print(f"Frame {frame_count}: {detections} detections")
        
        frame_count += 1
        
        # Show progress every 100 frames
        if frame_count % 100 == 0:
            print(f"Progress: {frame_count} frames processed")
    
    cap.release()
    
    print(f"\nInference complete!")
    print(f"Total frames: {frame_count}")
    print(f"Total detections: {total_detections}")
    print(f"Average detections per frame: {total_detections/frame_count:.2f}")

if __name__ == "__main__":
    video_path = "/Users/arunbhyashaswi/Downloads/117_1.mp4"
    model_path = "data/models/best.pt"
    
    if len(sys.argv) > 1:
        video_path = sys.argv[1]
    if len(sys.argv) > 2:
        model_path = sys.argv[2]
    
    quick_inference(video_path, model_path)
