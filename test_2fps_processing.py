#!/usr/bin/env python3
"""
Test script to demonstrate 2 FPS processing
"""

import sys
from pathlib import Path

# Add project root to path
project_root = Path(__file__).parent
sys.path.insert(0, str(project_root))

from src.tracking.yolo_detector import YOLODetector

def test_2fps_processing():
    """Test processing at 2 FPS"""
    print("Testing 2 FPS processing...")
    
    # Initialize detector
    detector = YOLODetector()
    
    # Test video path (you'll need to provide a real video)
    test_video = "temp/video.mp4"
    
    if not Path(test_video).exists():
        print(f"❌ Test video not found: {test_video}")
        print("Please add a test video to temp/video.mp4")
        return
    
    print(f"📹 Processing video: {test_video}")
    
    # Process at 2 FPS
    results = detector.detect_video(
        test_video, 
        target_fps=2.0,
        show_progress=True
    )
    
    print(f"✅ Processing complete!")
    print(f"📊 Total detections: {len(results['detections'])}")
    print(f"🎬 Video info: {results['video_info']}")
    
    # Calculate actual processing rate
    video_info = results['video_info']
    if video_info.get('fps') and video_info.get('processed_frames'):
        actual_fps = video_info['processed_frames'] / (video_info['total_frames'] / video_info['fps'])
        print(f"⚡ Actual processing rate: {actual_fps:.2f} FPS")

if __name__ == "__main__":
    test_2fps_processing()
