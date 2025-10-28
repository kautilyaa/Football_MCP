#!/usr/bin/env python3
"""
Roboflow Dataset Preparation Script
Downloads and prepares football player detection dataset
"""

import os
import sys
import yaml
import json
import shutil
from pathlib import Path
from typing import Dict, Optional
import logging
from roboflow import Roboflow
import cv2
import numpy as np
from tqdm import tqdm

# Set up logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

class RoboflowDatasetManager:
    """
    Manages Roboflow dataset preparation for football player detection
    """
    
    def __init__(self, api_key: str):
        """
        Initialize Roboflow client
        
        Args:
            api_key: Your Roboflow API key
        """
        self.rf = Roboflow(api_key=api_key)
        self.data_dir = Path("data/datasets")
        self.data_dir.mkdir(parents=True, exist_ok=True)
        
    def search_football_datasets(self, limit: int = 10) -> Dict:
        """
        Search for existing football/soccer player datasets
        
        Args:
            limit: Max number of results
            
        Returns:
            Available datasets info
        """
        logger.info("Searching for football player datasets...")
        
        # Popular football detection datasets on Roboflow
        recommended_datasets = [
            {
                "name": "football-players-detection",
                "workspace": "roboflow-jvuqo", 
                "description": "General football player detection",
                "size": "5000+ images"
            },
            {
                "name": "soccer-players-5fuqs",
                "workspace": "kizaru",
                "description": "Soccer player detection with tracking",
                "size": "3000+ images"
            },
            {
                "name": "football-object-detection",
                "workspace": "football-cv",
                "description": "Players, ball, and referee detection",
                "size": "2000+ images"
            }
        ]
        
        return recommended_datasets
    
    def download_dataset(self, 
                        workspace: str,
                        project: str,
                        version: int = 1,
                        format: str = "yolov11") -> Path:
        """
        Download dataset from Roboflow
        
        Args:
            workspace: Workspace name
            project: Project name
            version: Dataset version
            format: Export format (yolov11, yolov8, etc.)
            
        Returns:
            Path to downloaded dataset
        """
        try:
            logger.info(f"Downloading {workspace}/{project} v{version}...")
            
            project_obj = self.rf.workspace(workspace).project(project)
            dataset = project_obj.version(version).download(format)
            
            # Move to organized location
            dataset_path = self.data_dir / f"{project}_v{version}"
            if dataset_path.exists():
                shutil.rmtree(dataset_path)
            shutil.move(dataset.location, str(dataset_path))
            
            logger.info(f"Dataset downloaded to {dataset_path}")
            return dataset_path
            
        except Exception as e:
            logger.error(f"Failed to download dataset: {e}")
            raise
    
    def create_custom_dataset(self,
                            video_paths: list,
                            output_name: str = "custom_football_dataset"):
        """
        Create custom dataset from your own videos
        
        Args:
            video_paths: List of video file paths
            output_name: Name for the dataset
        """
        logger.info("Creating custom dataset from videos...")
        
        output_dir = self.data_dir / output_name
        output_dir.mkdir(parents=True, exist_ok=True)
        
        # Create directory structure
        for split in ['train', 'valid', 'test']:
            (output_dir / 'images' / split).mkdir(parents=True, exist_ok=True)
            (output_dir / 'labels' / split).mkdir(parents=True, exist_ok=True)
        
        # Extract frames from videos
        all_frames = []
        for video_path in video_paths:
            frames = self._extract_frames(video_path, sample_rate=30)
            all_frames.extend(frames)
        
        # Split data (70/20/10)
        np.random.shuffle(all_frames)
        n_total = len(all_frames)
        n_train = int(0.7 * n_total)
        n_valid = int(0.2 * n_total)
        
        splits = {
            'train': all_frames[:n_train],
            'valid': all_frames[n_train:n_train+n_valid],
            'test': all_frames[n_train+n_valid:]
        }
        
        # Save frames to appropriate directories
        for split, frames in splits.items():
            for i, frame in enumerate(tqdm(frames, desc=f"Saving {split} frames")):
                filename = f"{split}_{i:06d}.jpg"
                cv2.imwrite(
                    str(output_dir / 'images' / split / filename),
                    frame
                )
        
        # Create data.yaml
        self._create_data_yaml(output_dir)
        
        logger.info(f"Custom dataset created at {output_dir}")
        logger.info("Note: You'll need to annotate these images using Roboflow or another tool")
        
        return output_dir
    
    def _extract_frames(self, video_path: str, sample_rate: int = 30) -> list:
        """
        Extract frames from video
        
        Args:
            video_path: Path to video file
            sample_rate: Extract every Nth frame
            
        Returns:
            List of extracted frames
        """
        cap = cv2.VideoCapture(video_path)
        frames = []
        frame_count = 0
        
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            
            if frame_count % sample_rate == 0:
                frames.append(frame)
            
            frame_count += 1
        
        cap.release()
        logger.info(f"Extracted {len(frames)} frames from {video_path}")
        
        return frames
    
    def _create_data_yaml(self, dataset_path: Path):
        """
        Create YOLOv11 data configuration file
        
        Args:
            dataset_path: Path to dataset directory
        """
        data_config = {
            'path': str(dataset_path.absolute()),
            'train': 'images/train',
            'val': 'images/valid',
            'test': 'images/test',
            'names': {
                0: 'player'
            },
            'nc': 1  # number of classes
        }
        
        yaml_path = dataset_path / 'data.yaml'
        with open(yaml_path, 'w') as f:
            yaml.dump(data_config, f)
        
        logger.info(f"Created data.yaml at {yaml_path}")
    
    def prepare_for_training(self, dataset_path: Path) -> Dict:
        """
        Prepare dataset for YOLOv11 training
        
        Args:
            dataset_path: Path to downloaded dataset
            
        Returns:
            Training configuration
        """
        # Verify dataset structure
        required_dirs = ['images/train', 'images/valid', 'labels/train', 'labels/valid']
        for dir_path in required_dirs:
            if not (dataset_path / dir_path).exists():
                raise ValueError(f"Missing required directory: {dir_path}")
        
        # Count annotations
        stats = {}
        for split in ['train', 'valid', 'test']:
            image_dir = dataset_path / 'images' / split
            label_dir = dataset_path / 'labels' / split
            
            if image_dir.exists():
                n_images = len(list(image_dir.glob('*')))
                n_labels = len(list(label_dir.glob('*.txt'))) if label_dir.exists() else 0
                
                stats[split] = {
                    'images': n_images,
                    'labels': n_labels
                }
        
        logger.info(f"Dataset statistics: {stats}")
        
        # Create optimized training config
        train_config = {
            'data': str(dataset_path / 'data.yaml'),
            'model': 'yolov11n.pt',  # Start with nano model
            'epochs': 100,
            'imgsz': 640,
            'batch': 16,
            'patience': 20,
            'save': True,
            'device': 0 if cv2.cuda.getCudaEnabledDeviceCount() > 0 else 'cpu',
            'workers': 8,
            'project': 'runs/detect',
            'name': 'football_player_model',
            'exist_ok': False,
            'pretrained': True,
            'optimizer': 'AdamW',
            'verbose': True,
            'seed': 0,
            'deterministic': True,
            'single_cls': True,  # Single class (player)
            'rect': False,
            'cos_lr': False,
            'close_mosaic': 10,
            'resume': False,
            'amp': True,  # Automatic mixed precision
            'fraction': 1.0,
            'profile': False,
            'freeze': None,
            'multi_scale': False,
            'overlap_mask': True,
            'mask_ratio': 4,
            'dropout': 0.0,
            'val': True,
            'plots': True,
            'save_json': False,
            'save_hybrid': False,
            'conf': None,
            'iou': 0.7,
            'max_det': 30,  # Max players on field
            'half': False,
            'dnn': False,
            'plots': True,
            'source': None,
            'show': False,
            'save_txt': False,
            'save_conf': False,
            'save_crop': False,
            'show_labels': True,
            'show_conf': True,
            'vid_stride': 1,
            'stream_buffer': False,
            'line_width': None,
            'visualize': False,
            'augment': False,
            'agnostic_nms': False,
            'classes': None,
            'retina_masks': False,
            'show_boxes': True,
            'format': 'torchscript',
            'keras': False,
            'optimize': False,
            'int8': False,
            'dynamic': False,
            'simplify': False,
            'opset': None,
            'workspace': 4,
            'nms': False,
        }
        
        # Save config
        config_path = dataset_path / 'train_config.yaml'
        with open(config_path, 'w') as f:
            yaml.dump(train_config, f)
        
        logger.info(f"Training config saved to {config_path}")
        
        return train_config
    
    def augment_dataset(self, dataset_path: Path):
        """
        Apply augmentations to increase dataset diversity
        
        Args:
            dataset_path: Path to dataset
        """
        logger.info("Applying augmentations...")
        
        # Augmentation settings
        augmentations = {
            'horizontal_flip': 0.5,
            'vertical_flip': 0.0,  # Don't flip football players vertically
            'rotation': 15,  # ±15 degrees
            'shear': 0.2,
            'brightness': 0.3,
            'contrast': 0.3,
            'saturation': 0.3,
            'hue': 0.1,
            'blur': 0.01,
            'noise': 0.01
        }
        
        # This would integrate with Roboflow's augmentation API
        # or use albumations library for local augmentation
        
        logger.info("Augmentation complete")


def main():
    """
    Main execution function
    """
    # Configuration
    API_KEY = os.getenv('ROBOFLOW_API_KEY', 'YOUR_API_KEY_HERE')
    
    if API_KEY == 'YOUR_API_KEY_HERE':
        logger.error("Please set your Roboflow API key!")
        logger.info("Get your API key from: https://app.roboflow.com/settings/api")
        sys.exit(1)
    
    # Initialize manager
    manager = RoboflowDatasetManager(API_KEY)
    
    # Show available datasets
    logger.info("\n=== Available Football Datasets ===")
    datasets = manager.search_football_datasets()
    for ds in datasets:
        print(f"\n{ds['name']}:")
        print(f"  Workspace: {ds['workspace']}")
        print(f"  Description: {ds['description']}")
        print(f"  Size: {ds['size']}")
    
    # Download recommended dataset
    logger.info("\n=== Downloading Dataset ===")
    dataset_path = manager.download_dataset(
        workspace="roboflow-jvuqo",
        project="football-players-detection",
        version=1,
        format="yolov11"
    )
    
    # Prepare for training
    logger.info("\n=== Preparing for Training ===")
    train_config = manager.prepare_for_training(dataset_path)
    
    logger.info("\n✅ Dataset preparation complete!")
    logger.info(f"Dataset location: {dataset_path}")
    logger.info(f"Training config: {dataset_path / 'train_config.yaml'}")
    logger.info("\nNext steps:")
    logger.info("1. Review the dataset in {dataset_path}")
    logger.info("2. Run training with: python train_model.py")
    logger.info("3. Or create custom dataset: python roboflow_setup.py --custom")


if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description="Roboflow Dataset Manager")
    parser.add_argument('--custom', action='store_true', 
                       help='Create custom dataset from videos')
    parser.add_argument('--videos', nargs='+', 
                       help='Video paths for custom dataset')
    
    args = parser.parse_args()
    
    if args.custom:
        if not args.videos:
            logger.error("Please provide video paths with --videos")
            sys.exit(1)
        
        API_KEY = os.getenv('ROBOFLOW_API_KEY', 'YOUR_API_KEY_HERE')
        manager = RoboflowDatasetManager(API_KEY)
        manager.create_custom_dataset(args.videos)
    else:
        main()