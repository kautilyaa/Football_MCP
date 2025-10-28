#!/usr/bin/env python3
"""
YOLOv11 Training Script for Football Player Detection
Complete training pipeline with evaluation and export
"""

import os
import sys
import yaml
import torch
import logging
from pathlib import Path
from datetime import datetime
from ultralytics import YOLO
import matplotlib.pyplot as plt
import numpy as np
from typing import Dict, Optional

# Setup logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

class FootballYOLOTrainer:
    """
    YOLOv11 trainer for football player detection
    """
    
    def __init__(self, config_path: Optional[str] = None):
        """
        Initialize trainer
        
        Args:
            config_path: Path to training configuration
        """
        self.config = self._load_config(config_path)
        self.device = self._setup_device()
        self.model = None
        self.results = None
        
    def _load_config(self, config_path: Optional[str]) -> Dict:
        """Load training configuration"""
        if config_path and Path(config_path).exists():
            with open(config_path, 'r') as f:
                config = yaml.safe_load(f)
            logger.info(f"Loaded config from {config_path}")
        else:
            # Default configuration
            config = {
                'data': 'data/datasets/football-players/data.yaml',
                'model': 'yolov11m.pt',  # nano, s, m, l, x variants
                'epochs': 100,
                'imgsz': 640,
                'batch': 16,
                'patience': 20,
                'device': 'auto',
                'workers': 8,
                'project': 'runs/detect',
                'name': f'football_{datetime.now().strftime("%Y%m%d_%H%M%S")}',
                'optimizer': 'AdamW',
                'lr0': 0.001,
                'lrf': 0.01,
                'momentum': 0.937,
                'weight_decay': 0.0005,
                'warmup_epochs': 3.0,
                'warmup_momentum': 0.8,
                'warmup_bias_lr': 0.1,
                'box': 0.05,
                'cls': 0.5,
                'cls_pw': 1.0,
                'obj': 1.0,
                'obj_pw': 1.0,
                'iou_t': 0.20,
                'anchor_t': 4.0,
                'fl_gamma': 0.0,
                'hsv_h': 0.015,
                'hsv_s': 0.7,
                'hsv_v': 0.4,
                'degrees': 0.0,
                'translate': 0.1,
                'scale': 0.5,
                'shear': 0.0,
                'perspective': 0.0,
                'flipud': 0.0,
                'fliplr': 0.5,
                'mosaic': 1.0,
                'mixup': 0.0,
                'copy_paste': 0.0,
                'save': True,
                'save_period': -1,
                'cache': False,
                'resume': False,
                'nosave': False,
                'val': True,
                'split': 'val',
                'save_json': False,
                'save_hybrid': False,
                'conf': None,
                'iou': 0.7,
                'max_det': 300,
                'half': False,
                'dnn': False,
                'plots': True,
                'source': None,
                'rect': False,
                'cos_lr': False,
                'label_smoothing': 0.0,
                'dropout': 0.0,
                'verbose': True,
                'seed': 0,
                'deterministic': True,
                'single_cls': False,
                'image_weights': False,
                'multi_scale': False,
                'noplots': False,
                'evolve': False,
                'bucket': '',
                'exist_ok': False,
                'quad': False,
                'linear_lr': False,
                'overlap_mask': True,
                'mask_ratio': 4,
                'freeze': None,
                'v5loader': False,
            }
            logger.info("Using default configuration")
        
        return config
    
    def _setup_device(self) -> str:
        """Setup computation device"""
        if self.config['device'] == 'auto':
            if torch.cuda.is_available():
                device = 'cuda'
                logger.info(f"Using GPU: {torch.cuda.get_device_name(0)}")
            else:
                device = 'cpu'
                logger.info("Using CPU (GPU not available)")
        else:
            device = self.config['device']
        
        return device
    
    def train(self):
        """
        Train YOLOv11 model
        """
        logger.info("=" * 50)
        logger.info("Starting YOLOv11 Training")
        logger.info("=" * 50)
        
        # Initialize model
        logger.info(f"Loading base model: {self.config['model']}")
        self.model = YOLO(self.config['model'])
        
        # Update config with device
        self.config['device'] = self.device
        
        # Train
        logger.info("Training configuration:")
        for key, value in self.config.items():
            logger.info(f"  {key}: {value}")
        
        self.results = self.model.train(**self.config)
        
        logger.info("Training completed successfully!")
        
        # Save results
        self._save_training_results()
        
        return self.results
    
    def evaluate(self, data_path: Optional[str] = None) -> Dict:
        """
        Evaluate trained model
        
        Args:
            data_path: Path to validation data
            
        Returns:
            Evaluation metrics
        """
        if self.model is None:
            raise ValueError("No model to evaluate. Train first or load a model.")
        
        data = data_path or self.config['data']
        logger.info(f"Evaluating model on {data}")
        
        metrics = self.model.val(data=data)
        
        eval_results = {
            'mAP50': float(metrics.box.map50),
            'mAP50-95': float(metrics.box.map),
            'precision': float(metrics.box.mp),
            'recall': float(metrics.box.mr),
            'f1_score': float(2 * metrics.box.mp * metrics.box.mr / (metrics.box.mp + metrics.box.mr + 1e-10))
        }
        
        logger.info("Evaluation Results:")
        for metric, value in eval_results.items():
            logger.info(f"  {metric}: {value:.4f}")
        
        return eval_results
    
    def export(self, format: str = 'onnx', optimize: bool = True):
        """
        Export model for deployment
        
        Args:
            format: Export format (onnx, tensorrt, coreml, etc.)
            optimize: Whether to optimize for inference
        """
        if self.model is None:
            raise ValueError("No model to export. Train first or load a model.")
        
        logger.info(f"Exporting model to {format} format...")
        
        export_path = self.model.export(
            format=format,
            optimize=optimize,
            imgsz=self.config['imgsz'],
            half=False,
            dynamic=True if format == 'onnx' else False,
            simplify=True if format == 'onnx' else False,
            opset=12 if format == 'onnx' else None
        )
        
        logger.info(f"Model exported to: {export_path}")
        
        return export_path
    
    def _save_training_results(self):
        """Save training results and plots"""
        if self.results is None:
            return
        
        results_dir = Path(self.config['project']) / self.config['name']
        
        # Save metrics plot
        if hasattr(self.results, 'results_dict'):
            self._plot_metrics(self.results.results_dict, results_dir)
        
        # Save config
        config_path = results_dir / 'training_config.yaml'
        with open(config_path, 'w') as f:
            yaml.dump(self.config, f)
        
        logger.info(f"Results saved to {results_dir}")
    
    def _plot_metrics(self, results: Dict, save_dir: Path):
        """Plot training metrics"""
        fig, axes = plt.subplots(2, 2, figsize=(12, 10))
        
        # Loss plots
        epochs = range(1, len(results.get('train/box_loss', [])) + 1)
        
        # Box loss
        axes[0, 0].plot(epochs, results.get('train/box_loss', []), label='Train')
        axes[0, 0].plot(epochs, results.get('val/box_loss', []), label='Val')
        axes[0, 0].set_title('Box Loss')
        axes[0, 0].set_xlabel('Epoch')
        axes[0, 0].set_ylabel('Loss')
        axes[0, 0].legend()
        axes[0, 0].grid(True)
        
        # Class loss
        axes[0, 1].plot(epochs, results.get('train/cls_loss', []), label='Train')
        axes[0, 1].plot(epochs, results.get('val/cls_loss', []), label='Val')
        axes[0, 1].set_title('Classification Loss')
        axes[0, 1].set_xlabel('Epoch')
        axes[0, 1].set_ylabel('Loss')
        axes[0, 1].legend()
        axes[0, 1].grid(True)
        
        # mAP
        axes[1, 0].plot(epochs, results.get('metrics/mAP_0.5', []))
        axes[1, 0].set_title('mAP@0.5')
        axes[1, 0].set_xlabel('Epoch')
        axes[1, 0].set_ylabel('mAP')
        axes[1, 0].grid(True)
        
        # Precision/Recall
        axes[1, 1].plot(epochs, results.get('metrics/precision', []), label='Precision')
        axes[1, 1].plot(epochs, results.get('metrics/recall', []), label='Recall')
        axes[1, 1].set_title('Precision & Recall')
        axes[1, 1].set_xlabel('Epoch')
        axes[1, 1].set_ylabel('Score')
        axes[1, 1].legend()
        axes[1, 1].grid(True)
        
        plt.tight_layout()
        plt.savefig(save_dir / 'training_metrics.png', dpi=150)
        plt.close()
    
    def load_checkpoint(self, checkpoint_path: str):
        """
        Load a trained model checkpoint
        
        Args:
            checkpoint_path: Path to model weights
        """
        logger.info(f"Loading checkpoint from {checkpoint_path}")
        self.model = YOLO(checkpoint_path)
        logger.info("Checkpoint loaded successfully")
    
    def hyperparameter_tuning(self, n_iterations: int = 10):
        """
        Perform hyperparameter tuning
        
        Args:
            n_iterations: Number of tuning iterations
        """
        logger.info(f"Starting hyperparameter tuning for {n_iterations} iterations...")
        
        # This would integrate with Ray Tune or Optuna
        # For now, using YOLO's built-in evolution
        
        self.model = YOLO(self.config['model'])
        
        # Evolve hyperparameters
        for i in range(n_iterations):
            logger.info(f"Iteration {i+1}/{n_iterations}")
            
            # Modify hyperparameters
            self.config['lr0'] = np.random.uniform(0.0001, 0.01)
            self.config['momentum'] = np.random.uniform(0.8, 0.98)
            self.config['weight_decay'] = np.random.uniform(0.0001, 0.001)
            
            # Train with new hyperparameters
            results = self.model.train(**self.config)
            
            # Log results
            logger.info(f"mAP@0.5: {results.results_dict.get('metrics/mAP_0.5', [])[-1]:.4f}")
        
        logger.info("Hyperparameter tuning complete")


def main():
    """Main training pipeline"""
    import argparse
    
    parser = argparse.ArgumentParser(description="Train YOLOv11 for Football Player Detection")
    parser.add_argument('--config', type=str, help='Path to training config')
    parser.add_argument('--data', type=str, help='Path to dataset yaml')
    parser.add_argument('--model', type=str, default='yolov11n.pt', 
                       choices=['yolov11n.pt', 'yolov11s.pt', 'yolov11m.pt', 
                               'yolov11l.pt', 'yolov11x.pt'],
                       help='Model variant')
    parser.add_argument('--epochs', type=int, default=100, help='Number of epochs')
    parser.add_argument('--batch', type=int, default=16, help='Batch size')
    parser.add_argument('--imgsz', type=int, default=640, help='Image size')
    parser.add_argument('--export', type=str, help='Export format after training')
    parser.add_argument('--tune', action='store_true', help='Perform hyperparameter tuning')
    
    args = parser.parse_args()
    
    # Create trainer
    trainer = FootballYOLOTrainer(args.config)
    
    # Override config with command line arguments
    if args.data:
        trainer.config['data'] = args.data
    if args.model:
        trainer.config['model'] = args.model
    if args.epochs:
        trainer.config['epochs'] = args.epochs
    if args.batch:
        trainer.config['batch'] = args.batch
    if args.imgsz:
        trainer.config['imgsz'] = args.imgsz
    
    try:
        # Hyperparameter tuning
        if args.tune:
            trainer.hyperparameter_tuning()
        else:
            # Train model
            trainer.train()
            
            # Evaluate
            metrics = trainer.evaluate()
            
            # Export if requested
            if args.export:
                trainer.export(format=args.export)
        
        logger.info("✅ Training pipeline completed successfully!")
        
    except Exception as e:
        logger.error(f"❌ Training failed: {e}")
        sys.exit(1)


if __name__ == "__main__":
    main()