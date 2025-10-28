import numpy as np
from filterpy.kalman import KalmanFilter
from scipy.optimize import linear_sum_assignment

class KalmanTracker:
    def __init__(self):
        self.tracks = []
        self.track_id_counter = 0
        
    def create_kalman_filter(self, bbox):
        kf = KalmanFilter(dim_x=7, dim_z=4)
        
        # State: [x, y, w, h, dx, dy, dw]
        kf.x[:4] = self.bbox_to_z(bbox)
        kf.F = np.array([
            [1, 0, 0, 0, 1, 0, 0],
            [0, 1, 0, 0, 0, 1, 0],
            [0, 0, 1, 0, 0, 0, 1],
            [0, 0, 0, 1, 0, 0, 0],
            [0, 0, 0, 0, 1, 0, 0],
            [0, 0, 0, 0, 0, 1, 0],
            [0, 0, 0, 0, 0, 0, 1]
        ])
        
        kf.H = np.array([
            [1, 0, 0, 0, 0, 0, 0],
            [0, 1, 0, 0, 0, 0, 0],
            [0, 0, 1, 0, 0, 0, 0],
            [0, 0, 0, 1, 0, 0, 0]
        ])
        
        kf.R *= 10
        kf.P *= 100
        kf.Q[-1, -1] *= 0.01
        kf.Q[4:, 4:] *= 0.01
        
        return kf
    
    def bbox_to_z(self, bbox):
        """Convert [x1, y1, x2, y2] to [cx, cy, w, h]"""
        w = bbox[2] - bbox[0]
        h = bbox[3] - bbox[1]
        cx = bbox[0] + w/2
        cy = bbox[1] + h/2
        return np.array([cx, cy, w, h]).reshape((4, 1))
    
    def associate(self, detections):
        """Associate detections with existing tracks using Hungarian algorithm"""
        if len(self.tracks) == 0:
            return [], list(range(len(detections))), []
        
        # Calculate cost matrix (IoU-based distance)
        cost_matrix = np.zeros((len(detections), len(self.tracks)))
        
        for i, detection in enumerate(detections):
            # Handle both Detection objects and raw bbox lists
            if hasattr(detection, 'bbox'):
                detection_bbox = detection.bbox
            else:
                detection_bbox = detection
                
            for j, track in enumerate(self.tracks):
                # Get predicted state from Kalman filter
                predicted_bbox = track['kf'].x[:4].flatten()
                # Convert to [x1, y1, x2, y2] format
                pred_x1 = predicted_bbox[0] - predicted_bbox[2]/2
                pred_y1 = predicted_bbox[1] - predicted_bbox[3]/2
                pred_x2 = predicted_bbox[0] + predicted_bbox[2]/2
                pred_y2 = predicted_bbox[1] + predicted_bbox[3]/2
                predicted_bbox_format = [pred_x1, pred_y1, pred_x2, pred_y2]
                
                # Calculate IoU distance (1 - IoU)
                iou = self.calculate_iou(detection_bbox, predicted_bbox_format)
                cost_matrix[i, j] = 1 - iou
        
        # Use Hungarian algorithm to find optimal assignment
        row_indices, col_indices = linear_sum_assignment(cost_matrix)
        
        # Filter assignments based on IoU threshold
        matched = []
        unmatched_dets = list(range(len(detections)))
        unmatched_tracks = list(range(len(self.tracks)))
        
        for i, j in zip(row_indices, col_indices):
            if cost_matrix[i, j] < 0.3:  # IoU > 0.7 threshold
                matched.append((i, j))
                unmatched_dets.remove(i)
                unmatched_tracks.remove(j)
        
        return matched, unmatched_dets, unmatched_tracks
    
    def calculate_iou(self, bbox1, bbox2):
        """Calculate Intersection over Union (IoU) of two bounding boxes"""
        # Convert to [x1, y1, x2, y2] format if needed
        if len(bbox1) == 4 and len(bbox2) == 4:
            x1_1, y1_1, x2_1, y2_1 = bbox1
            x1_2, y1_2, x2_2, y2_2 = bbox2
            
            # Calculate intersection
            x1_i = max(x1_1, x1_2)
            y1_i = max(y1_1, y1_2)
            x2_i = min(x2_1, x2_2)
            y2_i = min(y2_1, y2_2)
            
            if x2_i <= x1_i or y2_i <= y1_i:
                return 0.0
            
            intersection = (x2_i - x1_i) * (y2_i - y1_i)
            
            # Calculate union
            area1 = (x2_1 - x1_1) * (y2_1 - y1_1)
            area2 = (x2_2 - x1_2) * (y2_2 - y1_2)
            union = area1 + area2 - intersection
            
            return intersection / union if union > 0 else 0.0
        
        return 0.0
    
    def update(self, detections):
        # Prediction step
        for track in self.tracks:
            track['kf'].predict()
        
        # Association
        if len(detections) > 0:
            matched, unmatched_dets, unmatched_tracks = self.associate(detections)
            
            # Update matched tracks
            for m in matched:
                # Handle both Detection objects and raw bbox lists
                detection = detections[m[0]]
                if hasattr(detection, 'bbox'):
                    detection_bbox = detection.bbox
                else:
                    detection_bbox = detection
                    
                self.tracks[m[1]]['kf'].update(self.bbox_to_z(detection_bbox))
                self.tracks[m[1]]['hits'] += 1
                self.tracks[m[1]]['misses'] = 0
            
            # Increment misses for unmatched tracks
            for i in unmatched_tracks:
                self.tracks[i]['misses'] += 1
            
            # Create new tracks for unmatched detections
            for i in unmatched_dets:
                # Handle both Detection objects and raw bbox lists
                detection = detections[i]
                if hasattr(detection, 'bbox'):
                    detection_bbox = detection.bbox
                else:
                    detection_bbox = detection
                    
                track = {
                    'id': self.track_id_counter,
                    'kf': self.create_kalman_filter(detection_bbox),
                    'hits': 1,
                    'misses': 0,
                    'embeddings': []
                }
                self.tracks.append(track)
                self.track_id_counter += 1
        else:
            # No detections - increment misses for all tracks
            for track in self.tracks:
                track['misses'] += 1
        
        # Remove dead tracks
        self.tracks = [t for t in self.tracks if t['misses'] < 5]
        
        return self.tracks