import cv2
import numpy as np
import math
from scipy.spatial import distance as dist
from collections import OrderedDict

class VehicleTracker:
    def __init__(self, max_disappeared=50, max_distance=50):
        self.next_object_id = 0
        self.objects = OrderedDict() # {id: centroid}
        self.disappeared = OrderedDict() # {id: frames_disappeared}
        
        # Store historical features for accident detection
        # {id: {'centroids': [], 'areas': [], 'speeds': [], 'orientations': []}}
        self.features = OrderedDict()
        
        self.max_disappeared = max_disappeared
        self.max_distance = max_distance

    def register(self, centroid, area, orientation):
        self.objects[self.next_object_id] = centroid
        self.disappeared[self.next_object_id] = 0
        self.features[self.next_object_id] = {
            'centroids': [centroid],
            'areas': [area],
            'speeds': [0.0],
            'orientations': [orientation],
            'accident_flag': False
        }
        self.next_object_id += 1

    def deregister(self, object_id):
        del self.objects[object_id]
        del self.disappeared[object_id]
        del self.features[object_id]

    def update(self, rects):
        if len(rects) == 0:
            for object_id in list(self.disappeared.keys()):
                self.disappeared[object_id] += 1
                if self.disappeared[object_id] > self.max_disappeared:
                    self.deregister(object_id)
            return self.objects

        input_centroids = np.zeros((len(rects), 2), dtype="int")
        input_areas = np.zeros((len(rects), 1), dtype="float")
        input_orientations = np.zeros((len(rects), 1), dtype="float")

        for (i, (x, y, w, h)) in enumerate(rects):
            cx = int((2 * x + w) / 2.0)
            cy = int((2 * y + h) / 2.0)
            input_centroids[i] = (cx, cy)
            input_areas[i] = w * h
            input_orientations[i] = math.atan2(h, w) # Simple approximation

        if len(self.objects) == 0:
            for i in range(0, len(input_centroids)):
                self.register(input_centroids[i], input_areas[i], input_orientations[i])
        else:
            object_ids = list(self.objects.keys())
            object_centroids = list(self.objects.values())

            # Compute distance matrix between existing objects and input centroids
            D = dist.cdist(np.array(object_centroids), input_centroids)

            rows = D.min(axis=1).argsort()
            cols = D.argmin(axis=1)[rows]

            used_rows = set()
            used_cols = set()

            for (row, col) in zip(rows, cols):
                if row in used_rows or col in used_cols:
                    continue
                if D[row, col] > self.max_distance:
                    continue

                object_id = object_ids[row]
                self.objects[object_id] = input_centroids[col]
                self.disappeared[object_id] = 0
                
                # Update features
                self._update_features(object_id, input_centroids[col], input_areas[col], input_orientations[col])

                used_rows.add(row)
                used_cols.add(col)

            unused_rows = set(range(0, D.shape[0])).difference(used_rows)
            unused_cols = set(range(0, D.shape[1])).difference(used_cols)

            for row in unused_rows:
                object_id = object_ids[row]
                self.disappeared[object_id] += 1
                if self.disappeared[object_id] > self.max_disappeared:
                    self.deregister(object_id)

            for col in unused_cols:
                self.register(input_centroids[col], input_areas[col], input_orientations[col])

        self.detect_accidents()
        return self.objects

    def _update_features(self, object_id, centroid, area, orientation):
        prev_centroid = self.features[object_id]['centroids'][-1]
        speed = math.hypot(centroid[0] - prev_centroid[0], centroid[1] - prev_centroid[1])
        
        self.features[object_id]['centroids'].append(centroid)
        self.features[object_id]['areas'].append(area)
        self.features[object_id]['speeds'].append(speed)
        self.features[object_id]['orientations'].append(orientation)
        
        # Keep history length manageable
        if len(self.features[object_id]['centroids']) > 30:
            self.features[object_id]['centroids'].pop(0)
            self.features[object_id]['areas'].pop(0)
            self.features[object_id]['speeds'].pop(0)
            self.features[object_id]['orientations'].pop(0)

    def detect_accidents(self):
        for object_id, hist in self.features.items():
            if len(hist['speeds']) < 5:
                continue
                
            # Heuristic Accident Index Calculation
            # 1. Sudden drop in speed (De-acceleration)
            recent_speed = np.mean(hist['speeds'][-3:])
            past_speed = np.mean(hist['speeds'][-5:-3])
            speed_drop = past_speed - recent_speed if past_speed > 0 else 0
            
            # 2. Sudden change in area (Collision / Deformation)
            recent_area = hist['areas'][-1]
            past_area = np.mean(hist['areas'][-5:-1])
            area_change = abs(recent_area - past_area) / past_area if past_area > 0 else 0
            
            # 3. Sudden change in orientation
            recent_ori = hist['orientations'][-1]
            past_ori = np.mean(hist['orientations'][-5:-1])
            ori_change = abs(recent_ori - past_ori)
            
            accident_index = 0
            if speed_drop > 10:  # Threshold for significant speed drop
                accident_index += 1
            if area_change > 0.3: # Threshold for significant area change
                accident_index += 1
            if ori_change > 0.5:  # Threshold for orientation shift
                accident_index += 1
                
            if accident_index >= 2:
                hist['accident_flag'] = True

def main(video_path):
    cap = cv2.VideoCapture(video_path)
    
    if not cap.isOpened():
        print(f"Error: Could not open video file {video_path}")
        return

    # Background Subtraction Model
    back_sub = cv2.createBackgroundSubtractorMOG2(history=500, varThreshold=50, detectShadows=True)
    tracker = VehicleTracker(max_disappeared=30, max_distance=70)

    while True:
        ret, frame = cap.read()
        if not ret:
            break
            
        frame = cv2.resize(frame, (800, 600))
        fg_mask = back_sub.apply(frame)
        
        # Morphological operations to remove noise
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
        fg_mask = cv2.morphologyEx(fg_mask, cv2.MORPH_OPEN, kernel)
        fg_mask = cv2.morphologyEx(fg_mask, cv2.MORPH_CLOSE, kernel)
        
        # Apply threshold to eliminate shadows
        _, fg_mask = cv2.threshold(fg_mask, 254, 255, cv2.THRESH_BINARY)
        
        # Connected Component Labeling
        contours, _ = cv2.findContours(fg_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        
        rects = []
        for contour in contours:
            area = cv2.contourArea(contour)
            if area > 500:  # Ignore small noise
                x, y, w, h = cv2.boundingRect(contour)
                rects.append((x, y, w, h))
                
        # Update Tracker
        objects = tracker.update(rects)
        
        # Draw Results
        for (object_id, centroid) in objects.items():
            features = tracker.features[object_id]
            accident = features.get('accident_flag', False)
            
            color = (0, 0, 255) if accident else (0, 255, 0)
            text = f"ID: {object_id} {'[ACCIDENT]' if accident else ''}"
            
            # Draw centroid and ID
            cv2.circle(frame, (centroid[0], centroid[1]), 4, color, -1)
            cv2.putText(frame, text, (centroid[0] - 10, centroid[1] - 10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)
                        
        cv2.imshow('Vehicle Tracking and Accident Detection', frame)
        cv2.imshow('Foreground Mask', fg_mask)
        
        if cv2.waitKey(30) & 0xFF == 27: # Press ESC to exit
            break

    cap.release()
    cv2.destroyAllWindows()

if __name__ == '__main__':
    # To run this script, provide the path to a traffic video file.
    # Example: main("test_video.mp4")
    # For demonstration without a video, we are passing 0 to use the webcam,
    # but a static street camera feed is ideal.
    import sys
    if len(sys.argv) > 1:
        video_source = sys.argv[1]
    else:
        video_source = 0 # Fallback to webcam
        
    main(video_source)
