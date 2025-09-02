from ultralytics import YOLO
import supervision as sv

class VideoTracker:
    def __init__(self, model_path, conf_threshold=0.5):
        self.model = YOLO(model_path)
        self.conf_threshold = conf_threshold
        self.tracker = sv.ByteTrack()
        self.unique_ids = {"coach_joint": set(), "door": set(), "couplers": set()}
        self.total_counts = {"coach_joint": 0, "door": 0, "couplers": 0}
        
        # Class-specific confidence thresholds
        self.class_thresholds = {
            'door': 0.85,    # 85% confidence for doors
            'couplers': 0.70, # 70% confidence for couplers
            'coach_joint': conf_threshold  # Default for other classes
        }

    def detect_and_track(self, frame):
        # First get all detections with the base confidence threshold
        results = self.model(frame, conf=self.conf_threshold, verbose=False)[0]
        detections = sv.Detections.from_ultralytics(results)
        
        # Apply class-specific confidence thresholds
        if hasattr(detections, 'confidence') and hasattr(detections, 'class_id'):
            mask = [
                conf >= self.class_thresholds.get(results.names[class_id], self.conf_threshold)
                for class_id, conf in zip(detections.class_id, detections.confidence)
            ]
            detections = detections[mask]
            
        tracked_detections = self.tracker.update_with_detections(detections)

        objects_info = []
        for xyxy, class_id, conf, tracker_id in zip(
            tracked_detections.xyxy,
            tracked_detections.class_id,
            tracked_detections.confidence,
            tracked_detections.tracker_id
        ):
            cls_name = results.names[class_id]

            if cls_name in self.unique_ids:
                if tracker_id not in self.unique_ids[cls_name]:
                    self.unique_ids[cls_name].add(tracker_id)
                    self.total_counts[cls_name] += 1
            else:
                continue

            objects_info.append({
                "bbox": list(map(int, xyxy)),
                "class_name": cls_name,
                "tracker_id": tracker_id,
                "confidence": conf
            })

        return objects_info
