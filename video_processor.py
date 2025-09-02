import cv2
import time
from config import *
from tracker import VideoTracker
import os

class VideoProcessor:
    def __init__(self, tracker: VideoTracker):
        self.tracker = tracker
        self.cap = cv2.VideoCapture(VIDEO_PATH)
        self.fps = int(self.cap.get(cv2.CAP_PROP_FPS))
        self.width = int(self.cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        self.height = int(self.cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        self.fourcc = cv2.VideoWriter_fourcc(*'mp4v')
        self.full_writer = cv2.VideoWriter(FULL_VIDEO_PATH, self.fourcc, self.fps, (self.width, self.height))

        self.current_coach_frames = []
        self.prev_coupler_ids = set()
        self.total_frames_processed = 0
        self.coach_count = 1  # Start counting from 1
        self.report_img_counter = 1
        self.start_time = time.time()

    def process(self):
        while True:
            ret, frame = self.cap.read()
            if not ret:
                break
            self.total_frames_processed += 1

            objects = self.tracker.detect_and_track(frame)
            self._draw_objects(frame, objects)

            # Check for new coupler to segment coach
            current_coupler_ids = {obj["tracker_id"] for obj in objects if obj["class_name"] == "couplers"}
            if current_coupler_ids - self.prev_coupler_ids:
                if self.current_coach_frames:
                    self._save_current_coach()
            self.current_coach_frames.append(frame.copy())
            self.prev_coupler_ids = current_coupler_ids

            self.full_writer.write(frame)
            cv2.imshow("YOLO + ByteTrack Count", frame)
            if cv2.waitKey(1) & 0xFF == ord('q'):
                break

        # Save last coach
        if self.current_coach_frames:
            self._save_current_coach()

        self.cap.release()
        self.full_writer.release()
        cv2.destroyAllWindows()
        return time.time() - self.start_time

    def _draw_objects(self, frame, objects):
        couplers_count = 0
        doors_count = 0
        
        # Draw a very thin red vertical line at 80% of frame width using a 1-pixel wide rectangle
        line_x = int(frame.shape[1] * 0.8)
        cv2.rectangle(frame, (line_x, 0), (line_x + 1, frame.shape[0]), (0, 0, 255), -3)  # 1-pixel wide line
        
        # Check if any coupler crosses the line
        new_coach_detected = False
        for obj in objects:
            if obj["class_name"] == "couplers":
                # Get the rightmost point of the bounding box
                bbox_right = obj["bbox"][2]  # x2 coordinate
                # If the right edge crosses the line from left to right
                if bbox_right > line_x and obj.get("last_x", 0) <= line_x:
                    self.coach_count += 1
                    new_coach_detected = True
                    # Add 'new_coach' flag to the object
                    obj["new_coach"] = True
                # Update last x position for next frame
                obj["last_x"] = bbox_right
        
        # Show 'New Coach' text for 30 frames after detection
        if new_coach_detected:
            self.new_coach_frame_count = 15
        
        # Display 'New Coach' text if needed
        if hasattr(self, 'new_coach_frame_count') and self.new_coach_frame_count > 0:
            text = "NEW COACH!"
            text_size = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 2, 3)[0]
            text_x = (frame.shape[1] - text_size[0]) // 2  # Center the text
            cv2.putText(frame, text, (text_x, 100), 
                       cv2.FONT_HERSHEY_SIMPLEX, 2, (0, 0, 255), 3, cv2.LINE_AA)
            self.new_coach_frame_count -= 1
        
        for obj in objects:
            x1, y1, x2, y2 = obj["bbox"]
            cls_name = obj["class_name"]
            confidence = obj.get("confidence", 0)
            tracker_id = obj.get("tracker_id", "")
            
            # Update counters
            if cls_name == "couplers":
                couplers_count += 1
                color = (0, 255, 0)  # Green
            elif cls_name == "door":
                doors_count += 1
                color = (255, 0, 0)  # Red
            elif cls_name == "coach_joint":
                color = (0, 255, 255)  # Yellow
            else:
                color = (200, 200, 200)  # Gray for unknown classes
            
            # Create label with class, ID and confidence
            label = f"{cls_name} {tracker_id} {confidence:.2f}"
            
            # Draw bounding box
            cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
            
            # Draw label background
            (label_width, label_height), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)
            cv2.rectangle(frame, (x1, y1 - 25), (x1 + label_width, y1), color, -1)
            
            # Draw label text
            cv2.putText(frame, label, (x1, y1 - 5), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
        
        # Draw counters on the frame
        # cv2.putText(frame, f"Frame - coach: {couplers_count}", (20, 40), 
        #            cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
        cv2.putText(frame, f"Total coach: {self.tracker.total_counts.get('couplers', 0)}", (20, 40), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
        # cv2.putText(frame, f"Frame - Doors: {doors_count}", (20, 120), 
        #            cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 0, 0), 2)
        cv2.putText(frame, f"Total Doors: {self.tracker.total_counts.get('door', 0)}", (20, 80), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 0, 0), 2)
        
        # Display coach count near the red line
        cv2.putText(frame, "", (line_x + 10, 50), 
                   cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 1)

    def _save_current_coach(self):
        # Save video
        coach_path = os.path.join(COACHES_DIR, f"{TRAIN_NUMBER}_{self.coach_count}.mp4")
        writer = cv2.VideoWriter(coach_path, self.fourcc, self.fps, (self.width, self.height))
        for f in self.current_coach_frames:
            writer.write(f)
        writer.release()

        # Save minimal frames
        for f in self.current_coach_frames[::FRAME_INTERVAL]:
            img_name = f"{self.report_img_counter:04d}.jpg"
            cv2.imwrite(os.path.join(REPORT_DIR, img_name), f)
            self.report_img_counter += 1

        self.coach_count += 1
        self.current_coach_frames = []
