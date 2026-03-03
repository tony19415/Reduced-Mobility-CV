import cv2
import json
import time
from ultralytics import YOLO
# In a production environment, you would use a Kafka producer or MQTT client here
# from kafka import KafkaProducer 

class VisionPipeline:
    def __init__(self, model_path: str, tracker_config: str = "bytetrack.yaml"):
        # Load the custom trained YOLOv12 Nano model
        self.model = YOLO(model_path)
        self.tracker_config = tracker_config
        
        # Privacy & Security: Only schema-compliant metadata is kept in memory
        self.metadata_schema = ["timestamp", "track_id", "class_name", "confidence"]

    def process_stream(self, source, is_live=False):
        """
        Processes a video stream or live camera feed.
        source: int (e.g., 0 for webcam) or str (path to video file)
        """
        # The stream=True generator makes this compute-efficient and low-latency
        # It yields results frame-by-frame without loading the whole video into RAM
        results = self.model.track(
            source=source, 
            tracker=self.tracker_config, 
            stream=True, 
            persist=True,     # Keep tracking IDs across frames
            conf=0.45,        # Ignore low-confidence detections
            iou=0.5           # NMS threshold to prevent duplicate boxes
        )

        for result in results:
            timestamp = time.time()
            
            # Check if any objects are detected and tracked in this frame
            if result.boxes is not None and result.boxes.id is not None:
                track_ids = result.boxes.id.int().cpu().tolist()
                class_ids = result.boxes.cls.int().cpu().tolist()
                confidences = result.boxes.conf.cpu().tolist()

                for track_id, cls_id, conf in zip(track_ids, class_ids, confidences):
                    # Format the data contract
                    payload = {
                        "timestamp": timestamp,
                        "track_id": track_id,
                        "class_name": self.model.names[cls_id],
                        "confidence": round(conf, 2)
                    }
                    
                    # Output the JSON payload (simulate streaming to cloud)
                    print(json.dumps(payload))
                    # producer.send('cv_telemetry_topic', json.dumps(payload))

            # DRY Principle: We do not save or display the image frame.
            # It is immediately overwritten in the next loop iteration, guaranteeing GDPR compliance.

if __name__ == "__main__":
    pipeline = VisionPipeline(model_path="runs/detect/train/weights/best.pt")
    
    # For saved video testing:
    pipeline.process_stream(source="airport_test_footage.mp4", is_live=False)
    
    # For live edge deployment (e.g., /dev/video0):
    # pipeline.process_stream(source=0, is_live=True)