from tracker import VideoTracker
from video_processor import VideoProcessor
from report import generate_pdf_report

if __name__ == "__main__":
    tracker = VideoTracker(model_path="models/best.pt")
    processor = VideoProcessor(tracker)
    processing_time = processor.process()
    report_path = generate_pdf_report(processor, tracker, processing_time)

    print("Processing complete!")
    print(f"Total Frames: {processor.total_frames_processed}")
    print(f"Processing Time: {processing_time:.2f} sec")
