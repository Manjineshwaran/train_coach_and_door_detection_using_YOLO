from fpdf import FPDF
import os
from config import *

def generate_pdf_report(processor, tracker, processing_time):
    pdf = FPDF(orientation='P', unit='mm', format='A4')
    pdf.add_page()
    pdf.set_font("Arial", 'B', 16)
    pdf.cell(0, 10, f"Train {TRAIN_NUMBER} Video Processing Report", 0, 1, 'C')
    pdf.ln(10)

    pdf.set_font("Arial", '', 12)
    # Get coach count from processor
    coach_count = processor.coach_count
    total_frames = processor.total_frames_processed
    
    pdf.cell(0, 8, f"Total Coaches Detected: {coach_count}", 0, 1)
    pdf.cell(0, 8, f"Total Frames Processed: {total_frames}", 0, 1)
    pdf.cell(0, 8, f"Total Processing Time: {processing_time:.2f} seconds", 0, 1)
    
    # Safely get counts from tracker's unique_ids
    couplers_count = len(tracker.unique_ids.get('couplers', set()))
    doors_count = len(tracker.unique_ids.get('door', set()))
    
    pdf.cell(0, 8, f"Total Couplers Detected: {couplers_count}", 0, 1)
    pdf.cell(0, 8, f"Total Doors Detected: {doors_count}", 0, 1)
    
    # Calculate average frames per coach, avoid division by zero
    avg_frames = total_frames // max(1, coach_count)
    pdf.cell(0, 8, f"Average Frames per Coach: {avg_frames}", 0, 1)
    pdf.ln(10)

    # Add a limited number of sample images to the report
    try:
        if os.path.exists(REPORT_DIR):
            images = sorted([f for f in os.listdir(REPORT_DIR) if f.lower().endswith(('.png', '.jpg', '.jpeg'))])
            # Limit to first 10 images to prevent PDF from becoming too large
            for img in images[:10]:
                try:
                    img_path = os.path.join(REPORT_DIR, img)
                    if os.path.getsize(img_path) > 10 * 1024 * 1024:  # Skip files larger than 10MB
                        continue
                    pdf.add_page()
                    pdf.image(img_path, x=10, y=10, w=190)
                except Exception as e:
                    print(f"Skipping image {img}: {str(e)}")
                    continue
    except Exception as e:
        print(f"Error processing report images: {str(e)}")

    report_pdf_path = os.path.join(OUTPUT_DIR, f"{TRAIN_NUMBER}_final_report.pdf")
    pdf.output(report_pdf_path)
    print("Final PDF report generated at:", report_pdf_path)
    return report_pdf_path
