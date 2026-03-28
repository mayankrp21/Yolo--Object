import os
import shutil
import re
import tempfile
import zipfile

import streamlit as st
import fitz  # PyMuPDF
from pdf2image import convert_from_path
from PIL import Image
import pandas as pd
from doclayout_yolo import YOLOv10
from huggingface_hub import hf_hub_download
import torch
import cv2
import pytesseract
import boto3
from dotenv import load_dotenv
import os

# ==========================
# Streamlit Page Config
# ==========================
st.set_page_config(
    page_title="PDF OCR Layout Detector",
    page_icon=None,
    layout="wide"
)

# ==========================
# Configuration
# ==========================
DELETE_CLASSES = {"abandon", "title", "plain text"}
OCR_LANG = "eng"
OCR_CONFIG = "--psm 6"

# Hard-coded AWS configuration (replace with your actual values)

# Load environment variables from .env
load_dotenv()

AWS_ACCESS_KEY_ID = os.getenv("AWS_ACCESS_KEY_ID")
AWS_SECRET_ACCESS_KEY = os.getenv("AWS_SECRET_ACCESS_KEY")
AWS_REGION = os.getenv("AWS_REGION", "ap-south-1")
S3_BUCKET_NAME = os.getenv("S3_BUCKET_NAME", "mayank-testing-bucket")

# Optional safety check
if not AWS_ACCESS_KEY_ID or not AWS_SECRET_ACCESS_KEY:
    raise ValueError("AWS credentials are missing in the .env file")



# ==========================
# Helper Functions
# ==========================
def get_s3_client():
    """Create and return an S3 client."""
    return boto3.client(
        "s3",
        aws_access_key_id=AWS_ACCESS_KEY_ID,
        aws_secret_access_key=AWS_SECRET_ACCESS_KEY,
        region_name=AWS_REGION,
    )


def upload_zip_to_s3(zip_path: str, pdf_name: str) -> str:
    """
    Upload the given zip file to S3 under a folder named after pdf_name.
    Returns the S3 key used for the upload.
    """
    s3_client = get_s3_client()

    # S3 "folder" is just a key prefix
    object_key = f"{pdf_name}/{os.path.basename(zip_path)}"
    s3_client.upload_file(zip_path, S3_BUCKET_NAME, object_key)

    return object_key


def ocr_image(path: str, lang: str = OCR_LANG, config: str = OCR_CONFIG) -> str:
    """Light preprocessing + Tesseract OCR."""
    try:
        img = cv2.imread(path, cv2.IMREAD_COLOR)
        if img is None:
            return ""
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        gray = cv2.bilateralFilter(gray, 7, 55, 55)
        thr = cv2.adaptiveThreshold(
            gray,
            255,
            cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
            cv2.THRESH_BINARY,
            35,
            11,
        )
        text = pytesseract.image_to_string(
            Image.fromarray(thr), lang=lang, config=config
        )
        return text.strip()
    except Exception:
        return ""


def count_words(text: str) -> int:
    """Count word-like tokens in a string."""
    return len(re.findall(r"\w+", text)) if text else 0


@st.cache_resource
def load_model():
    """Load YOLOv10 model (cached)."""
    model_path = hf_hub_download(
        repo_id="juliozhao/DocLayout-YOLO-DocStructBench",
        filename="doclayout_yolo_docstructbench_imgsz1024.pt",
    )
    return YOLOv10(model_path)


def process_pdf(pdf_file, progress_callback=None):
    """Main PDF processing function."""

    with tempfile.TemporaryDirectory() as temp_dir:
        # ------------------------------
        # Save uploaded PDF
        # ------------------------------
        pdf_path = os.path.join(temp_dir, pdf_file.name)
        with open(pdf_path, "wb") as f:
            f.write(pdf_file.getbuffer())

        pdf_name = os.path.splitext(pdf_file.name)[0]

        # Output directories
        pdf_pages_dir = os.path.join(temp_dir, "pdf_pages")
        detected_blocks_dir = os.path.join(temp_dir, "detected_blocks")
        os.makedirs(pdf_pages_dir, exist_ok=True)
        os.makedirs(detected_blocks_dir, exist_ok=True)

        # ------------------------------
        # Step 1: Convert PDF to Images
        # ------------------------------
        if progress_callback:
            progress_callback("Converting PDF pages to images...")

        pages = convert_from_path(pdf_path, dpi=200)
        page_image_paths = []

        for i, page in enumerate(pages, start=1):
            page_path = os.path.join(pdf_pages_dir, f"{pdf_name}_page_{i}.jpg")
            page.save(page_path, "JPEG")
            page_image_paths.append((i, page_path))

        # ------------------------------
        # Step 2: Load Model
        # ------------------------------
        if progress_callback:
            progress_callback("Loading detection model...")

        model = load_model()

        # ------------------------------
        # Step 3: Run Layout Detection
        # ------------------------------
        if progress_callback:
            progress_callback(f"Running layout detection on {len(pages)} pages...")

        records = []
        for page_num, image_path in page_image_paths:
            det_res = model.predict(
                image_path,
                imgsz=1024,
                conf=0.2,
                device="cuda:0" if torch.cuda.is_available() else "cpu",
            )

            orig_img = Image.open(image_path).convert("RGB")

            for i, box in enumerate(det_res[0].boxes):
                x1, y1, x2, y2 = map(int, box.xyxy[0].tolist())
                class_id = int(box.cls[0])
                class_name = det_res[0].names[class_id]
                conf = float(box.conf[0])

                block_img_path = os.path.join(
                    detected_blocks_dir,
                    f"{pdf_name}_p{page_num}_b{i+1}_{class_name}.jpg",
                )
                cropped = orig_img.crop((x1, y1, x2, y2))
                cropped.save(block_img_path)

                records.append(
                    {
                        "pdf_name": pdf_name,
                        "page_number": page_num,
                        "block_image": block_img_path,
                        "class_name": class_name,
                        "confidence": round(conf, 3),
                        "bbox": f"{x1},{y1},{x2},{y2}",
                    }
                )

        # ------------------------------
        # Step 4: Save initial CSV
        # ------------------------------
        df = pd.DataFrame(records)
        csv_path = os.path.join(temp_dir, f"{pdf_name}_detected_blocks_summary.csv")
        df.to_csv(csv_path, index=False)

        # ------------------------------
        # Step 5: OCR Processing
        # ------------------------------
        if progress_callback:
            progress_callback("Running OCR on detected blocks...")

        texts, counts = [], []
        for p in df["block_image"].tolist():
            t = ocr_image(p)
            texts.append(t)
            counts.append(count_words(t))

        df["extracted_text"] = texts
        df["word_count"] = counts
        df.to_csv(csv_path, index=False)

        # ------------------------------
        # Step 6: Delete Specific Class Images
        # ------------------------------
        if progress_callback:
            progress_callback("Cleaning up unnecessary images...")

        mask_delete = df["class_name"].isin(DELETE_CLASSES)
        deleted = 0
        for p in df.loc[mask_delete, "block_image"].tolist():
            try:
                if os.path.exists(p):
                    os.remove(p)
                    deleted += 1
            except Exception:
                pass

        # ------------------------------
        # Step 7: Copy CSV into blocks folder and create ZIP
        # ------------------------------
        if progress_callback:
            progress_callback("Creating zip archive...")

        csv_copy_path = os.path.join(detected_blocks_dir, os.path.basename(csv_path))
        shutil.copyfile(csv_path, csv_copy_path)

        zip_path = os.path.join(temp_dir, f"{pdf_name}_reduced.zip")
        with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as zipf:
            for root, dirs, files in os.walk(detected_blocks_dir):
                for file in files:
                    file_path = os.path.join(root, file)
                    arcname = os.path.relpath(file_path, detected_blocks_dir)
                    zipf.write(file_path, arcname)

        # ------------------------------
        # Step 8: Upload ZIP to S3
        # ------------------------------
        s3_key = None
        s3_url = None
        s3_error = None

        # Only attempt upload if bucket name and credentials appear set
        if (
            AWS_ACCESS_KEY_ID
            and AWS_SECRET_ACCESS_KEY
            and S3_BUCKET_NAME
            and AWS_ACCESS_KEY_ID != "YOUR_AWS_ACCESS_KEY_ID"
            and AWS_SECRET_ACCESS_KEY != "YOUR_AWS_SECRET_ACCESS_KEY"
            and S3_BUCKET_NAME != "YOUR_S3_BUCKET_NAME"
        ):
            try:
                s3_key = upload_zip_to_s3(zip_path, pdf_name)
                s3_url = f"s3://{S3_BUCKET_NAME}/{s3_key}"
            except Exception as e:
                s3_error = str(e)

        # ------------------------------
        # Step 9: Read files into memory for download
        # ------------------------------
        with open(csv_path, "rb") as f:
            csv_data = f.read()
        with open(zip_path, "rb") as f:
            zip_data = f.read()

        return {
            "csv_data": csv_data,
            "csv_name": os.path.basename(csv_path),
            "zip_data": zip_data,
            "zip_name": f"{pdf_name}_reduced.zip",
            "df": df,
            "total_blocks": len(records),
            "total_pages": len(pages),
            "deleted_images": deleted,
            "s3_key": s3_key,
            "s3_url": s3_url,
            "s3_error": s3_error,
        }


# ==========================
# Main UI
# ==========================
st.title("PDF OCR Layout Detector")
st.markdown("Upload a PDF to extract and analyze document layout with OCR.")

# Sidebar
with st.sidebar:
    st.header("Information")
    st.markdown(
        """
        This app:
        1. Converts PDF pages to images  
        2. Detects layout blocks using YOLO  
        3. Runs OCR on detected blocks  
        4. Generates CSV with metadata  
        5. Creates a zip with images and results  
        6. Uploads the ZIP file to S3 in a folder named after the PDF
        """
    )
    st.markdown("---")
    st.markdown(f"Delete Classes: {', '.join(DELETE_CLASSES)}")
    st.markdown(f"OCR Language: {OCR_LANG}")
    st.markdown(f"S3 Bucket: {S3_BUCKET_NAME or 'Not configured'}")

uploaded_file = st.file_uploader("Choose a PDF file", type=["pdf"])

if uploaded_file is not None:
    st.success(f"Uploaded: {uploaded_file.name}")

    if st.button("Process PDF"):
        status_text = st.empty()
        progress_bar = st.progress(0)

        def update_progress(msg: str):
            status_text.text(msg)

        try:
            results = process_pdf(uploaded_file, update_progress)

            progress_bar.progress(100)
            status_text.text("Processing complete.")

            st.markdown("---")
            st.subheader("Results Summary")

            col1, col2, col3 = st.columns(3)
            with col1:
                st.metric("Total Pages", results["total_pages"])
            with col2:
                st.metric("Detected Blocks", results["total_blocks"])
            with col3:
                st.metric("Deleted Images", results["deleted_images"])

            st.markdown("### Data Preview")
            st.dataframe(results["df"].head(10), use_container_width=True)

            # S3 upload info
            st.markdown("---")
            st.subheader("S3 Upload Status")
            if results["s3_url"]:
                st.success(f"ZIP uploaded to S3 at: {results['s3_url']}")
            elif results["s3_error"]:
                st.error(f"Error uploading to S3: {results['s3_error']}")
            else:
                st.info("S3 upload not attempted. Check AWS credentials and bucket configuration.")

            # Download buttons
            st.markdown("---")
            st.subheader("Download Results")

            col1, col2 = st.columns(2)
            with col1:
                st.download_button(
                    label="Download CSV",
                    data=results["csv_data"],
                    file_name=results["csv_name"],
                    mime="text/csv",
                    use_container_width=True,
                )
            with col2:
                st.download_button(
                    label="Download ZIP (Images + CSV)",
                    data=results["zip_data"],
                    file_name=results["zip_name"],
                    mime="application/zip",
                    use_container_width=True,
                )

        except Exception as e:
            st.error(f"Error processing PDF: {str(e)}")
            st.exception(e)

else:
    st.info("Please upload a PDF file to begin.")

# Footer
st.markdown("---")
st.markdown(
    "<div style='text-align: center; color: gray;'>Built with Streamlit | Powered by DocLayout-YOLO</div>",
    unsafe_allow_html=True,
)
