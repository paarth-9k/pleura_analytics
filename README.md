# Pleura Analytics

Pleura Analytics is an explainable, full-stack AI diagnostic engine designed to process chest X-rays, detect pulmonary opacities (pneumonia), and provide pixel-level localization of infections. Unlike standard "black-box" classifiers, this system provides actionable, clinical-grade visual feedback.

---

## The AI Engine

This project utilizes a **Triad Neural Pipeline** to provide explainable results:

* **Layer 1 (Classification):** `AttentionResNet50` confirms the presence of pathology.
* **Layer 2 (Localization):** `YOLOv8` identifies the general area of infection.
* **Layer 3 (Segmentation):** A custom `U-Net` traces the exact pixel boundaries of the fluid buildup for high-precision mapping.

## Key Engineering Achievements

We moved beyond prototyping to solve production-level engineering challenges:

* **Intelligent Noise Filtering:** Engineered a programmatic threshold filter in the FastAPI backend that rejects low-confidence predictions (below 45% confidence) or mathematically impossible bounding boxes (those covering over 80% of the image area).
* **Infrastructure Optimization:** Reduced serverless backend deployment size by **96% (from 4GB to 150MB)** by stripping unnecessary NVIDIA CUDA drivers and utilizing PyTorch CPU-only wheels for cloud compatibility.
* **Performance-First UI:** Instead of processing images on the server, the backend sends lightweight coordinate data to the frontend, which uses the **HTML5 Canvas API** to draw polygons locally, eliminating network latency.

## Technology Stack

* **Frontend:** React, Vite, HTML5 Canvas, Tailwind CSS (for layout).
* **Backend:** FastAPI, Python, PyTorch (CPU-optimized), OpenCV-Headless.
* **Deployment:** Vercel (Frontend), Render (Backend).

## Getting Started

### Prerequisites

* Node.js (for the frontend)
* Python 3.10+ (for the backend)

### Installation

1. **Clone the repository:**
```bash
git clone https://github.com/your-username/pleura-analytics.git
cd pleura-analytics

```


2. **Setup Backend:**
```bash
cd backend
pip install -r requirements.txt
uvicorn main:app --reload

```


3. **Setup Frontend:**
```bash
cd ../frontend
npm install
npm run dev

```



---

## Future Roadmap

* **DICOM Integration:** Upgrading the FastAPI endpoint to parse raw DICOM files, allowing direct ingestion of hospital-grade metadata.
* **Automated Clinical Synthesis:** Enhancing the current engine to output full, doctor-ready diagnostic reports in PDF format for EHR attachment.