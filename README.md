# Anemia-Early-Detector
AI-powered, non-invasive anemia screening using a webcam to analyze palm color, nail beds, and eye conjunctiva. Combines MediaPipe landmarks and color analysis to estimate anemia risk levels. Change the camera number based on your system for proper functioning. ⚠️ Not a medical diagnosis.
#  Enhanced Anemia Scanner

AI-powered, non-invasive anemia screening using a webcam to analyze palm color, nail beds, and eye conjunctiva. Combines MediaPipe landmarks and color analysis to estimate anemia risk levels.  Not a medical diagnosis. Change the camera number in the code (`cv2.VideoCapture(0/1/2)`) based on your system.

---

##  Features
- Real-time webcam scanning
- Palm, nail, and eye conjunctiva analysis
- MediaPipe hand & face landmark detection
- Color-based anemia risk assessment
- Modern OpenCV UI
- Combined risk evaluation with recommendations

---

##  Controls
- **SPACE** – Capture scan  
- **C** – View combined results  
- **R** – Reset scanner  
- **Q** – Quit application  

---

##  Technologies Used
- Python
- OpenCV
- MediaPipe
- NumPy
- Computer Vision & Image Processing

---

##  How to Run
1. Install requirements:
```bash
pip install -r requirements.txt
