# RoadRageRep (RRR)

**RoadRageRep** is a Raspberry Pi-based dashcam application designed for the Raspberry Pi 4B. It utilizes computer vision to detect license plates in real-time, performs Optical Character Recognition (OCR) using the OpenAI GPT-4 API, and provides a touchscreen interface for users to assign "reputation scores" to other drivers. Data is synchronized with a remote PostgreSQL database.

## Hardware Requirements

* **SBC:** Raspberry Pi 4B (4GB or 8GB RAM recommended).
* **OS:** Raspberry Pi OS (64-bit) / Debian Bookworm.
* **Camera:** Raspberry Pi Camera Module (v2, v3, or HQ) compatible with `libcamera`.
* **Display:** Official Raspberry Pi Touchscreen or compatible HDMI/GPIO touch display.
* **Internet:** Wi-Fi or Ethernet connection (required for OpenAI OCR and Database connectivity).

## Prerequisites

The system relies on specific system-level libraries for camera access and the GUI.

1.  **System Updates:**
    ```bash
    sudo apt update
    sudo apt upgrade -y
    ```

2.  **Install System Dependencies:**
    These packages are required for Tkinter, OpenCV, and PostgreSQL connections.
    ```bash
    sudo apt install -y python3-tk python3-pip python3-venv libgl1-mesa-glx liblibcamera-dev
    ```

## Installation

Because Debian Bookworm enforces PEP 668 (managed external packages), it is highly recommended to run this application inside a Python virtual environment.

1.  **Clone or Copy Project Files:**
    Ensure the following files are in your project directory:
    * `main.py`
    * `alpr.py`
    * `plate_ocr.py`
    * `touchscreenUI.py`
    * `db.py`
    * `license_plate_detector.pt` (YOLOv8 Model file)

2.  **Create a Virtual Environment:**
    We use `--system-site-packages` to allow access to pre-installed system libraries (like `picamera2` if installed via apt) while keeping python modules isolated.
    ```bash
    python3 -m venv venv --system-site-packages
    source venv/bin/activate
    ```

3.  **Install Python Packages:**
    ```bash
    pip install ultralytics opencv-python-headless pillow psycopg2-binary openai picamera2 numpy
    ```
    *Note: `opencv-python-headless` is used instead of `opencv-python` to avoid conflicts with the Pi's GUI server.*

## Configuration

### 1. Environment Variables
For security and flexibility, the application uses environment variables. You can set these in your `.bashrc` or run them inline.

**Required Keys:**
* `OPENAI_API_KEY`: Your OpenAI API key for OCR processing.

**Database Configuration (Optional - defaults provided in code):**
* `RRR_DB_HOST`: Postgres host address.
* `RRR_DB_NAME`: Database name.
* `RRR_DB_USER`: Database username.
* `RRR_DB_PASS`: Database password.

**Hardware Tuning (Optional):**
* `TORCH_NUM_THREADS`: Controls CPU thread usage for YOLO. Default is `2`.

### 2. Setup Example
Create a `.env` file or export variables before running:
```bash
export OPENAI_API_KEY="sk-..."
export RRR_DB_HOST="your-db-instance.aws.com"
export TORCH_NUM_THREADS=2
```

## Usage

1. **Boot the Pi** and ensure the camera is connected.
2. **Activate the Virtual Environment** (if not already active):

    ```bash
    source venv/bin/activate
    ```

## User Interface Controls

* **Live Feed:** Shows the camera view with HUD overlays.
* **Red Box:** Searching for a license plate.
* **Green Box:** Locked onto a plate.
* **Top Button (Score):** Displays the detected plate and its current reputation score. Tap to refresh data.
* **+/- Buttons:** Increase or decrease the reputation score of the currently locked vehicle.
* **Layout Button:** Toggles between Horizontal and Vertical button layouts.
* **X Button:** Gracefully stops threads, saves recording, and exits the application.


## Project Structure

* **`main.py`:** Application entry point. Initializes logging and database connection, then launches the UI.
* **`touchscreenUI.py`:** Handles the Tkinter GUI, camera preview (Picamera2), HUD drawing, and button logic.
* **`alpr.py`:** The core worker logic. Runs YOLO object detection in a background thread and manages the queue for OCR.
* **`plate_ocr.py`:** Handles image cropping, JPEG encoding, and communication with the OpenAI API for license plate text recognition.
* **`db.py`:** Manages PostgreSQL connections, retrieving existing scores, and upserting new ratings.
* **`license_plate_detector.pt`:** The custom-trained YOLOv8 model weights (binary file).


## Project Structure

```text
├── main.py                     # Application entry point; initializes logging/DB/UI
├── touchscreenUI.py            # Tkinter GUI, camera preview, HUD, and button logic
├── alpr.py                     # Core worker logic; runs YOLO and manages OCR queue
├── plate_ocr.py                # Image cropping, encoding, and OpenAI API communication
├── db.py                       # PostgreSQL connection manager and score handling
└── license_plate_detector.pt   # Custom-trained YOLOv8 model weights
```

## Troubleshooting & Notes

* **Performance:** The Raspberry Pi 4B is resource-constrained. The application limits PyTorch threads to maintain UI responsiveness. If the video feed lags, ensure the Pi is adequately cooled.
* **Camera Errors:** If `Picamera2` fails to initialize, ensure no other process is using the camera (use `libcamera-hello` to test).
* **Database Connection:** If the database is unreachable, the app will log a warning and continue in offline mode (UI will load, but scores won't save).
* **YOLO Model:** Ensure `license_plate_detector.pt` is in the same directory as `main.py`.

## License

Proprietary / Internal Use.