# Vehicle Tracking and Accident Detection System

This project is a Python-based implementation of a Vehicle Tracking and Accident Detection System using Computer Vision. It analyzes traffic video feeds to detect vehicles, track them across frames, and determine potential accidents by computing a multi-factor accident index.

## Features

1. **Vehicle Detection**:
   - Uses Gaussian Mixture-based Background/Foreground Segmentation (MOG2).
   - Applies morphological operations (Open, Close) to eliminate noise.
   - Utilizes Connected Component Labeling (Contours) to isolate vehicle regions.

2. **Feature Extraction**:
   - For every detected vehicle, extracts critical features including **Bounding Box**, **Area**, **Centroid**, and **Orientation**.

3. **Vehicle Tracking**:
   - Tracks objects across frames based on the Euclidean distance (spatial proximity) between centroids.
   - Handles occlusion to some degree by maintaining the memory of "disappeared" vehicles up to a certain frame limit.

4. **Accident Detection**:
   - Computes an **Overall Accident Index** by monitoring abrupt changes in the vehicle's historical features.
   - An accident is flagged if multiple heuristics are triggered simultaneously:
     - **Speed Variation**: A sudden and significant drop in speed (De-acceleration).
     - **Area Variation**: A sudden change in the bounding area of the vehicle (indicating collision/deformation).
     - **Orientation Variation**: An abrupt shift in the trajectory/orientation of the vehicle.

## Installation Requirements

Ensure you have Python 3.8+ installed.

1. Clone or download the repository to your local machine.
2. Install the necessary dependencies via `pip`:

```bash
pip install -r requirements.txt
```

### Dependencies
- `opencv-python`: For all computer vision, background subtraction, and image processing operations.
- `numpy`: For fast matrix operations and centroid distance calculations.
- `scipy`: For computing Euclidean distance matrices between existing tracked vehicles and newly detected vehicles.

## Usage

You can run the main script directly. By default, without any arguments, it will attempt to use your webcam. However, it is designed to analyze static traffic camera video footage.

To run with a traffic video file:

```bash
python main.py path_to_your_video.mp4
```

### Example
```bash
python main.py test_traffic_video.avi
```

While the script is running:
- **Green tags/dots** indicate a standard tracked vehicle.
- **Red tags/dots** and the `[ACCIDENT]` text indicate that the system has flagged the vehicle's behavior as an accident.
- Press **`ESC`** to terminate the video processing window.

## Architecture and Methodology

This system relies strictly on established image processing techniques to ensure high performance suitable for real-time applications:
- **Human Visual System (HVS) Principles**: Operates on changes in spatial coordinates rather than deep learning to minimize computational overhead.
- **Background Subtraction**: Dynamic background modeling robust to gradual illumination changes.
- **Heuristic-based Accident Flagging**: The combination of feature variations (Speed, Area, Orientation) into an Accident Index offers a lightweight yet effective anomaly detection technique compared to complex HMMs or Neural Networks.
