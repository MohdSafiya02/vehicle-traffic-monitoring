# Vehicle Traffic Monitoring System

Detects, tracks and counts vehicles in traffic video using YOLO and OpenCV,
and shows the results in a Streamlit dashboard.

## Tech stack
Python, Ultralytics YOLO11 (pre-trained), ByteTrack, OpenCV, Pandas, Streamlit

## How it works
Video → frames → YOLO detection → ByteTrack tracking → line-crossing count → CSV + annotated video → dashboard

## Run it
pip install -r requirements.txt
# put a traffic video at data/traffic.mp4
python main.py
streamlit run dashboard.py

## Results
System count: 28 (25 cars, 1 bus, 2 motorcycles). Manual count: __.

![Detection](screenshots/detection.png)
![Dashboard](screenshots/dashboard.png)

## Limitations
Occlusion in heavy traffic, ID switches, fixed camera angle only.

## Future work
Speed estimation, number plate recognition, live camera stream.