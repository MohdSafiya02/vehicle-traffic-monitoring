import cv2, csv, subprocess
import imageio_ffmpeg
from collections import defaultdict
from ultralytics import YOLO

VIDEO_IN  = "data/traffic.mp4"
VIDEO_OUT = "outputs/result.mp4"
CSV_OUT   = "outputs/counts.csv"
VEHICLES  = {2: "car", 3: "motorcycle", 5: "bus", 7: "truck"}

LINE_MODE    = "vertical"   # "vertical": cars move left/right | "horizontal": cars move up/down
LINE_POS     = 0.5          # 0.5 = middle of the frame; move between 0.3 and 0.7 to suit
SHOW_PREVIEW = False        # True shows a live window (press q to stop, but the CSV is still saved)

model = YOLO("yolo11n.pt")
cap = cv2.VideoCapture(VIDEO_IN)
w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
fps = cap.get(cv2.CAP_PROP_FPS) or 30
print("Size:", w, "x", h, "| FPS:", fps, "| Frames:", int(cap.get(cv2.CAP_PROP_FRAME_COUNT)))
out = cv2.VideoWriter(VIDEO_OUT, cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))

line_pos = int(w * LINE_POS) if LINE_MODE == "vertical" else int(h * LINE_POS)
last_pos, counted = {}, set()
counts = defaultdict(int)
rows, frame_no = [], 0

while cap.isOpened():
    ok, frame = cap.read()
    if not ok:
        break
    frame_no += 1
    if frame_no % 5 == 0:
        print("Frame", frame_no)

    res = model.track(frame, persist=True, imgsz=640, classes=list(VEHICLES),
                  tracker="bytetrack.yaml", verbose=False)[0]

    if res.boxes.id is not None:
        for box, tid, cls in zip(res.boxes.xyxy, res.boxes.id, res.boxes.cls):
            x1, y1, x2, y2 = map(int, box)
            tid, name = int(tid), VEHICLES[int(cls)]
            cx, cy = (x1 + x2) // 2, (y1 + y2) // 2
            cur = cx if LINE_MODE == "vertical" else cy

            prev = last_pos.get(tid)
            if prev is not None and tid not in counted:
                if prev < line_pos <= cur or prev >= line_pos > cur:
                    counted.add(tid)
                    counts[name] += 1
                    if LINE_MODE == "vertical":
                        direction = "right" if cur > prev else "left"
                    else:
                        direction = "down" if cur > prev else "up"
                    rows.append([frame_no, round(frame_no / fps, 2), tid, name, direction])
            last_pos[tid] = cur

            cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
            cv2.putText(frame, f"{name} #{tid}", (x1, y1 - 6),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)

    if LINE_MODE == "vertical":
        cv2.line(frame, (line_pos, 0), (line_pos, h), (0, 0, 255), 2)
    else:
        cv2.line(frame, (0, line_pos), (w, line_pos), (0, 0, 255), 2)

    cv2.putText(frame, f"Total: {sum(counts.values())}  " +
                " ".join(f"{k}:{v}" for k, v in counts.items()),
                (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
    out.write(frame)

    if SHOW_PREVIEW:
        cv2.imshow("Traffic Monitor", cv2.resize(frame, (960, 540)))
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

cap.release(); out.release(); cv2.destroyAllWindows()

with open(CSV_OUT, "w", newline="") as f:
    wr = csv.writer(f)
    wr.writerow(["frame", "time_sec", "vehicle_id", "type", "direction"])
    wr.writerows(rows)

print("Done:", dict(counts))

subprocess.run([imageio_ffmpeg.get_ffmpeg_exe(), "-y", "-i", VIDEO_OUT,
                "-vcodec", "libx264", "-pix_fmt", "yuv420p",
                "-movflags", "+faststart", "outputs/result_web.mp4"])