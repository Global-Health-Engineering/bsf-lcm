import cv2
import time
import os
from datetime import datetime
from picamera2 import Picamera2

# === Camera Setup ===
picam2 = Picamera2()
config = picam2.create_preview_configuration(main={"size": (3280, 1300), "format": "RGB888"}) # image format and resolution
picam2.configure(config)
picam2.start()
time.sleep(2)  # Allow camera to warm up

# === Capture timing ===
SAVE_FPS = 4                    # pictures saved per second
SAVE_PERIOD = 1.0 / SAVE_FPS    # t = time between two saved pictures (seconds)
DISPLAY_FPS = 16                # screen refresh rate cap
DISPLAY_PERIOD = 1.0 / DISPLAY_FPS

# === Save frame (region inside the camera image that is saved) ===
# Fractions of the full camera image: left, top, right, bottom
FRAME_X1, FRAME_Y1 = 0.15, 0.20
FRAME_X2, FRAME_Y2 = 0.85, 0.80

# === Save folder ===
folder = os.path.dirname(os.path.abspath(__file__))
main_folder = os.path.join(folder, "pics_for_CNN")
os.makedirs(main_folder, exist_ok=True)
timestamp = datetime.now().strftime("%d%m%y_%H%M%S") 


save_folder = f"pictures_{timestamp}"
save_folder = os.path.join(main_folder, save_folder)
os.makedirs(save_folder, exist_ok=True)

saved_count = 0
print(f"Saving pictures in: {main_folder}")

# === Long-press exit ===
EXIT_HOLD_SECONDS = 2.0
press_start = None
exit_triggered = False

def on_touch(event, x, y, flags, param):
    global press_start
    if event == cv2.EVENT_LBUTTONDOWN:
        press_start = time.monotonic()
    elif event == cv2.EVENT_LBUTTONUP:
        press_start = None

# === Window: camera shown 100% width and height ===
WIN = "Camera"
cv2.namedWindow(WIN, cv2.WINDOW_NORMAL)
cv2.setWindowProperty(WIN, cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_FULLSCREEN)
cv2.setMouseCallback(WIN, on_touch)

SCREEN_W, SCREEN_H = 1280, 720  # set to your screen resolution

# Pixel coordinates of the save frame in the full camera image
cw, ch = picam2.stream_configuration("main")["size"]
cx1, cy1 = int(FRAME_X1 * cw), int(FRAME_Y1 * ch)
cx2, cy2 = int(FRAME_X2 * cw), int(FRAME_Y2 * ch)

# Same frame in screen coordinates
sx1, sy1 = int(FRAME_X1 * SCREEN_W), int(FRAME_Y1 * SCREEN_H)
sx2, sy2 = int(FRAME_X2 * SCREEN_W), int(FRAME_Y2 * SCREEN_H)

font = cv2.FONT_HERSHEY_SIMPLEX
next_save_time = time.monotonic()

try:
    while not exit_triggered:
        loop_start = time.monotonic()

        frame = picam2.capture_array()

        # --- Save cropped picture every SAVE_PERIOD seconds (without overlays) ---
        now = time.monotonic()
        if now >= next_save_time:
            crop = frame[cy1:cy2, cx1:cx2]
            filename = f"pic_{saved_count:06d}.jpg"
            cv2.imwrite(os.path.join(save_folder, filename), crop)
            saved_count += 1
            # schedule from the previous target so timing doesn't drift
            next_save_time += SAVE_PERIOD
            if next_save_time < now:  # we fell behind (slow disk), resync
                next_save_time = now + SAVE_PERIOD

        # --- Build the display: full-screen camera + frame overlay ---
        display = cv2.resize(frame, (SCREEN_W, SCREEN_H))
        cv2.rectangle(display, (sx1, sy1), (sx2, sy2), (0, 255, 0), 3)
        cv2.putText(display, "SAVED AREA", (sx1 + 10, sy1 + 30), font, 0.8, (0, 255, 0), 2)
        cv2.putText(display, f"Saved: {saved_count}  ({SAVE_FPS}/s)", (30, SCREEN_H - 30),
                    font, 1.0, (255, 255, 255), 2)

        # --- Long-press exit with progress ---
        if press_start is not None:
            held = time.monotonic() - press_start
            progress = min(held / EXIT_HOLD_SECONDS, 1.0)
            remaining_pct = int(round((1.0 - progress) * 100))
            cv2.putText(display, f"Keep holding to exit: {remaining_pct}% left",
                        (30, 50), font, 1.0, (0, 0, 255), 3)
            # progress bar
            bar_x1, bar_y1, bar_x2, bar_y2 = 30, 70, 430, 95
            cv2.rectangle(display, (bar_x1, bar_y1), (bar_x2, bar_y2), (255, 255, 255), 2)
            cv2.rectangle(display, (bar_x1, bar_y1),
                          (bar_x1 + int((bar_x2 - bar_x1) * progress), bar_y2), (0, 0, 255), -1)
            if held >= EXIT_HOLD_SECONDS:
                exit_triggered = True

        cv2.imshow(WIN, display)

        # q also quits (if a keyboard is attached)
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

        # --- Cap display FPS ---
        sleep_time = DISPLAY_PERIOD - (time.monotonic() - loop_start)
        if sleep_time > 0:
            time.sleep(sleep_time)

finally:
    picam2.stop()
    cv2.destroyAllWindows()
    print(f"Done. {saved_count} pictures saved in {save_folder}")