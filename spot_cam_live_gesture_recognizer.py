# ----------------------------
# Configuration
# ----------------------------
ROBOT_IP = "192.168.80.3"
USERNAME = "user2"
PASSWORD = "simplepassword"
ENABLE_TTS = True

MODEL_PATH           = "gesture_model.keras"
LABEL_ENCODER_PATH   = "gesture_label_encoder.pkl"
CONFIDENCE_THRESHOLD = 0.85
ACTION_DELAY_SEC     = 2

ROTATION_ANGLE = {
    'back_fisheye_image':      0,
    'frontleft_fisheye_image': -78,
    'frontright_fisheye_image':-102,
    'left_fisheye_image':      0,
    'right_fisheye_image':     180,
}

# ----------------------------
# Imports
# ----------------------------
import os
os.environ["GLOG_minloglevel"] = "3"
os.environ["GLOG_logtostderr"] = "0"

import sys
sys.stderr = open(os.devnull, 'w')

import time
import pickle
import threading
import math

import numpy as np
import cv2
import mediapipe as mp
import tensorflow as tf
from scipy import ndimage

import bosdyn.client
import bosdyn.client.util
import bosdyn.geometry
import bosdyn.api.basic_command_pb2 as basic_command_pb2
from bosdyn.api import image_pb2
from bosdyn.client import create_standard_sdk
from bosdyn.client.image import ImageClient, build_image_request
from bosdyn.client.lease import LeaseClient, LeaseKeepAlive
from bosdyn.client.robot_command import RobotCommandClient, RobotCommandBuilder, blocking_stand
from bosdyn.client.time_sync import TimedOutError

# ----------------------------
# Shared action state
# ----------------------------
pending_action = {"name": None, "timestamp": None}
action_lock    = threading.Lock()

# ----------------------------
# Load model + label encoder
# ----------------------------
print(f"Loading model: {MODEL_PATH}")
model = tf.keras.models.load_model(MODEL_PATH)

print(f"Loading label encoder: {LABEL_ENCODER_PATH}")
with open(LABEL_ENCODER_PATH, "rb") as f:
    le = pickle.load(f)

print(f"Known gestures: {list(le.classes_)}")


# ----------------------------
# Image conversion
# ----------------------------
def image_to_opencv(image, auto_rotate=True):
    """Convert a Spot image proto to an OpenCV image."""
    num_channels = 1
    if image.shot.image.pixel_format == image_pb2.Image.PIXEL_FORMAT_DEPTH_U16:
        dtype = np.uint16
    else:
        dtype = np.uint8
        if image.shot.image.pixel_format == image_pb2.Image.PIXEL_FORMAT_RGB_U8:
            num_channels = 3
        elif image.shot.image.pixel_format == image_pb2.Image.PIXEL_FORMAT_RGBA_U8:
            num_channels = 4
        elif image.shot.image.pixel_format == image_pb2.Image.PIXEL_FORMAT_GREYSCALE_U8:
            num_channels = 1
        elif image.shot.image.pixel_format == image_pb2.Image.PIXEL_FORMAT_GREYSCALE_U16:
            num_channels = 1
            dtype = np.uint16

    img = np.frombuffer(image.shot.image.data, dtype=dtype)
    if image.shot.image.format == image_pb2.Image.FORMAT_RAW:
        try:
            img = img.reshape((image.shot.image.rows, image.shot.image.cols, num_channels))
        except ValueError:
            img = cv2.imdecode(img, -1)
    else:
        img = cv2.imdecode(img, -1)

    if auto_rotate and image.source.name in ROTATION_ANGLE:
        img = ndimage.rotate(img, ROTATION_ANGLE[image.source.name])

    return img


# ----------------------------
# Spot Actions
# ----------------------------
def spot_sit(command_client):
    sit_cmd = RobotCommandBuilder.synchro_sit_command()
    command_client.robot_command(sit_cmd)
    print("Spot is now sitting.")

def spot_stand(command_client):
    blocking_stand(command_client, timeout_sec=10)
    print("Spot is now standing.")

def ily_pose(command_client):
    for index in range(1, 7):
        if index % 2 == 0:
            yaw, pitch, roll = math.radians(20), math.radians(-25), math.radians(-10)
        else:
            yaw, pitch, roll = math.radians(-20), math.radians(-25), math.radians(10)
        footprint_R_body = bosdyn.geometry.EulerZXY(yaw=yaw, pitch=pitch, roll=roll)
        cmd = RobotCommandBuilder.synchro_stand_command(footprint_R_body=footprint_R_body)
        command_client.robot_command(cmd)
        print(index)
        time.sleep(1)
    blocking_stand(command_client, timeout_sec=10)

def peace_pose(command_client):
    for index in range(1, 6):
        if index % 2 == 0:
            yaw, pitch, roll = math.radians(22.5), math.radians(25), math.radians(-10)
        else:
            yaw, pitch, roll = math.radians(-22.5), math.radians(25), math.radians(10)
        footprint_R_body = bosdyn.geometry.EulerZXY(yaw=yaw, pitch=pitch, roll=roll)
        cmd = RobotCommandBuilder.synchro_stand_command(footprint_R_body=footprint_R_body)
        command_client.robot_command(cmd)
        print(index)
        time.sleep(0.7)
    blocking_stand(command_client, timeout_sec=10)

def thumbs_up(command_client):
    for index in range(1, 9):
        if index in (1, 5):
            yaw, pitch, roll = math.radians(45), math.radians(-30), math.radians(5)
        elif index in (3, 7):
            yaw, pitch, roll = math.radians(-45), math.radians(-30), math.radians(5)
        else:
            yaw, pitch, roll = 0.0, 0.0, 0.0
        footprint_R_body = bosdyn.geometry.EulerZXY(yaw=yaw, pitch=pitch, roll=roll)
        cmd = RobotCommandBuilder.synchro_stand_command(footprint_R_body=footprint_R_body)
        command_client.robot_command(cmd)
        print(index)
        time.sleep(0.7)
    blocking_stand(command_client, timeout_sec=10)

def rockOn(command_client):
    for index in range(1, 6):
        roll = math.radians(15) if index % 2 == 0 else math.radians(-15)
        footprint_R_body = bosdyn.geometry.EulerZXY(yaw=0, pitch=0, roll=roll)
        cmd = RobotCommandBuilder.synchro_stand_command(footprint_R_body=footprint_R_body)
        command_client.robot_command(cmd)
        print(index)
        time.sleep(0.7)
    blocking_stand(command_client, timeout_sec=10)


# ----------------------------
# Gesture -> Action map
# ----------------------------
GESTURE_ACTION_MAP = {
    "thumbs_up":   "thumbsup",
    "peace":       "peace",
    "closed_fist": "stand",
    "open_palm":   "sit",
    "ily":         "ily",
    "rock_on":     "rockOn",
}


# ----------------------------
# Gesture classification
# ----------------------------
def classify_landmarks(hand_landmarks):
    wrist  = hand_landmarks[0]
    coords = [(lm.x - wrist.x, lm.y - wrist.y, lm.z - wrist.z) for lm in hand_landmarks]
    scale  = max(abs(c) for point in coords for c in point) or 1
    features = [c / scale for point in coords for c in point]

    features      = np.array([features], dtype=np.float32)
    features      = np.delete(features, 1, axis=1)
    probabilities = model.predict(features, verbose=0)[0]

    class_idx  = int(np.argmax(probabilities))
    confidence = float(probabilities[class_idx])
    label      = le.inverse_transform([class_idx])[0]

    return label, confidence


# ----------------------------
# MediaPipe aliases
# ----------------------------
BaseOptions           = mp.tasks.BaseOptions
HandLandmarker        = mp.tasks.vision.HandLandmarker
HandLandmarkerOptions = mp.tasks.vision.HandLandmarkerOptions
HandLandmarkerResult  = mp.tasks.vision.HandLandmarkerResult
VisionRunningMode     = mp.tasks.vision.RunningMode


# ----------------------------
# Gesture recognition loop
# ----------------------------
def run_gesture_recognition(robot, lease_client, command_client, image_client):
    global pending_action

    latest       = {"landmarks": None}
    camera_name  = 'frontright_fisheye_image'
    request      = [build_image_request(camera_name)]
    action_thread = None                        

    def execute_action(action_name):
        print(f"Executing: {action_name}")
        if action_name == "sit":
            spot_sit(command_client)
        elif action_name == "stand":
            spot_stand(command_client)
        elif action_name == "ily":
            ily_pose(command_client)
        elif action_name == "peace":
            peace_pose(command_client)
        elif action_name == "thumbsup":
            thumbs_up(command_client)
        elif action_name == "rockOn":
            rockOn(command_client)

    def landmark_callback(result, output_image, timestamp_ms):
        if result.hand_landmarks:
            latest["landmarks"] = result.hand_landmarks[0]
        else:
            latest["landmarks"] = None

    options = HandLandmarkerOptions(
        base_options=BaseOptions(model_asset_path="hand_landmarker.task"),
        running_mode=VisionRunningMode.LIVE_STREAM,
        num_hands=1,
        result_callback=landmark_callback,
    )

    landmarker = HandLandmarker.create_from_options(options)
    print("Starting live gesture recognition from Spot's front camera... (Press 'q' to quit)")

    try:
        while True:
            try:
                images = image_client.get_image(request, timeout=1.0)
                frame  = image_to_opencv(images[0], auto_rotate=True)
            except Exception as e:
                print(f"Camera error: {e}")
                continue                       

            frame = cv2.flip(frame, 1)

            if len(frame.shape) == 2:
                frame = cv2.applyColorMap(frame, cv2.COLORMAP_BONE)

            h, w  = frame.shape[:2]
            frame = frame[h//4:3*h//4, w//4:3*w//4]

            frame = cv2.convertScaleAbs(frame, alpha=1.5, beta=30)

            frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            mp_image  = mp.Image(image_format=mp.ImageFormat.SRGB, data=frame_rgb)
            landmarker.detect_async(mp_image, int(time.time() * 1000))

            landmarks = latest["landmarks"]
            if landmarks:
                label, confidence = classify_landmarks(landmarks)
                print(f"Gesture: {label} ({confidence:.2f})")

                action = GESTURE_ACTION_MAP.get(label)
                action_busy = action_thread is not None and action_thread.is_alive()

                if action and confidence >= CONFIDENCE_THRESHOLD and not action_busy:
                    with action_lock:
                        if pending_action["name"] is None:
                            print(f"{label} detected — Spot will {action} in {ACTION_DELAY_SEC}s...")
                            pending_action["name"]      = action
                            pending_action["timestamp"] = time.time()

                cv2.putText(frame, f"{label} ({confidence:.2f})",
                            (10, 40), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
            else:
                print("No hand detected.")

            with action_lock:
                if pending_action["name"] is not None:
                    elapsed = time.time() - pending_action["timestamp"]
                    if elapsed >= ACTION_DELAY_SEC:
                        action_thread = threading.Thread(
                            target=execute_action,
                            args=(pending_action["name"],),
                            daemon=True,
                        )
                        action_thread.start()
                        pending_action["name"]      = None
                        pending_action["timestamp"] = None

            if action_thread and action_thread.is_alive():
                cv2.putText(frame, "Executing...",
                            (10, 80), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)

            cv2.imshow("Spot Gesture Control", frame)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break

    finally:
        cv2.destroyAllWindows()
        landmarker.close()
        if action_thread and action_thread.is_alive():
            print("Waiting for current action to finish...")
            action_thread.join(timeout=10)
        time.sleep(1.5)


# ----------------------------
# Spot connection
# ----------------------------
def connect_to_robot():
    print("Setting up logging...")
    bosdyn.client.util.setup_logging()
    print("Creating SDK...")
    sdk = create_standard_sdk("SpotGestureRecognizer")
    print("Creating robot instance...")
    robot = sdk.create_robot(ROBOT_IP)
    print("Authenticating with robot...")
    robot.authenticate(USERNAME, PASSWORD)
    print("Syncing...")
    robot.time_sync.wait_for_sync()
    print("Creating lease client...")
    lease_client = robot.ensure_client(LeaseClient.default_service_name)
    print("Creating command client...")
    command_client = robot.ensure_client(RobotCommandClient.default_service_name)
    print("Creating image client...")
    image_client = robot.ensure_client(ImageClient.default_service_name)

    if not robot.is_powered_on():
        print("Powering on Spot...")
        robot.power_on(timeout_sec=20)

    return robot, lease_client, command_client, image_client


# ----------------------------
# Main entry point
# ----------------------------
if __name__ == "__main__":
    print("=== SCRIPT STARTING ===")
    robot, lease_client, command_client, image_client = connect_to_robot()

    print("Acquiring lease...")
    lease_client.take()
    lease_keep_alive = LeaseKeepAlive(lease_client, must_acquire=True)

    print("Spot ready for gesture control.")

    try:
        run_gesture_recognition(robot, lease_client, command_client, image_client)
    except KeyboardInterrupt:
        print("\nInterrupted by user.")
    finally:
        print("Shutting down...")
        lease_keep_alive.shutdown()
