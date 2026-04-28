from flask import Flask, Response, render_template, abort, jsonify

import argparse
import logging
import sys
import time
import threading

import cv2
import numpy as np
from scipy import ndimage

import bosdyn.client
import bosdyn.client.util
from bosdyn.api import image_pb2
from bosdyn.client.image import ImageClient, build_image_request
from bosdyn.client.time_sync import TimedOutError

_LOGGER = logging.getLogger(__name__)

ROTATION_ANGLE = {
    'back_fisheye_image': 0,
    'frontleft_fisheye_image': -78,
    'frontright_fisheye_image': -102,
    'left_fisheye_image': 0,
    'right_fisheye_image': 180,
}

CAMERA_LABELS = {
    'frontleft_fisheye_image': 'Front Left',
    'frontright_fisheye_image': 'Front Right',
    'left_fisheye_image': 'Left',
    'right_fisheye_image': 'Right',
    'back_fisheye_image': 'Back',
}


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


def reset_image_client(robot):
    """Recreate the ImageClient after repeated timeouts."""
    del robot.service_clients_by_name['image']
    del robot.channels_by_authority['api.spot.robot']
    return robot.ensure_client('image')


# ---------------------------------------------------------------------------
# Spot SDK setup (runs once at startup)
# ---------------------------------------------------------------------------
parser = argparse.ArgumentParser()
bosdyn.client.util.add_base_arguments(parser)
parser.add_argument(
    '--image-sources', nargs='+',
    default=list(CAMERA_LABELS.keys()),
    help='Space-separated list of image sources to expose',
)
parser.add_argument(
    '--image-service',
    default=ImageClient.default_service_name,
    help='Name of the image service to query.',
)
parser.add_argument(
    '--auto-rotate',
    action='store_true',
    help='Rotate right and front images to be upright',
)

options = parser.parse_args()

sdk = bosdyn.client.create_standard_sdk('image_capture')
robot = sdk.create_robot(options.hostname)
bosdyn.client.util.authenticate(robot)
robot.sync_with_directory()
robot.time_sync.wait_for_sync()

image_client = robot.ensure_client(options.image_service)

# Only expose cameras the user asked for (or all five by default)
available_cameras = {
    name: CAMERA_LABELS.get(name, name)
    for name in options.image_sources
}

# Lock protects image_client against concurrent resets
_client_lock = threading.Lock()
_timeout_count = 0

# ---------------------------------------------------------------------------
# Flask application
# ---------------------------------------------------------------------------
app = Flask(__name__)


def generate_frames(camera_name: str):
    """Yield MJPEG frames for a single Spot camera."""
    global image_client, _timeout_count

    request = [build_image_request(camera_name)]

    while True:
        try:
            with _client_lock:
                images = image_client.get_image(request, timeout=3.0)
                _timeout_count = 0

            frame = image_to_opencv(images[0], auto_rotate=options.auto_rotate)

            _, jpeg = cv2.imencode('.jpg', frame)
            yield (
                b'--frame\r\n'
                b'Content-Type: image/jpeg\r\n\r\n' + jpeg.tobytes() + b'\r\n'
            )

        except TimedOutError:
            with _client_lock:
                _timeout_count += 1
                if _timeout_count >= 5:
                    _LOGGER.info('Resetting image client after 5 timeouts.')
                    image_client = reset_image_client(robot)
                    _timeout_count = 0
            continue

        except Exception as err:
            _LOGGER.warning('Frame error on %s: %s', camera_name, err)
            time.sleep(0.1)
            continue


@app.route('/')
def index():
    return render_template('index.html', cameras=available_cameras)


@app.route('/api/cameras')
def api_cameras():
    """Return available cameras as JSON (used by the frontend)."""
    return jsonify(available_cameras)


@app.route('/stream/<camera_name>')
def stream(camera_name):
    if camera_name not in available_cameras:
        abort(404, description=f'Unknown camera: {camera_name}')
    return Response(
        generate_frames(camera_name),
        mimetype='multipart/x-mixed-replace; boundary=frame',
    )


if __name__ == '__main__':
    app.run(host='0.0.0.0', debug=False, port=5009)
