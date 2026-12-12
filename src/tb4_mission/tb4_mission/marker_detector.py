"""Detect variable-size ArUco targets using calibrated RGB + 2-D LiDAR."""

from collections import defaultdict, deque
from concurrent.futures import ThreadPoolExecutor
import csv
from dataclasses import dataclass
import json
import math
from pathlib import Path
import shutil
import subprocess
import time

import cv2
import numpy as np
import rclpy
from ament_index_python.packages import get_package_share_path
from geometry_msgs.msg import PoseStamped
from rclpy.node import Node
from rclpy.qos import QoSProfile, DurabilityPolicy, ReliabilityPolicy, qos_profile_sensor_data
from rclpy.time import Time
from cv_bridge import CvBridge, CvBridgeError
from sensor_msgs.msg import CameraInfo, CompressedImage, Image, LaserScan
from std_msgs.msg import Bool, Header, String
from std_srvs.srv import Trigger
from tf2_ros import Buffer, TransformListener, TransformException
from visualization_msgs.msg import Marker, MarkerArray

from .marker_geometry import (detect_original_markers, intersect_support_surface,
                              marker_center, rotate_vector, scale_camera_intrinsics, scan_points)
from .box_resume import saved_targets
from .target_store import TargetStore, write_finalized_receipt, write_targets_csv
from .marker_debug import MarkerSnapshots


def _stamp(stamp):
    return stamp.sec + stamp.nanosec*1e-9


def _rigid(transform):
    translation, rotation = transform.transform.translation, transform.transform.rotation
    return ((translation.x, translation.y, translation.z),
            (rotation.x, rotation.y, rotation.z, rotation.w))


MIN_VERIFICATION_INCIDENCE = math.cos(math.radians(25))
EXPLORATION_CANDIDATE_LIFETIME_SEC = 90.0
IGNORED_MARKER_IDS = frozenset({0, 1023})


def _recent_fps(samples, now):
    while samples and now-samples[0] > 3.0:
        samples.popleft()
    if len(samples) < 2 or samples[-1] == samples[0]:
        return 0.
    return (len(samples)-1)/(samples[-1]-samples[0])


@dataclass
class PendingFrame:
    header: Header
    width: int
    height: int
    info: CameraInfo | None
    detections: list
    evidence_image: Image | None
    scan: LaserScan | None = None


class MarkerDetector(Node):
    def __init__(self):
        super().__init__("marker_detector")
        self.declare_parameter('simulation_clock', False)
        self.simulation_clock = self.get_parameter('simulation_clock').value
        defaults = {
            "output_dir": "results/latest", "resume_boxes": "", "map_frame": "map", "odom_frame": "odom",
            "base_frame": "base_link", "scan_topic": "scan",
            "image_topic": "/oakd/rgb/preview/image_raw",
            "camera_info_topic": "/oakd/rgb/preview/camera_info",
            "camera_calibration_scale": 1.0,
            "sync_tolerance_sec": 0.15, "sensor_max_age_sec": 1.5,
            "processing_hz": 5.0, "processing_delay_sec": 0.15, "confirmations": 3,
            "confirmation_frames": 5, "confirmation_spread_m": 0.35, "confirmation_interval_sec": 0.15,
            "confirmation_window_sec": 4.0, "surface_max_gap_m": 0.20,
            "surface_max_residual_m": 0.035, "surface_min_support": 5,
            "max_target_distance_m": 6.0, "max_confirmation_distance_m": 1.8,
            "tracking_enabled": True,
            'verify_on_arrival': False,
            'save_detection_images': True,
            'visualization_hz': 2.0,
            'preview_max_width': 640,
            'play_marker_sound': True,
        }
        for name, value in defaults.items():
            self.declare_parameter(name, value)
        self.p = {name: self.get_parameter(name).value for name in defaults}
        if self.p["processing_hz"] <= 0 or self.p["sensor_max_age_sec"] <= 0:
            raise ValueError("processing_hz and sensor_max_age_sec must be positive")
        if self.p['visualization_hz'] <= 0 or self.p['preview_max_width'] <= 0:
            raise ValueError('visualization_hz and preview_max_width must be positive')
        if self.p['confirmation_frames'] < 1:
            raise ValueError('confirmation_frames must be positive')
        self.seen_frames = defaultdict(set)
        self.confirmed_ids = set()
        self.archived_targets = (saved_targets(self.p['resume_boxes'], self.p['map_frame'])
                                 if self.p['resume_boxes'] else {})
        position_interval = self.p['confirmation_interval_sec'] if self.p['verify_on_arrival'] else 0.
        self.store = TargetStore(self.p["confirmations"], self.p["confirmation_spread_m"],
                                 position_interval, self.p["confirmation_window_sec"])
        self.candidates = TargetStore(2, self.p['confirmation_spread_m'],
                                     position_interval, self.p['confirmation_window_sec'])
        directory = Path(self.p['output_dir']).expanduser()
        directory.mkdir(parents=True, exist_ok=True)
        self.event_stream = (directory / 'marker_events.csv').open('w', newline='')
        self.event_writer = csv.writer(self.event_stream)
        self.event_writer.writerow(['image_stamp_sec', 'id', 'status', 'distance_m', 'odom_x', 'odom_y'])
        self.quality_stream = (directory / 'marker_quality.csv').open('w', newline='')
        self.quality_writer = csv.writer(self.quality_stream)
        self.quality_writer.writerow(['image_stamp_sec', 'frame_id', 'width', 'height',
                                     'opencv_ids', 'accepted_ids', 'undecoded_quads', 'rejections_json'])
        self.last_quality_log = -math.inf
        self.create_timer(1.0, self.flush_events)
        self.snapshots = MarkerSnapshots(directory)
        self.verification_snapshots = MarkerSnapshots(directory, interval=0., directory='marker_verifications')
        self.bridge = CvBridge()
        self.tf = Buffer()
        self.tf_listener = TransformListener(self.tf, self)
        self.scans = deque(maxlen=80)
        self.images = deque(maxlen=20)
        self.pending_frames = deque(maxlen=math.ceil(self.p['processing_hz']*self.p['sensor_max_age_sec'])+2)
        self.camera_info = None
        self.last_image_stamp = -math.inf
        self.last_detected_ids = ()
        self.last_detection_log = 0.0
        self.last_preview = -math.inf
        self.last_preview_stamp = -math.inf
        self.camera_arrivals = deque(maxlen=240)
        self.detection_times = deque(maxlen=240)
        self.last_rgb_stamp = -math.inf
        self.last_ready = -math.inf
        self.visible_estimates = []
        self.verifying_marker_id = None
        self.verification_stamp = math.inf
        self.last_map_markers = None
        self.last_warning = {}
        self.marker_sound = (ThreadPoolExecutor(max_workers=1, thread_name_prefix='marker-sound')
                             if self.p['play_marker_sound'] else None)
        self.last_export = None
        self.tracking_active = self.p["tracking_enabled"]
        self.finalize_pending = False
        self.frozen_targets = None
        self.receipt_path = Path(self.p["output_dir"]).expanduser() / "targets_finalized.json"
        self.receipt_path.unlink(missing_ok=True)
        transient = QoSProfile(depth=1, reliability=ReliabilityPolicy.RELIABLE,
                               durability=DurabilityPolicy.TRANSIENT_LOCAL)
        self.targets_pub = self.create_publisher(String, "mission/targets", transient)
        self.candidates_pub = self.create_publisher(String, 'mission/marker_candidates', transient)
        self.detected_ids_pub = self.create_publisher(String, "mission/detected_ids", transient)
        self.image_pub = self.create_publisher(Image, "mission/marker_image", qos_profile_sensor_data)
        self.camera_header_pub = self.create_publisher(Header, 'mission/camera_header', qos_profile_sensor_data)
        self.camera_view_pub = self.create_publisher(PoseStamped, 'mission/camera_view_pose', qos_profile_sensor_data)
        self.markers_pub = self.create_publisher(MarkerArray, "mission/markers", transient)
        self.ready_pub = self.create_publisher(Bool, "mission/perception_ready", 1)
        self.create_subscription(LaserScan, self.p["scan_topic"], self.on_scan,
                                 qos_profile_sensor_data)
        image_topic = self.p["image_topic"]
        if image_topic.endswith('/compressed'):
            self.create_subscription(CompressedImage, image_topic, self.on_compressed_image, qos_profile_sensor_data)
        else:
            self.create_subscription(Image, image_topic, self.on_image, qos_profile_sensor_data)
        self.create_subscription(CameraInfo, self.p["camera_info_topic"], self.on_info,
                                 qos_profile_sensor_data)
        self.create_subscription(String, "mission/state", self.on_state, transient)
        self.create_service(Trigger, "mission/reset_targets", self.reset_targets)
        self.create_timer(1.0/self.p["processing_hz"], self.process_image)
        self.create_timer(0.5, self.publish)
        self.write_export(list(self.archived_targets.values()))
        self.publish_targets(list(self.archived_targets.values()))
        self.get_logger().info("ArUco ORIGINAL + LiDAR surface localization ready; waiting for camera, scan and TF")

    def _now(self):
        if self.simulation_clock:
            return self.get_clock().now().nanoseconds*1e-9
        return time.monotonic()

    def on_image(self, message):
        self.camera_arrivals.append(self._now())
        self.images.append(message)
        self.camera_header_pub.publish(message.header)

    def on_compressed_image(self, message):
        self.on_image(message)

    def flush_events(self):
        self.event_stream.flush()
        self.quality_stream.flush()

    def on_scan(self, message):
        self.scans.append(message)

    def on_info(self, message):
        scale_camera_intrinsics(message, self.p['camera_calibration_scale'])
        self.camera_info = message

    def on_state(self, message):
        try:
            payload = json.loads(message.data)
            state = payload.get('state')
        except (ValueError, TypeError, AttributeError):
            return
        self.verifying_marker_id = None
        self.verification_stamp = math.inf
        if state == 'running' and self.p['verify_on_arrival']:
            marker_id = payload.get('marker_verify_id')
            stamp = payload.get('marker_verify_stamp')
            if type(marker_id) is int and type(stamp) in (int, float) and math.isfinite(stamp):
                self.verifying_marker_id, self.verification_stamp = marker_id, stamp
        if state == "stopping":
            self.tracking_active = False
        elif state in ("finished", "error") and self.frozen_targets is None:
            self.tracking_active = False
            self.finalize_pending = True
            self.publish()

    def warn(self, reason, key=None):
        now = self._now()
        key = reason if key is None else key
        if now - self.last_warning.get(key, -math.inf) > 10.0:
            self.get_logger().warning(reason)
            self.last_warning[key] = now

    def reset_targets(self, request, response):
        del request
        try:
            self.receipt_path.unlink(missing_ok=True)
        except OSError as exc:
            response.success = False
            response.message = "Unable to remove stale finalization receipt: " + str(exc)
            return response
        self.seen_frames.clear()
        self.confirmed_ids.clear()
        self.store.clear()
        self.candidates.clear()
        self.visible_estimates = []
        self.verifying_marker_id = None
        self.verification_stamp = math.inf
        self.candidates_pub.publish(String(data=json.dumps({'frame_id': self.p['map_frame'], 'targets': []})))
        self.tracking_active = self.p["tracking_enabled"]
        self.finalize_pending = False
        self.frozen_targets = None
        self.last_image_stamp = max((_stamp(image.header.stamp) for image in self.images),
                                    default=self.last_rgb_stamp)
        self.images.clear()
        self.last_rgb_stamp = self.last_image_stamp
        self.pending_frames.clear()
        saved = self.write_export(list(self.archived_targets.values()))
        self.publish_targets(list(self.archived_targets.values()))
        response.success = saved
        response.message = "Target observations cleared" if saved else "Unable to write targets.csv"
        return response

    def count_image_frames(self, ids, header):
        # Count distinct capture times even if a camera resends the same frame.
        stamp_ns = header.stamp.sec*1_000_000_000+header.stamp.nanosec
        for marker_id in ids:
            if marker_id not in self.confirmed_ids:
                frames = self.seen_frames[marker_id]
                if len(frames) < self.p['confirmation_frames']:
                    frames.add(stamp_ns)

    def _paired_scan(self, stamp):
        scan = min(self.scans, key=lambda s: abs(_stamp(s.header.stamp)-stamp), default=None)
        if scan is not None and abs(_stamp(scan.header.stamp)-stamp) <= self.p['sync_tolerance_sec']:
            return scan
        return None

    def _capture_transforms(self, header, scan):
        return tuple(self.tf.lookup_transform(self.p['odom_frame'], frame, Time.from_msg(stamp))
                     for frame, stamp in ((header.frame_id, header.stamp),
                                          (scan.header.frame_id, scan.header.stamp),
                                          (self.p['base_frame'], header.stamp)))

    def process_image(self):
        now = self.get_clock().now().nanoseconds*1e-9
        oldest = now-self.p['sensor_max_age_sec']
        while self.pending_frames and _stamp(self.pending_frames[0].header.stamp) < oldest:
            self.pending_frames.popleft()
        eligible = [item for item in self.images
                    if oldest <= _stamp(item.header.stamp) <= now-self.p['processing_delay_sec']
                    and _stamp(item.header.stamp) > self.last_rgb_stamp]
        if eligible:
            image = eligible[-1]
            # On a burst (e.g. startup), use an already localizable frame first.
            # Once TF lags, continue live RGB detection and retry its results separately.
            if len(eligible) > 1 and not self.pending_frames and self.camera_info is not None:
                for candidate in reversed(eligible):
                    scan = self._paired_scan(_stamp(candidate.header.stamp))
                    if scan is None or not candidate.header.frame_id or not scan.header.frame_id:
                        continue
                    try:
                        self._capture_transforms(candidate.header, scan)
                    except TransformException:
                        continue
                    image = candidate
                    break
            self.last_rgb_stamp = _stamp(image.header.stamp)
            self._detect_frame(image)
        elif self.images:
            camera_age = now-_stamp(self.images[-1].header.stamp)
            if camera_age > self.p['sensor_max_age_sec'] or camera_age < -.1:
                self.warn("Camera timestamp is stale or clocks differ; synchronize laptop and robot clocks")
        self._retry_localization(now)

    def _detect_frame(self, image):
        info = self.camera_info
        stamp = _stamp(image.header.stamp)
        if stamp <= 0:
            self.warn('Camera frame has no usable capture time')
            return
        try:
            if isinstance(image, CompressedImage):
                pixels = self.bridge.compressed_imgmsg_to_cv2(image, desired_encoding='bgr8')
                raw = self.bridge.cv2_to_imgmsg(pixels, encoding='bgr8')
                raw.header = image.header
                image = raw
            gray = self.bridge.imgmsg_to_cv2(image, desired_encoding="mono8")
            quality = {}
            detections = detect_original_markers(gray, diagnostics=quality, ignored_ids=IGNORED_MARKER_IDS)
            ids = tuple(sorted({marker_id for marker_id, _ in detections}))
            if self.tracking_active and not self.p['verify_on_arrival']:
                self.count_image_frames(ids, image.header)
            decoded = quality['decoded']
            quality_now = self._now()
            self.detection_times.append(quality_now)
            if decoded or quality_now-self.last_quality_log >= 1.0:
                self.quality_writer.writerow([stamp, image.header.frame_id, image.width, image.height,
                    json.dumps([d['id'] for d in decoded]), json.dumps(ids), quality['undecoded_quads'],
                    json.dumps([{'id': d['id'], 'reason': d['rejection']} for d in decoded if d['rejection']])])
                self.last_quality_log = quality_now
            for record in decoded:
                if record['rejection']:
                    self.event_writer.writerow([stamp, record['id'], 'id_rejected_'+record['rejection'], '', '', ''])
            if ids != self.last_detected_ids or (ids and self._now()-self.last_detection_log >= 5.0):
                self.get_logger().info(f'Camera ArUco IDs: {list(ids)}; image {image.width}x{image.height}; '
                                       'ID detection alone is not a confirmed map position')
                self.last_detected_ids = ids
                self.last_detection_log = self._now()
            self.detected_ids_pub.publish(String(data=json.dumps({
                "frame_id": image.header.frame_id, "stamp": stamp,
                "ids": sorted({marker_id for marker_id, _ in detections}),
            })))
            for marker_id, _ in detections:
                self.event_writer.writerow([stamp, marker_id, 'id_detected', '', '', ''])
            raw_detections = [(d['id'], np.asarray(d['corners'])) for d in decoded]
            if self.p['save_detection_images'] and self.snapshots.can_submit(raw_detections, allow_empty=True):
                try:
                    self.snapshots.submit(self.bridge.imgmsg_to_cv2(image, desired_encoding='bgr8'),
                        raw_detections, {'image_stamp_sec': stamp, 'frame_id': image.header.frame_id,
                                     'camera_k': list(info.k) if info else [],
                                     'camera_d': list(info.d) if info else [],
                                     'camera_distortion_model': info.distortion_model if info else '',
                                     'accepted_ids': list(ids), 'filter_diagnostics': quality,
                                     'sample_kind': 'decoded' if decoded else 'periodic_no_marker'},
                        allow_empty=True)
                except (OSError, ValueError, CvBridgeError, cv2.error) as exc:
                    self.warn('Unable to save marker image evidence: ' + str(exc))
            self.publish_preview(gray, detections, image.header)
        except (CvBridgeError, cv2.error, ValueError) as exc:
            self.last_ready = -math.inf
            self.warn("Marker image processing failed: " + str(exc))
            return
        if not image.header.frame_id:
            self.warn('ID detection is running; camera frame ID is required for localization')
            return
        # Passive mapping only needs corners and calibration while TF catches up.
        evidence = image if detections and self.p['verify_on_arrival'] and self.p['save_detection_images'] else None
        self.pending_frames.append(PendingFrame(image.header, image.width, image.height, info, detections, evidence))

    def _retry_localization(self, now):
        # Keep localization chronological. A missing transform on one sensor
        # frame must not prevent a newer, valid observation from being used.
        processed = 0
        for frame in tuple(self.pending_frames):
            stamp = _stamp(frame.header.stamp)
            if frame.scan is None:
                frame.scan = self._paired_scan(stamp)
            scan = frame.scan
            info = frame.info if frame.info is not None else self.camera_info
            if info is None or scan is None:
                self.warn('Waiting for CameraInfo and synchronized LiDAR', key='perception_sync')
                continue
            if (not scan.header.frame_id or _stamp(scan.header.stamp) <= 0
                    or now-_stamp(scan.header.stamp) > self.p['sensor_max_age_sec']):
                continue
            try:
                transforms = self._capture_transforms(frame.header, scan)
            except TransformException as exc:
                self.warn('Retaining camera observations for capture-time TF: ' + str(exc), key='perception_tf')
                continue
            while self.pending_frames and _stamp(self.pending_frames[0].header.stamp) <= stamp:
                self.pending_frames.popleft()
            self._localize_frame(frame, info, scan, transforms)
            # Drain a temporary backlog faster than capture without monopolizing
            # the executor that also delivers the next TF updates.
            processed += 1
            if processed >= 2:
                break

    def _localize_frame(self, frame, info, scan, transforms):
        stamp = _stamp(frame.header.stamp)
        if (info.width != frame.width or info.height != frame.height or
                not frame.header.frame_id or info.header.frame_id != frame.header.frame_id or
                info.k[0] <= 0 or info.k[4] <= 0 or
                not all(math.isfinite(value) for value in list(info.k)+list(info.d))):
            self.last_ready = -math.inf
            self.warn("CameraInfo dimensions, frame or calibration do not match RGB image")
            return
        if (not scan.header.frame_id or scan.angle_increment == 0 or
                not all(math.isfinite(value) for value in
                        (scan.angle_min, scan.angle_increment, scan.range_min, scan.range_max)) or
                scan.range_min < 0 or scan.range_max <= scan.range_min or
                sum(math.isfinite(value) and scan.range_min <= value <= scan.range_max
                    for value in scan.ranges) < self.p["surface_min_support"]):
            self.last_ready = -math.inf
            self.warn("LiDAR scan has insufficient finite returns")
            return
        try:
            camera_transform, scan_transform, base_transform = transforms
            origin, rotation = _rigid(camera_transform)
            base_origin, _ = _rigid(base_transform)
            scan_translation, scan_rotation = _rigid(scan_transform)
            if info.distortion_model not in ("", "plumb_bob", "rational_polynomial", "equidistant"):
                raise ValueError("Unsupported camera distortion model: " + info.distortion_model)
            # Report freshness of the sensor pair, including time spent waiting for TF.
            age = self.get_clock().now().nanoseconds*1e-9-min(stamp, _stamp(scan.header.stamp))
            if age > self.p['sensor_max_age_sec']:
                return
            self.last_ready = self._now()-max(0., age)
            self.last_image_stamp = stamp
            if not self.tracking_active:
                return
            if self.camera_view_pub.get_subscription_count():
                view = PoseStamped()
                view.header.frame_id = self.p['odom_frame']
                view.header.stamp = frame.header.stamp
                t = camera_transform.transform.translation
                view.pose.position.x, view.pose.position.y, view.pose.position.z = t.x, t.y, t.z
                view.pose.orientation = camera_transform.transform.rotation
                self.camera_view_pub.publish(view)
            if not frame.detections:
                return
            points = scan_points(scan.ranges, scan.angle_min, scan.angle_increment,
                                 scan.range_min, scan.range_max, scan_translation, scan_rotation)
            camera_matrix = np.asarray(info.k, dtype=np.float64).reshape(3, 3)
            distortion = np.asarray(info.d, dtype=np.float64)
            new_pin = False
            ready_to_map = set()
            for marker_id, corners in frame.detections:
                pixel = np.asarray(marker_center(corners), dtype=np.float64).reshape(1, 1, 2)
                if info.distortion_model == "equidistant":
                    normalized = cv2.fisheye.undistortPoints(pixel, camera_matrix, distortion)
                else:
                    normalized = cv2.undistortPoints(pixel, camera_matrix, distortion)
                u, v = normalized.reshape(2)
                ray = rotate_vector((float(u), float(v), 1.0), rotation)
                estimate = intersect_support_surface(
                    origin, ray, points, max_gap=self.p["surface_max_gap_m"],
                    max_residual=self.p["surface_max_residual_m"],
                    min_support=self.p["surface_min_support"],
                    max_distance=self.p["max_target_distance_m"],
                    # Hardware odom Z need not put the floor at zero. Apply
                    # physical height limits relative to capture-time base_link.
                    min_height=base_origin[2]-0.05, max_height=base_origin[2]+3.0)
                if estimate is None:
                    self.event_writer.writerow([stamp, marker_id, 'no_lidar_surface', '', '', ''])
                    continue
                distance = math.hypot(estimate.x-base_origin[0], estimate.y-base_origin[1])
                point = (estimate.x, estimate.y, estimate.z)
                localized = self.candidates.observe(marker_id, point, stamp, normal=estimate.normal)
                if localized:
                    new_pin |= self.candidates.tracks[marker_id].observations <= self.candidates.confirmations
                status = 'candidate_far'
                if distance <= self.p['max_confirmation_distance_m']:
                    if self.p['verify_on_arrival'] and (marker_id != self.verifying_marker_id or
                            stamp < self.verification_stamp or estimate.incidence < MIN_VERIFICATION_INCIDENCE):
                        self.event_writer.writerow([stamp, marker_id, 'candidate_awaiting_frontal_view',
                                                    distance, estimate.x, estimate.y])
                        continue
                    accepted = self.store.observe(marker_id, point, stamp)
                    status = 'observation_accepted' if accepted else 'observation_rejected'
                    localized |= accepted
                    if self.p['verify_on_arrival'] and accepted and self.store.tracks[marker_id].confirmed:
                        if marker_id not in self.confirmed_ids:
                            ready_to_map.add(marker_id)
                            if frame.evidence_image is not None:
                                self.save_verification_image(frame.evidence_image, marker_id, corners, distance, estimate.incidence)
                if localized and marker_id not in self.confirmed_ids:
                    if len(self.seen_frames.get(marker_id, ())) >= self.p['confirmation_frames']:
                        ready_to_map.add(marker_id)
                if localized and marker_id in self.confirmed_ids:
                    status = 'confirmed'
                self.event_writer.writerow([stamp, marker_id, status, distance, estimate.x, estimate.y])
            if new_pin or ready_to_map:
                self.publish(observed_ids=ready_to_map, stamp=stamp)
        except (ValueError, CvBridgeError, cv2.error) as exc:
            self.last_ready = -math.inf
            self.warn("Perception waiting: " + str(exc))

    def play_confirmation_sound(self):
        sound = get_package_share_path('tb4_mission') / 'sounds' / 'marker-confirmed.wav'
        player = shutil.which('pw-play') or shutil.which('paplay')
        if player is None or not sound.is_file():
            self.warn(f'Marker alert requires pw-play or paplay and the installed sound file {sound}.',
                      key='marker_sound')
            return
        try:
            subprocess.run([player, str(sound)], check=True, timeout=3.,
                           stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        except (OSError, subprocess.SubprocessError) as exc:
            self.warn('Marker alert could not play on the local audio output: ' + str(exc),
                      key='marker_sound')

    def save_verification_image(self, image, marker_id, corners, distance, incidence):
        try:
            self.verification_snapshots.submit(
                self.bridge.imgmsg_to_cv2(image, desired_encoding='bgr8'), [(marker_id, corners)],
                {'sample_kind': 'frontal_verification', 'image_stamp_sec': _stamp(image.header.stamp),
                 'frame_id': image.header.frame_id, 'distance_m': distance,
                 'incidence_deg': math.degrees(math.acos(min(1., incidence)))})
        except (OSError, ValueError, CvBridgeError, cv2.error) as exc:
            self.warn('Unable to save frontal verification image: ' + str(exc))

    def publish_preview(self, gray, detections, header):
        now = self._now()
        stamp = _stamp(header.stamp)
        if (not self.image_pub.get_subscription_count() or
                stamp <= self.last_preview_stamp):
            return
        preview_rate = self.p['visualization_hz']
        if preview_rate < self.p['processing_hz'] and now-self.last_preview < 1.0/preview_rate:
            return
        try:
            height, width = gray.shape
            preview_width = min(width, self.p['preview_max_width'])
            preview_height = max(1, round(height*preview_width/width))
            if preview_width != width:
                annotated = cv2.resize(gray, (preview_width, preview_height), interpolation=cv2.INTER_AREA)
            else:
                annotated = gray.copy()
            font = cv2.FONT_HERSHEY_SIMPLEX
            scale_xy = np.array((preview_width/width, preview_height/height), dtype=np.float32)
            for marker_id, corners in detections:
                outline = np.rint(corners.reshape(4, 2)*scale_xy).astype(np.int32)
                label_origin = tuple(outline[0]+(3, -5))
                cv2.polylines(annotated, [outline], True, 0, 4, cv2.LINE_AA)
                cv2.polylines(annotated, [outline], True, 255, 2, cv2.LINE_AA)
                cv2.putText(annotated, str(marker_id), label_origin, font, .6, 0, 4, cv2.LINE_AA)
                cv2.putText(annotated, str(marker_id), label_origin, font, .6, 255, 1, cv2.LINE_AA)
            received_fps = _recent_fps(self.camera_arrivals, now)
            detection_fps = _recent_fps(self.detection_times, now)
            captions = (
                f'Input {width}x{height}   {received_fps:.1f} FPS',
                f'ArUco {detection_fps:.1f} FPS   |   View {preview_width}x{preview_height}',
            )
            scale = .65 if preview_width >= 480 else .44
            for row, caption in enumerate(captions, 1):
                origin = (10, round(row * 34 * scale))
                cv2.putText(annotated, caption, origin, font, scale, 0, 5, cv2.LINE_AA)
                cv2.putText(annotated, caption, origin, font, scale, 255, 1, cv2.LINE_AA)
            preview = self.bridge.cv2_to_imgmsg(annotated, encoding='mono8')
            preview.header = header
            self.image_pub.publish(preview)
            self.last_preview = now
            self.last_preview_stamp = stamp
        except (CvBridgeError, cv2.error, ValueError) as exc:
            self.warn('Camera preview failed: ' + str(exc), key='camera_preview')

    def write_export(self, targets):
        # Export updates after loop closure even if there are no new detections.
        signature = tuple((item["id"], round(item["x"], 6), round(item["y"], 6)) for item in targets)
        if signature == self.last_export:
            return True
        try:
            write_targets_csv(self.p["output_dir"], targets)
            self.last_export = signature
            return True
        except OSError as exc:
            self.warn("Unable to save targets.csv: " + str(exc))
            return False

    def publish_targets(self, targets):
        self.last_mapped_targets = targets
        self.targets_pub.publish(String(data=json.dumps({"frame_id": self.p["map_frame"],
                                                        "targets": targets})))
        states = {t['id']: (t['x'], t['y'], False) for t in self.visible_estimates}
        states.update({t['id']: (t['x'], t['y'], True) for t in targets})
        previous = self.last_map_markers
        if previous == states:
            return
        message = MarkerArray()
        if previous is None:
            clear = Marker()
            clear.header.frame_id = self.p['map_frame']
            clear.action = Marker.DELETEALL
            message.markers.append(clear)
        for marker_id, (_, _, confirmed) in (previous or {}).items():
            if marker_id not in states or states[marker_id][2] != confirmed:
                for namespace in (('targets', 'target_labels') if confirmed else ('candidates', 'candidate_labels')):
                    deleted = Marker()
                    deleted.header.frame_id = self.p['map_frame']
                    deleted.ns, deleted.id, deleted.action = namespace, marker_id, Marker.DELETE
                    message.markers.append(deleted)
        for marker_id, (x, y, confirmed) in states.items():
            for label in (False, True):
                marker = Marker()
                marker.header.frame_id = self.p["map_frame"]
                marker.ns = ("target_labels" if label else "targets") if confirmed else (
                    'candidate_labels' if label else 'candidates')
                marker.id = marker_id
                marker.type = Marker.TEXT_VIEW_FACING if label else Marker.SPHERE
                marker.action = Marker.ADD
                marker.pose.position.x = x
                marker.pose.position.y = y + 0.3 if label else y
                marker.pose.position.z = 0.36 if label else 0.18
                marker.pose.orientation.w = 1.0
                marker.scale.x = marker.scale.y = marker.scale.z = 0.32 if label else 0.36
                marker.color.r = 0.1
                marker.color.g = 0.9
                marker.color.b = 0.1
                if not confirmed:
                    marker.color.r, marker.color.g, marker.color.b = 1.0, .5, 0.0
                marker.color.a = 1.0
                if label:
                    marker.color.r, marker.color.g, marker.color.b = 0.03, 0.09, 0.23
                    marker.text = f'ID {marker_id}' + ('' if confirmed else ' (estimate)')
                message.markers.append(marker)
        self.markers_pub.publish(message)
        self.last_map_markers = states

    def finalize(self, targets):
        if not self.write_export(targets):
            return
        try:
            write_finalized_receipt(self.p["output_dir"], self.p["map_frame"], targets)
            self.frozen_targets = targets
        except OSError as exc:
            self.warn("Unable to acknowledge target finalization: " + str(exc))

    def publish(self, *, observed_ids=(), stamp=None):
        self.ready_pub.publish(Bool(data=self._now()-self.last_ready <= self.p["sensor_max_age_sec"]))
        if self.frozen_targets is not None:
            self.publish_targets(self.frozen_targets)
            return
        ids = self.confirmed_ids.union(observed_ids)
        targets = []
        if ids:
            try:
                translation, rotation = _rigid(self.tf.lookup_transform(
                    self.p["map_frame"], self.p["odom_frame"], Time()))
                if self.p['verify_on_arrival']:
                    positions = self.store.project(translation, rotation)
                else:
                    # Prefer a near LiDAR estimate when both tracks have a position.
                    positions = [t for store in (self.candidates, self.store)
                                 for t in store.project(translation, rotation, include_unconfirmed=True)]
                by_id = {t['id']: t for t in positions if all(math.isfinite(t[k]) for k in ('x','y','z'))}
                if not self.confirmed_ids.issubset(by_id):
                    raise ValueError('Previously mapped marker has no finite position')
                targets = [by_id[i] for i in sorted(ids.intersection(by_id))]
            except (TransformException, ValueError) as exc:
                # Keep existing pins. Only a fresh localized detection can promote a new ID.
                targets = [t for t in self.last_mapped_targets if t['id'] in self.confirmed_ids]
                self.warn('Marker map projection unavailable: ' + str(exc), key='marker_map_tf')
        new_ids = {t['id'] for t in targets} - self.confirmed_ids
        self.confirmed_ids.update(new_ids)
        if self.archived_targets:
            combined = {**self.archived_targets, **{t['id']: t for t in targets}}
            targets = [combined[i] for i in sorted(combined)]
            new_ids -= self.archived_targets.keys()
        self.publish_candidates()
        self.publish_targets(targets)
        if self.finalize_pending:
            self.finalize(targets)
        else:
            self.write_export(targets)
        for marker_id in sorted(new_ids):
            self.seen_frames.pop(marker_id, None)
            track = self.store.tracks.get(marker_id) or self.candidates.tracks[marker_id]
            x, y, _ = track.point
            self.event_writer.writerow([stamp, marker_id, 'confirmed', '', x, y])
            self.get_logger().info(f'Marker ID {marker_id} confirmed and published on the map')
            if self.marker_sound is not None:
                self.marker_sound.submit(self.play_confirmation_sound)

    def publish_candidates(self):
        now = self.get_clock().now().nanoseconds * 1e-9
        estimates = []
        if self.tracking_active and self.candidates.tracks:
            try:
                translation, rotation = _rigid(self.tf.lookup_transform(
                    self.p['map_frame'], self.p['odom_frame'], Time()))
                for target in self.candidates.project(translation, rotation, include_unconfirmed=True):
                    marker_id = target['id']
                    if marker_id in self.confirmed_ids:
                        continue
                    stamp = self.candidates.tracks[marker_id].last_stamp
                    if self.p['verify_on_arrival']:
                        lifetime = EXPLORATION_CANDIDATE_LIFETIME_SEC
                    elif target['observations'] >= self.candidates.confirmations:
                        lifetime = 30.0
                    else:
                        lifetime = self.p['confirmation_window_sec']
                    if 0 <= now-stamp <= lifetime:
                        estimates.append(dict(target, stamp=stamp))
            except TransformException:
                pass
        self.visible_estimates = estimates
        self.candidates_pub.publish(String(data=json.dumps({'frame_id': self.p['map_frame'],
                                                            'targets': estimates})))

    def destroy_node(self):
        if self.marker_sound is not None:
            self.marker_sound.shutdown(wait=True, cancel_futures=True)
        for snapshots in (self.snapshots, self.verification_snapshots):
            try:
                snapshots.close()
            except (OSError, ValueError, cv2.error) as exc:
                self.get_logger().warning('Unable to finish marker image evidence: ' + str(exc))
        self.event_stream.close()
        self.quality_stream.close()
        return super().destroy_node()


def main(args=None):
    rclpy.init(args=args)
    node = None
    try:
        node = MarkerDetector()
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        if node is not None:
            node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()
