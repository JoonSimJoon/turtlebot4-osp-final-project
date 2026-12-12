import pytest

cv2 = pytest.importorskip("cv2")
np = pytest.importorskip("numpy")

from tb4_mission.marker_geometry import detect_original_markers, marker_center


@pytest.mark.parametrize("marker_id,size", [(7, 100), (42, 140), (817, 180)])
def test_original_dictionary_variable_size_and_unknown_id(marker_id, size):
    dictionary = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_ARUCO_ORIGINAL)
    if hasattr(cv2.aruco, "generateImageMarker"):
        marker = cv2.aruco.generateImageMarker(dictionary, marker_id, size)
    else:
        marker = cv2.aruco.drawMarker(dictionary, marker_id, size)
    image = np.full((size+80, size+80), 255, dtype=np.uint8)
    image[40:40+size, 40:40+size] = marker
    detections = detect_original_markers(image)
    assert len(detections) == 1
    actual_id, corners = detections[0]
    assert actual_id == marker_id
    assert marker_center(corners) == pytest.approx(((size+79)/2, (size+79)/2), abs=1.0)


def test_blank_frame_has_no_false_target():
    assert detect_original_markers(np.full((250, 250), 255, dtype=np.uint8)) == []


def test_ros_detector_publishes_only_nonignored_ids_from_mixed_frame(tmp_path, monkeypatch):
    import csv
    import json
    from types import SimpleNamespace

    rclpy = pytest.importorskip('rclpy')
    from tb4_mission.marker_detector import MarkerDetector

    monkeypatch.setenv('ROS_DOMAIN_ID', '183')
    monkeypatch.setenv('ROS_LOCALHOST_ONLY', '1')
    rclpy.init(args=['--ros-args', '-p', f'output_dir:={tmp_path}'])
    node = None
    try:
        node = MarkerDetector()
        published_ids = []
        node.detected_ids_pub = SimpleNamespace(publish=lambda msg: published_ids.append(json.loads(msg.data)['ids']))
        dictionary = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_ARUCO_ORIGINAL)
        generate = getattr(cv2.aruco, 'generateImageMarker', None) or cv2.aruco.drawMarker
        pixels = np.full((200, 540), 255, dtype=np.uint8)
        for offset, marker_id in zip((30, 200, 370), (0, 817, 1023)):
            pixels[30:170, offset:offset+140] = generate(dictionary, marker_id, 140)
        assert sorted(marker_id for marker_id, _ in detect_original_markers(pixels)) == [0, 817, 1023]

        image = node.bridge.cv2_to_imgmsg(pixels, 'mono8')
        stamp = node.get_clock().now().nanoseconds - 200_000_000
        image.header.stamp.sec, image.header.stamp.nanosec = divmod(stamp, 1_000_000_000)
        image.header.frame_id = 'camera'
        node.on_image(image)
        node.process_image()
        # Five distinct decoded frames with no LiDAR never become a target.
        # Reprocessing a frame must not contribute to the threshold either.
        from copy import deepcopy
        alerts = []
        monkeypatch.setattr(node.marker_sound, 'submit', alerts.append)
        node.process_image()
        assert len(node.seen_frames[817]) == 1
        for i in range(1, 5):
            frame = deepcopy(image)
            frame.header.stamp.sec, frame.header.stamp.nanosec = divmod(stamp+i*1_000_000, 1_000_000_000)
            node.on_image(frame)
            node.process_image()
        node.publish()
        assert len(node.seen_frames[817]) == 5
        assert not node.confirmed_ids and not alerts and not node.last_mapped_targets
        assert (tmp_path/'targets.csv').read_text() == 'id,x,y\n'
    finally:
        if node is not None:
            node.destroy_node()
        rclpy.try_shutdown()

    assert published_ids and all(ids == [817] for ids in published_ids)
    with (tmp_path/'marker_events.csv').open() as stream:
        assert {int(row['id']) for row in csv.DictReader(stream)} == {817}
    metadata = json.loads((tmp_path/'marker_snapshots/0001.json').read_text())
    assert metadata['accepted_ids'] == [817]
    assert [record['id'] for record in metadata['filter_diagnostics']['decoded']] == [817]


@pytest.mark.parametrize('filtered',[False,True])
def test_missing_detection_still_records_raw_frame_and_filter_stage(tmp_path,monkeypatch,filtered):
    import csv,json
    rclpy=pytest.importorskip('rclpy')
    from tb4_mission.marker_detector import MarkerDetector
    from tb4_mission import marker_geometry
    rclpy.init(args=['--ros-args','-p',f'output_dir:={tmp_path}'])
    node=None
    try:
        node=MarkerDetector()
        pixels=np.full((200,200),255,dtype=np.uint8)
        if filtered:
            dictionary=cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_ARUCO_ORIGINAL)
            generator=getattr(cv2.aruco,'generateImageMarker',None) or cv2.aruco.drawMarker
            pixels[30:170,30:170]=generator(dictionary,7,140)
            monkeypatch.setattr(marker_geometry,'valid_marker_border',lambda *args: False)
        image=node.bridge.cv2_to_imgmsg(pixels,'mono8')
        now=node.get_clock().now().nanoseconds-200000000
        image.header.stamp.sec=int(now//1000000000)
        image.header.stamp.nanosec=int(now%1000000000)
        image.header.frame_id='camera'
        node.on_image(image)
        node.process_image()
    finally:
        if node is not None:node.destroy_node()
        rclpy.try_shutdown()
    with (tmp_path/'marker_quality.csv').open() as stream:
        rows=list(csv.DictReader(stream))
    assert json.loads(rows[0]['accepted_ids'])==[]
    assert json.loads(rows[0]['opencv_ids'])==([7] if filtered else [])
    metadata=json.loads((tmp_path/'marker_snapshots/0001.json').read_text())
    assert metadata['accepted_ids']==[]
    assert metadata['sample_kind']==('decoded' if filtered else 'periodic_no_marker')
    assert not any((tmp_path/'targets.csv').read_text().splitlines()[1:])


@pytest.mark.parametrize('evidence_failure,verify_on_arrival', [
    (None, False), ('snapshot', False), ('preview', False), ('map_tf', False), (None, True),
])
@pytest.mark.parametrize('odom_z', [0.0, -0.8])
def test_ros_pipeline_localizes_confirms_and_exports(tmp_path, monkeypatch, evidence_failure,
                                                     verify_on_arrival, odom_z):
    """Exercise real ROS messages/TF/cv_bridge against synthetic camera+scan."""
    rclpy = pytest.importorskip("rclpy")
    from geometry_msgs.msg import TransformStamped
    from sensor_msgs.msg import CameraInfo, LaserScan
    from builtin_interfaces.msg import Time
    from std_srvs.srv import Trigger
    from std_msgs.msg import String
    from tb4_mission.marker_detector import MarkerDetector
    import csv
    import json
    import math
    from types import SimpleNamespace
    from visualization_msgs.msg import Marker

    monkeypatch.setenv("ROS_DOMAIN_ID", "183")
    rclpy.init(args=['--ros-args', '-p', f'output_dir:={tmp_path}',
                     '-p', f'verify_on_arrival:={str(verify_on_arrival).lower()}'])
    node = None
    try:
        node = MarkerDetector()
        pins = []
        candidates = []
        marker_alerts = []
        monkeypatch.setattr(node.marker_sound, 'submit', marker_alerts.append)
        node.markers_pub = SimpleNamespace(publish=pins.append)
        node.candidates_pub = SimpleNamespace(publish=lambda msg: candidates.append(json.loads(msg.data)['targets']))
        if evidence_failure == 'snapshot':
            def fail_snapshot(*args, **kwargs):
                raise cv2.error('test storage/conversion failure')
            monkeypatch.setattr(node.snapshots, 'submit', fail_snapshot)
        if evidence_failure == 'preview':
            from types import SimpleNamespace
            def fail_preview(message):
                raise ValueError('test image output failure')
            node.image_pub = SimpleNamespace(get_subscription_count=lambda: 1, publish=fail_preview)
        color_conversions = []
        original_conversion = node.bridge.imgmsg_to_cv2
        def convert(message, desired_encoding):
            color_conversions.append(desired_encoding)
            return original_conversion(message, desired_encoding)
        monkeypatch.setattr(node.bridge, 'imgmsg_to_cv2', convert)
        for parent, child, translation, rotation in [
            ("odom", "camera_optical", (.2, .3, .7+odom_z), (-.5, .5, -.5, .5)),
            ("odom", "laser", (0, 0, .2+odom_z), (0, 0, 0, 1)),
            ("odom", "base_link", (0, 0, odom_z), (0, 0, 0, 1)),
            ("map", "odom", (0, 0, -odom_z), (0, 0, 0, 1)),
        ]:
            transform = TransformStamped()
            transform.header.frame_id, transform.child_frame_id = parent, child
            transform.transform.translation.x = float(translation[0])
            transform.transform.translation.y = float(translation[1])
            transform.transform.translation.z = float(translation[2])
            transform.transform.rotation.x = float(rotation[0])
            transform.transform.rotation.y = float(rotation[1])
            transform.transform.rotation.z = float(rotation[2])
            transform.transform.rotation.w = float(rotation[3])
            node.tf.set_transform_static(transform, "test")
        dictionary = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_ARUCO_ORIGINAL)
        if hasattr(cv2.aruco, "generateImageMarker"):
            marker = cv2.aruco.generateImageMarker(dictionary, 817, 140)
        else:
            marker = cv2.aruco.drawMarker(dictionary, 817, 140)
        pixels = np.full((240, 240), 255, dtype=np.uint8)
        pixels[50:190, 50:190] = marker
        info = CameraInfo()
        info.header.frame_id = "camera_optical"
        info.width = info.height = 240
        info.k = [220., 0., 119.5, 0., 220., 119.5, 0., 0., 1.]
        info.d = [0.]*5
        info.distortion_model = "plumb_bob"
        node.on_info(info)
        now = node.get_clock().now().nanoseconds/1e9
        def feed(age, wall_distance, tilt=0.):
            stamp = now-age
            timestamp = Time(sec=int(stamp), nanosec=int((stamp-int(stamp))*1e9))
            scan = LaserScan()
            scan.header.frame_id, scan.header.stamp = "laser", timestamp
            scan.angle_min, scan.angle_increment = -.5, .01
            scan.range_min, scan.range_max = .1, 10.
            scan.ranges = [wall_distance/math.cos(-.5+i*.01-tilt) for i in range(101)]
            node.scans.append(scan)
            image = node.bridge.cv2_to_imgmsg(pixels, encoding="mono8")
            image.header.frame_id, image.header.stamp = "camera_optical", timestamp
            node.on_image(image)
            node.process_image()
        feed(1.4, 3.0)
        first_pin = next(m for m in pins[-1].markers if m.ns == 'candidates')
        assert first_pin.action == Marker.ADD and first_pin.id == 817
        assert first_pin.header.frame_id == 'map' and first_pin.pose.position.x == pytest.approx(3.)
        assert candidates[-1][0]['id'] == 817 and candidates[-1][0]['observations'] == 1
        assert candidates[-1][0]['normal'] == pytest.approx([-1., 0.], abs=.01)
        feed(1.2, 3.0)
        assert node.store.tracks == {}  # Seeing an ID beyond 2 m does not count as approached.
        node.publish()
        assert [t['id'] for t in candidates[-1]] == [817]
        assert candidates[-1][0]['x'] == pytest.approx(3., abs=.01)
        if verify_on_arrival:
            feed(1.06, 1.5)
            assert node.store.tracks == {}
            node.on_state(String(data=json.dumps({'state': 'running', 'marker_verify_id': 817,
                                                   'marker_verify_stamp': now-.92})))
            feed(.98, 1.5)
            feed(.87, 1.5, tilt=math.radians(40))
            assert node.store.tracks == {}  # Pre-arrival and oblique frames cannot confirm.
        assert not marker_alerts
        # Passive mode counts distinct camera frames even 30 ms apart.
        near_frames = (.76, .55, .34) if verify_on_arrival else (.55, .52, .49)
        for age in near_frames[:-1]:
            feed(age, 1.5)
            assert not marker_alerts
        if evidence_failure == 'map_tf':
            from tf2_ros import TransformException
            lookup = node.tf.lookup_transform
            def missing_map(target, *args, **kwargs):
                if target == 'map':
                    raise TransformException('map temporarily unavailable')
                return lookup(target, *args, **kwargs)
            with monkeypatch.context() as patch:
                patch.setattr(node.tf, 'lookup_transform', missing_map)
                feed(near_frames[-1], 1.5)
            node.publish()
            assert not marker_alerts and not node.confirmed_ids and not node.last_mapped_targets
            # TF coming back alone never promotes the skipped detection.
            feed(.4, 1.5)
        else:
            feed(near_frames[-1], 1.5)
        with (tmp_path/"targets.csv").open() as stream:
            targets = list(csv.DictReader(stream))
        assert len(targets) == 1
        assert targets[0]["id"] == "817"
        assert (float(targets[0]["x"]), float(targets[0]["y"])) == pytest.approx((1.5, .3), abs=.01)
        assert 817 in node.confirmed_ids
        pin = next(m for m in pins[-1].markers if m.ns == 'targets')
        label = next(m for m in pins[-1].markers if m.ns == 'target_labels')
        assert pin.type == Marker.SPHERE and pin.header.frame_id == 'map'
        assert pin.id == 817 and (pin.pose.position.x, pin.pose.position.y) == pytest.approx((1.5,.3),abs=.01)
        assert pin.pose.position.z > 0.0 and label.text == 'ID 817'
        assert any(m.ns == 'candidates' and m.action == Marker.DELETE for m in pins[-1].markers)
        if evidence_failure != 'snapshot':
            assert color_conversions.count('bgr8') == 1+int(verify_on_arrival)
        if verify_on_arrival:
            node.verification_snapshots.future.result(timeout=5)
            capture = json.loads((tmp_path/'marker_verifications/0001.json').read_text())
            assert capture['sample_kind'] == 'frontal_verification' and capture['detections'][0]['id'] == 817
            assert capture['incidence_deg'] < 1.
        assert candidates[-1] == []  # Confirmed markers are no longer amber candidates.
        node.event_stream.flush()
        with (tmp_path/'marker_events.csv').open() as stream:
            events = list(csv.DictReader(stream))
        assert any(e['status'] == 'candidate_far' for e in events)
        assert any(e['id'] == '817' and e['status'] == 'confirmed' for e in events)
        assert marker_alerts == [node.play_confirmation_sound]
        feed(.16, 1.5)
        assert 817 in node.confirmed_ids
        assert len(marker_alerts) == 1
        node.on_state(String(data='{"state":"stopping"}'))
        assert not node.tracking_active
        correction = TransformStamped()
        correction.header.frame_id, correction.child_frame_id = "map", "odom"
        correction.transform.rotation.w = 1.0
        correction.transform.translation.x = .4
        correction.transform.translation.z = -odom_z
        node.tf.set_transform_static(correction, "test")
        node.on_state(String(data='{"state":"finished"}'))
        receipt = json.loads((tmp_path/"targets_finalized.json").read_text())
        assert receipt == {"finalized": True, "frame_id": "map", "target_ids": [817], "csv": "targets.csv"}
        with (tmp_path/"targets.csv").open() as stream:
            frozen = list(csv.DictReader(stream))
        assert float(frozen[0]["x"]) == pytest.approx(1.9, abs=.01)
        correction.transform.translation.x = 1.0
        node.tf.set_transform_static(correction, "test")
        node.publish()
        with (tmp_path/"targets.csv").open() as stream:
            assert list(csv.DictReader(stream)) == frozen
        response = node.reset_targets(Trigger.Request(), Trigger.Response())
        assert response.success
        assert (tmp_path/"targets.csv").read_text() == "id,x,y\n"
        assert not (tmp_path/"targets_finalized.json").exists()
        node.on_state(String(data='{"state":"finished"}'))
        assert json.loads((tmp_path/"targets_finalized.json").read_text())["target_ids"] == []
    finally:
        if node is not None:
            node.destroy_node()
        rclpy.shutdown()


def test_delayed_tf_selects_recent_synchronized_frame_and_readiness_expires(tmp_path, monkeypatch):
    rclpy = pytest.importorskip('rclpy')
    from tb4_mission.marker_detector import MarkerDetector
    from sensor_msgs.msg import CameraInfo, LaserScan
    from geometry_msgs.msg import TransformStamped
    from builtin_interfaces.msg import Time
    import time
    rclpy.init(args=['--ros-args','-p',f'output_dir:={tmp_path}'])
    node = None
    try:
        node = MarkerDetector()
        now = node.get_clock().now().nanoseconds*1e-9
        def stamp(age):
            value=now-age
            return Time(sec=int(value),nanosec=int((value-int(value))*1e9))
        info=CameraInfo()
        info.header.frame_id='camera'
        info.width=info.height=240
        info.k=[220.,0.,120.,0.,220.,120.,0.,0.,1.]
        info.distortion_model='plumb_bob'
        info.d=[0.]*5
        node.on_info(info)
        for frame in ['base_link','laser']:
            tf=TransformStamped()
            tf.header.frame_id='odom';tf.child_frame_id=frame;tf.transform.rotation.w=1.
            node.tf.set_transform_static(tf,'test')
        for age in [1.,.5]:
            tf=TransformStamped()
            tf.header.frame_id='odom';tf.child_frame_id='camera';tf.header.stamp=stamp(age)
            tf.transform.rotation.w=1.
            node.tf.set_transform(tf,'test')
        for age in [.8,.2]:
            scan=LaserScan()
            scan.header.frame_id='laser';scan.header.stamp=stamp(age)
            scan.range_min=.1;scan.range_max=10.;scan.angle_increment=.01
            scan.ranges=[2.]*100
            node.on_scan(scan)
            image=node.bridge.cv2_to_imgmsg(np.full((240,240),255,dtype=np.uint8),'mono8')
            image.header.frame_id='camera';image.header.stamp=stamp(age)
            node.on_image(image)
        node.process_image()
        assert node.last_image_stamp == pytest.approx(now-.8, abs=.001)
        successful=node.last_ready
        assert time.monotonic()-successful < 1.
        node.process_image()  # newer frame still has no matching historical TF
        assert node.last_ready == successful  # one late TF does not erase valid health
        assert node.last_image_stamp == pytest.approx(now-.8, abs=.001)
        node.last_ready=time.monotonic()-2.
        node.process_image()
        assert time.monotonic()-node.last_ready > node.p['sensor_max_age_sec']
    finally:
        if node is not None:node.destroy_node()
        rclpy.try_shutdown()


def test_preview_does_no_work_without_viewer_and_is_rate_limited(tmp_path):
    import time
    from types import SimpleNamespace
    rclpy = pytest.importorskip('rclpy')
    from std_msgs.msg import Header
    from tb4_mission.marker_detector import MarkerDetector
    rclpy.init(args=['--ros-args', '-p', f'output_dir:={tmp_path}'])
    node = None
    try:
        node = MarkerDetector()
        published = []
        viewers = [0]
        node.image_pub = SimpleNamespace(get_subscription_count=lambda: viewers[0], publish=published.append)
        pixels = np.full((100, 100), 255, dtype=np.uint8)
        header = Header(frame_id='camera')
        node.publish_preview(pixels, [], header)
        assert published == [] and node.last_preview == -float('inf')
        viewers[0] = 1
        node.publish_preview(pixels, [], header)
        node.publish_preview(pixels, [], header)
        assert len(published) == 1 and published[0].header == header
        node.last_preview = time.monotonic() - .51
        node.publish_preview(pixels, [], header)
        assert len(published) == 1  # The same camera frame must not be published twice.
        header.stamp.nanosec = 1
        node.publish_preview(pixels, [], header)
        assert len(published) == 2

        # At the processing rate, each distinct frame can reach the viewer.
        node.p['visualization_hz'] = node.p['processing_hz']
        pixels = np.full((720, 1280), 255, dtype=np.uint8)
        corners = np.array([[200., 200.], [300., 200.], [300., 300.], [200., 300.]])
        for index in (2, 3):
            node.publish_preview(pixels, [(42, corners)], Header(stamp=type(header.stamp)(nanosec=index)))
        assert len(published) == 4
        assert [(msg.width, msg.height) for msg in published[-2:]] == [(640, 360), (640, 360)]
        assert published[-1].encoding == 'mono8'
    finally:
        if node is not None:
            node.destroy_node()
        rclpy.try_shutdown()


def test_live_rgb_survives_raw_buffer_rollover_and_recovers_capture_time_tf(tmp_path, monkeypatch):
    """60 FPS RGB, 10 Hz LiDAR and camera TF arriving 0.55 s late."""
    import csv
    import math
    from types import SimpleNamespace

    rclpy = pytest.importorskip('rclpy')
    from rclpy.time import Time
    from geometry_msgs.msg import TransformStamped
    from sensor_msgs.msg import CameraInfo, LaserScan
    from tb4_mission.marker_detector import MarkerDetector

    monkeypatch.setenv('ROS_DOMAIN_ID', '183')
    monkeypatch.setenv('ROS_LOCALHOST_ONLY', '1')
    rclpy.init(args=['--ros-args', '-p', f'output_dir:={tmp_path}', '-p', 'processing_hz:=30.0',
                     '-p', 'save_detection_images:=false', '-p', 'play_marker_sound:=false'])
    node = None
    try:
        node = MarkerDetector()
        start = 20_000_000_000
        now = start
        monkeypatch.setattr('tb4_mission.marker_detector.time', SimpleNamespace(monotonic=lambda: now/1e9))
        monkeypatch.setattr(node, 'get_clock', lambda: SimpleNamespace(now=lambda: Time(nanoseconds=now)))
        ready, views = [], []
        node.ready_pub = SimpleNamespace(publish=lambda msg: ready.append(msg.data))
        node.camera_view_pub = SimpleNamespace(get_subscription_count=lambda: 1, publish=views.append)
        info = CameraInfo(width=160, height=160, distortion_model='plumb_bob')
        info.header.frame_id = 'camera'
        info.k = [180., 0., 79.5, 0., 180., 79.5, 0., 0., 1.]
        info.d = [0.]*5
        node.on_info(info)
        for parent, child in [('map', 'odom'), ('odom', 'laser'), ('odom', 'base_link')]:
            tf = TransformStamped()
            tf.header.frame_id, tf.child_frame_id = parent, child
            tf.transform.rotation.w = 1.
            node.tf.set_transform_static(tf, 'test')
        camera = TransformStamped()
        camera.header.frame_id, camera.child_frame_id = 'odom', 'camera'
        rotation = camera.transform.rotation
        rotation.x, rotation.y, rotation.z, rotation.w = -.5, .5, -.5, .5
        camera.transform.translation.z = .5
        plain = np.full((160,160,3), 255, dtype=np.uint8)
        marked = plain.copy()
        generate = getattr(cv2.aruco, 'generateImageMarker', None) or cv2.aruco.drawMarker
        code = generate(cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_ARUCO_ORIGINAL), 817, 100)
        marked[30:130,30:130,:] = code[:,:,None]

        for i in range(85):
            now = start+round(i*1e9/60)
            tf_ns = now-550_000_000
            camera.header.stamp = Time(nanoseconds=tf_ns).to_msg()
            camera.transform.translation.x = (tf_ns-start)/1e9
            node.tf.set_transform(camera, 'test')
            if i % 6 == 0:
                scan = LaserScan()
                scan.header.frame_id = 'laser'
                scan.header.stamp = Time(nanoseconds=now).to_msg()
                scan.angle_min, scan.angle_increment = -.5, .01
                scan.range_min, scan.range_max = .1, 8.
                scan.ranges = [1.4/math.cos(-.5+j*.01) for j in range(101)]
                node.on_scan(scan)
            image = node.bridge.cv2_to_compressed_imgmsg(marked if i < 14 else plain)
            image.header.frame_id = 'camera'
            image.header.stamp = Time(nanoseconds=now).to_msg()
            node.on_compressed_image(image)
            if i % 2 == 0:
                node.process_image()
                node.publish()
            if i == 33:  # All marked RGB frames have left the 20-image buffer.
                assert not node.confirmed_ids and not ready[-1]
                assert len(node.seen_frames[817]) >= 5 and node.pending_frames

        assert node.confirmed_ids == {817} and ready[-1]
        assert node.last_mapped_targets[0]['x'] == pytest.approx(1.4, abs=.03)
        assert views
        for view in views:
            image_ns = Time.from_msg(view.header.stamp).nanoseconds
            assert view.pose.position.x == pytest.approx((image_ns-start)/1e9, abs=.0001)
        # No TF advances: the real-time readiness signal must still expire.
        now += 2_000_000_000
        node.process_image()
        node.publish()
        assert not ready[-1] and not node.pending_frames
        node.flush_events()
        with (tmp_path/'marker_events.csv').open() as stream:
            detections = [row['image_stamp_sec'] for row in csv.DictReader(stream)
                          if row['status'] == 'id_detected']
        assert len(detections) >= 5 and len(detections) == len(set(detections))
    finally:
        if node is not None:
            node.destroy_node()
        rclpy.try_shutdown()


def test_resumed_map_markers_survive_reset_and_missing_tf(tmp_path, monkeypatch):
    import csv
    rclpy = pytest.importorskip('rclpy')
    from std_srvs.srv import Trigger
    from tb4_mission.marker_detector import MarkerDetector

    monkeypatch.setenv('ROS_DOMAIN_ID', '183')
    monkeypatch.setenv('ROS_LOCALHOST_ONLY', '1')
    source = tmp_path/'previous'
    source.mkdir()
    saved = 'id,x,y\n42,-7.720813,1.569884\n'
    (source/'targets.csv').write_text(saved)
    rclpy.init(args=['--ros-args', '-p', f'output_dir:={tmp_path}', '-p', f'resume_boxes:={source}'])
    try:
        node = MarkerDetector()
        try:
            assert node.reset_targets(Trigger.Request(), Trigger.Response()).success
            node.publish(observed_ids=[817])
            assert [t['id'] for t in node.last_mapped_targets] == [42]
            assert not node.confirmed_ids
            with (tmp_path/'targets.csv').open() as stream:
                assert [r['id'] for r in csv.DictReader(stream)] == ['42']
            assert (source/'targets.csv').read_text() == saved
        finally:
            node.destroy_node()
    finally:
        rclpy.try_shutdown()
