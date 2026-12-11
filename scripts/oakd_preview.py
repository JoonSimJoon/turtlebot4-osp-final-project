#!/usr/bin/env python3
"""Prepare and verify the configured OAK-D preview before starting a mission."""
import math
import os
import re
import sys
import time

import cv2
import rclpy
from cv_bridge import CvBridge, CvBridgeError
from rcl_interfaces.srv import GetParameters, SetParametersAtomically
from rclpy.parameter import Parameter, parameter_value_to_python
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import CameraInfo, CompressedImage, Image
from std_srvs.srv import Trigger


PREVIEW = '/oakd/rgb/preview/image_raw'
PREVIEW_INFO = '/oakd/rgb/preview/camera_info'
SIZE_PARAMS = ('rgb.i_preview_width', 'rgb.i_preview_height')
FPS_PARAM = 'rgb.i_fps'
JPEG_QUALITY_PARAM = 'oakd.rgb.preview.image_raw.compressed.jpeg_quality'
SENSOR_PROFILES = {
    'standard': {
        'rgb.i_resolution': '1080P',
        'rgb.i_isp_num': 2,
        'rgb.i_isp_den': 3,
        'rgb.i_width': 1280,
        'rgb.i_height': 720,
    },
    # 12MP (4056x3040) at half ISP scale. Keep a 4:3 video window inside
    # 2028x1520 with a width aligned to 32 pixels for the OAK-D pipeline.
    'wide': {
        'rgb.i_resolution': '12MP',
        'rgb.i_isp_num': 1,
        'rgb.i_isp_den': 2,
        'rgb.i_width': 2016,
        'rgb.i_height': 1512,
    },
}


def prepare(node, image_topic, size, fps=None, jpeg_quality=None, sensor_profile=''):
    bridge = CvBridge()
    image = None
    calibration = None
    compressed = image_topic.endswith('/compressed')

    def record_image(message):
        nonlocal image
        if compressed:
            try:
                height, width = bridge.compressed_imgmsg_to_cv2(message, 'mono8').shape
            except (CvBridgeError, cv2.error, ValueError):
                return
        else:
            width, height = message.width, message.height
        image = width, height, message.header.frame_id

    def record_calibration(message):
        nonlocal calibration
        if min(message.k[0], message.k[4]) > 0 and all(map(math.isfinite, (*message.k, *message.d))):
            calibration = message.width, message.height, message.header.frame_id

    node.create_subscription(CompressedImage if compressed else Image, image_topic,
                             record_image, qos_profile_sensor_data)
    node.create_subscription(CameraInfo, PREVIEW_INFO, record_calibration, qos_profile_sensor_data)

    def call(service_type, name, request, timeout=5.0):
        client = node.create_client(service_type, '/oakd/' + name)
        try:
            if not client.wait_for_service(timeout_sec=4.0):
                raise RuntimeError(f'/oakd/{name} 서비스를 찾을 수 없습니다.')
            result = client.call_async(request)
            rclpy.spin_until_future_complete(node, result, timeout_sec=timeout)
            if not result.done() or result.result() is None:
                raise RuntimeError(f'/oakd/{name} 응답이 없습니다.')
            return result.result()
        finally:
            node.destroy_client(client)

    def settings(names):
        result = call(GetParameters, 'get_parameters', GetParameters.Request(names=list(names)))
        return tuple(map(parameter_value_to_python, result.values))

    def set_profile(values):
        parameters = [Parameter(name, value=value).to_parameter_msg()
                      for name, value in values.items()]
        result = call(SetParametersAtomically, 'set_parameters_atomically',
                      SetParametersAtomically.Request(parameters=parameters)).result
        if not result.successful:
            raise RuntimeError(f'OAK-D 프리뷰 설정 실패 ({result.reason})')
        if settings(values) != tuple(values.values()):
            raise RuntimeError('OAK-D에 적용된 프리뷰 설정이 요청한 값과 다릅니다.')

    def apply_jpeg_quality():
        # The compressed publisher exposes this parameter once it is running.
        if jpeg_quality is not None and settings((JPEG_QUALITY_PARAM,)) != (jpeg_quality,):
            set_profile({JPEG_QUALITY_PARAM: jpeg_quality})

    def trigger(name):
        result = call(Trigger, name, Trigger.Request(), timeout=12.0)
        if not result.success:
            raise RuntimeError(f'/oakd/{name} 실패 ({result.message})')

    def wait_for_video(dimensions, seconds):
        deadline = time.monotonic() + seconds
        while time.monotonic() < deadline:
            rclpy.spin_once(node, timeout_sec=0.1)
            if image and image[:2] == dimensions and image[2] and image == calibration:
                return True
        return False

    def has_publishers():
        return bool(node.count_publishers(image_topic) or node.count_publishers(PREVIEW_INFO))

    desired = dict(zip(SIZE_PARAMS, size))
    if fps is not None:
        desired[FPS_PARAM] = fps
    if sensor_profile:
        desired.update(SENSOR_PROFILES[sensor_profile])
        desired['rgb.i_set_isp_scale'] = True
        desired['rgb.i_keep_preview_aspect_ratio'] = True
    *current, enabled = settings((*desired, 'rgb.i_enable_preview'))
    prior = dict(zip(desired, current))
    width, height = (prior[name] for name in SIZE_PARAMS)
    if enabled is not True or type(width) is not int or type(height) is not int or min(width, height) <= 0:
        raise RuntimeError('로봇의 OAK-D RGB 프리뷰 설정을 확인하세요.')
    if fps is not None and not isinstance(prior[FPS_PARAM], float):
        raise RuntimeError('로봇의 OAK-D 프리뷰 FPS 설정을 읽지 못했습니다.')
    if any(type(prior[name]) is not type(value) for name, value in desired.items()):
        raise RuntimeError('로봇에서 요청한 OAK-D 센서 설정을 읽지 못했습니다.')
    if prior == desired and wait_for_video(size, 3.0):
        apply_jpeg_quality()
        return

    active = {'explorer', 'marker_detector', 'controller_server', 'bt_navigator'}
    if any(name in active for name in node.get_node_names()):
        raise RuntimeError('카메라를 재설정하려면 실행 중인 탐색 또는 마커 세션을 먼저 종료하세요.')

    if has_publishers():
        trigger('stop_camera')
    try:
        if prior != desired:
            set_profile(desired)
        image = calibration = None
        trigger('start_camera')
        if not wait_for_video(size, 15.0):
            raise RuntimeError(f'{size[0]}×{size[1]} 영상과 대응하는 CameraInfo를 받지 못했습니다.')
        apply_jpeg_quality()
    except RuntimeError:
        if prior != desired:
            try:
                if has_publishers():
                    trigger('stop_camera')
                set_profile(prior)
                trigger('start_camera')
            except RuntimeError as recovery_error:
                print(f'이전 카메라 설정 복구 실패 ({recovery_error})', file=sys.stderr)
        raise


def main():
    configured = os.getenv('OAKD_PREVIEW_SIZE', '')
    match = re.fullmatch(r'([1-9][0-9]*)x([1-9][0-9]*)', configured)
    image_topic = '/' + os.getenv('IMAGE_TOPIC', PREVIEW).lstrip('/')
    info_topic = '/' + os.getenv('CAMERA_INFO_TOPIC', PREVIEW_INFO).lstrip('/')
    if not match or image_topic not in (PREVIEW, PREVIEW + '/compressed') or info_topic != PREVIEW_INFO:
        print('OAKD_PREVIEW_SIZE에는 WIDTHxHEIGHT 형식과 OAK-D 프리뷰 영상/보정 토픽이 필요합니다.',
              file=sys.stderr)
        return 1
    size = tuple(map(int, match.groups()))
    fps_config = os.getenv('OAKD_PREVIEW_FPS', '')
    try:
        fps = float(fps_config) if fps_config else None
    except ValueError:
        fps = math.nan
    if fps is not None and (not math.isfinite(fps) or fps <= 0):
        print('OAKD_PREVIEW_FPS에는 양수 FPS가 필요합니다.', file=sys.stderr)
        return 1
    sensor_profile = os.getenv('OAKD_SENSOR_PROFILE', '')
    if sensor_profile and sensor_profile not in SENSOR_PROFILES:
        print('OAKD_SENSOR_PROFILE에는 standard 또는 wide를 지정하세요.', file=sys.stderr)
        return 1
    if sensor_profile == 'wide':
        fps = 30. if fps is None else fps
        if size[0]*3 != size[1]*4 or fps > 30.:
            print('OAK-D wide 모드는 4:3 프리뷰와 최대 30 FPS를 사용합니다.', file=sys.stderr)
            return 1
    quality_config = os.getenv('OAKD_PREVIEW_JPEG_QUALITY', '')
    jpeg_quality = None
    if quality_config:
        if (not re.fullmatch(r'[1-9][0-9]{0,2}', quality_config) or int(quality_config) > 100
                or not image_topic.endswith('/compressed')):
            print('OAKD_PREVIEW_JPEG_QUALITY에는 압축 영상 토픽과 1–100 사이의 정수가 필요합니다.',
                  file=sys.stderr)
            return 1
        jpeg_quality = int(quality_config)
    rclpy.init()
    node = rclpy.create_node('tb4_oakd_preview_setup')
    try:
        prepare(node, image_topic, size, fps, jpeg_quality, sensor_profile)
        profile = f'{size[0]}×{size[1]}' + (f', 드라이버 {fps:g} fps' if fps is not None else '')
        if sensor_profile:
            profile += f', {sensor_profile} 센서 모드'
        print(f'OAK-D 영상과 CameraInfo 수신 확인 ({profile})')
        return 0
    except RuntimeError as error:
        print(f'OAK-D 준비 실패 ({error})', file=sys.stderr)
        return 1
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    sys.exit(main())
