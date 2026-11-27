"""Use ROS launch itself to verify vendor activation never starts exploration."""
import importlib.util
from pathlib import Path

import pytest

pytest.importorskip('yaml')
pytest.importorskip('launch_ros')
from launch import LaunchDescription, LaunchService
from launch.actions import DeclareLaunchArgument, OpaqueFunction
from launch.substitutions import LaunchConfiguration

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location('mission_launch', ROOT / 'src/tb4_mission/launch/mission.launch.py')
mission_launch = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mission_launch)


@pytest.mark.parametrize('name', ['slam.launch.py', 'nav2.launch.py', 'localization.launch.py'])
def test_vendor_autostart_is_true_and_parent_mission_stays_false(tmp_path, name):
    (tmp_path / 'launch').mkdir()
    receipt = tmp_path / 'vendor_autostart.txt'
    (tmp_path / 'launch' / name).write_text('''
from pathlib import Path
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, OpaqueFunction
from launch.substitutions import LaunchConfiguration

def record(context):
    Path(%r).write_text(LaunchConfiguration('autostart').perform(context))
    return []

def generate_launch_description():
    return LaunchDescription([
        DeclareLaunchArgument('autostart', default_value='false'),
        OpaqueFunction(function=record),
    ])
''' % str(receipt))
    parent_values = []
    def record_parent(context):
        parent_values.append(LaunchConfiguration('autostart').perform(context))
        return []
    service = LaunchService(argv=[])
    service.include_launch_description(LaunchDescription([
        DeclareLaunchArgument('autostart', default_value='false'),
        mission_launch.include_vendor(tmp_path, name, {}),
        OpaqueFunction(function=record_parent),
    ]))
    assert service.run() == 0
    assert receipt.read_text() == 'true'
    assert parent_values == ['false']


def test_mapping_launch_writes_profile_without_starting_ros_processes(tmp_path, monkeypatch):
    import math
    import yaml
    from launch import LaunchContext
    from launch.utilities import perform_substitutions
    monkeypatch.setenv('ROS_DISTRO', 'jazzy')
    installed_share = mission_launch.get_package_share_directory
    monkeypatch.setattr(mission_launch, 'get_package_share_directory',
                        lambda name: str(ROOT/'src/tb4_mission') if name == 'tb4_mission'
                        else installed_share(name))
    context = LaunchContext()
    description = mission_launch.generate_launch_description()
    for action in description.entities:
        if isinstance(action, DeclareLaunchArgument):
            context.launch_configurations[action.name] = perform_substitutions(context, action.default_value)
    context.launch_configurations.update(mode='explore', mapping_only='true',
                                         rviz='false', output_dir=str(tmp_path))
    # Construct launch actions only; no LaunchService.run(), sensors or robot.
    actions = mission_launch.launch_setup(context)
    assert actions
    nav = yaml.safe_load((tmp_path/'config/nav2.yaml').read_text())
    controller = nav['controller_server']['ros__parameters']
    assert controller['general_goal_checker']['yaw_goal_tolerance'] == math.pi
    assert not controller['FollowPath']['GoalAngleCritic']['enabled']
    assert not nav['planner_server']['ros__parameters']['GridBased']['allow_unknown']

    # Use the actual installed vendor tree; preserve all recovery/control nodes.
    import xml.etree.ElementTree as ET
    tree_path = Path(nav['bt_navigator']['ros__parameters']['default_nav_to_pose_bt_xml'])
    assert tree_path == tmp_path/'config/navigation.xml'
    actual = ET.parse(tree_path).getroot()
    original = ET.parse(tmp_path/'config/navigation-original.xml').getroot()
    assert float(actual.find('.//RateController').get('hz')) == pytest.approx(1./3.)
    actual.find('.//RateController').set('hz', original.find('.//RateController').get('hz'))
    assert ET.tostring(actual) == ET.tostring(original)
    assert controller['controller_frequency'] == 20.0
    assert nav['collision_monitor']['ros__parameters']['FootprintApproach']['enabled']
