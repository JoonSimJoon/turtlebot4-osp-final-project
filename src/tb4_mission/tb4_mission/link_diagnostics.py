"""Sample the laptop's route to the robot without blocking ROS callbacks."""
import csv
import ipaddress
import json
import os
from pathlib import Path
import re
import subprocess
import threading
import time


def _run(args, timeout):
    try:
        return subprocess.run(args, capture_output=True, text=True, timeout=timeout,
                              env={**os.environ, 'LC_ALL': 'C'})
    except (OSError, subprocess.TimeoutExpired):
        return None


def _read(path):
    try:
        return Path(path).read_text().strip()
    except OSError:
        return ''


def _sample(ip):
    row = {'unix_sec': time.time(), 'monotonic_sec': time.monotonic(), 'robot_ip': ip}
    load = _read('/proc/loadavg').split()
    if load:
        row['load_1m'] = load[0]
    pressure = re.search(r'^some .*total=(\d+)', _read('/proc/pressure/cpu'), re.MULTILINE)
    if pressure:
        row['cpu_pressure_total_us'] = pressure[1]
    route = _run(['ip', '-j', 'route', 'get', ip], .4)
    if route and route.returncode == 0:
        routes = json.loads(route.stdout)
        interface = routes[0].get('dev') if routes else None
        if interface:
            row['interface'] = interface
            device = Path('/sys/class/net') / interface
            row['operstate'] = _read(device/'operstate')
            for field in ('rx_dropped', 'rx_errors', 'tx_dropped', 'tx_errors', 'rx_bytes', 'tx_bytes'):
                row[field] = _read(device/'statistics'/field)
            for line in _read('/proc/net/wireless').splitlines():
                name, _, metrics = line.partition(':')
                fields = metrics.split()
                if name.strip() == interface and len(fields) >= 3:
                    row['wifi_level'] = fields[2].rstrip('.')
    ping = _run(['ping', '-n', '-c', '1', '-W', '0.6', ip], .85)
    row['ping_status'] = 'probe_unavailable'
    if ping is not None:
        row['ping_status'] = {0: 'reply', 1: 'no_reply'}.get(ping.returncode, 'probe_error')
        match = re.search(r'time[=<]([\d.]+) ms', ping.stdout)
        if match:
            row['rtt_ms'] = match[1]
    return row


class LinkRecorder:
    def __init__(self, directory, address):
        self.address = str(ipaddress.ip_address(address))
        self.path = directory/'robot_link.csv'
        self.stop = threading.Event()
        self.thread = threading.Thread(target=self.record, name='robot-link-recorder', daemon=True)
        self.thread.start()

    def record(self):
        fields = ('unix_sec', 'monotonic_sec', 'robot_ip', 'interface', 'operstate', 'wifi_level',
                  'rx_dropped', 'rx_errors', 'tx_dropped', 'tx_errors', 'rx_bytes', 'tx_bytes',
                  'load_1m', 'cpu_pressure_total_us', 'ping_status', 'rtt_ms')
        with self.path.open('w', newline='') as stream:
            writer = csv.DictWriter(stream, fieldnames=fields)
            writer.writeheader()
            while not self.stop.is_set():
                start = time.monotonic()
                writer.writerow(_sample(self.address))
                stream.flush()
                self.stop.wait(max(0., 1.-(time.monotonic()-start)))

    def close(self):
        self.stop.set()
        self.thread.join()
