"""Atomic export of ROS-independent map data in Nav2 map_server format."""

import json
import math
import os
from pathlib import Path
import tempfile


def load_map_yaml(path):
    """Read a Nav2 trinary map in ROS cell order (lowest map y first)."""
    import numpy as np
    import yaml
    from PIL import Image
    from .frontier import GridMap

    path = Path(path)
    meta = yaml.safe_load(path.read_text())
    if meta.get('mode', 'trinary') != 'trinary':
        raise ValueError('Only trinary occupancy maps are supported')
    with Image.open(path.parent / meta['image']) as image:
        pixels = np.asarray(image.convert('L'))[::-1] / 255.
    probability = pixels if int(meta.get('negate', 0)) else 1.-pixels
    data = np.where(probability > meta['occupied_thresh'], 100,
                    np.where(probability < meta['free_thresh'], 0, -1)).astype(np.int8)
    height, width = data.shape
    return GridMap(width, height, float(meta['resolution']), *meta['origin'], data.ravel())


def atomic_write(path, payload):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(dir=path.parent, prefix='.' + path.name,
                                         delete=False) as stream:
            temporary = stream.name
            stream.write(payload.encode('utf-8') if isinstance(payload, str) else payload)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
    finally:
        if temporary is not None and os.path.exists(temporary):
            os.unlink(temporary)


def write_json(path, data):
    atomic_write(path, json.dumps(data, ensure_ascii=False, indent=2,
                                 allow_nan=False) + '\n')


def save_map(grid, output_dir, name='map'):
    """Save a trinary PGM and YAML preserving grid origin and vertical ordering."""
    if not name or Path(name).name != name:
        raise ValueError('Map name must be a filename without directories')
    output_dir = Path(output_dir)
    pixels = bytearray()
    for row in range(grid.height - 1, -1, -1):
        for value in grid.data[row * grid.width:(row + 1) * grid.width]:
            pixels.append(254 if 0 <= value <= 25 else 0 if value >= 65 else 205)
    header = f'P5\n# TurtleBot4 OSP mission\n{grid.width} {grid.height}\n255\n'.encode('ascii')
    image_path = output_dir / (name + '.pgm')
    yaml_path = output_dir / (name + '.yaml')
    atomic_write(image_path, header + pixels)
    metadata = (f'image: {json.dumps(image_path.name)}\nmode: trinary\n'
                f'resolution: {grid.resolution:.12g}\n'
                f'origin: [{grid.origin_x:.12g}, {grid.origin_y:.12g}, '
                f'{grid.origin_yaw:.12g}]\nnegate: 0\n'
                # The saved gray 205 must reload as unknown, not as free.
                'occupied_thresh: 0.65\nfree_thresh: 0.196\n')
    atomic_write(yaml_path, metadata)
    return image_path, yaml_path


def save_wall_coverage_map(grid, path, layers, *, title='Wall camera coverage'):
    """Render the saved occupancy map with wall coverage and a small legend."""
    import cv2
    import numpy as np

    cells = np.asarray(grid.data, dtype=np.int16).reshape(grid.height, grid.width)[::-1]
    values = np.where(cells >= 65, 0, np.where((cells >= 0) & (cells <= 25), 250, 219))
    scale = max(1, min(4, 1600//max(grid.width, grid.height)))
    image = cv2.cvtColor(values.astype(np.uint8), cv2.COLOR_GRAY2BGR)
    image = cv2.resize(image, None, fx=scale, fy=scale, interpolation=cv2.INTER_NEAREST)
    c, s = math.cos(grid.origin_yaw), math.sin(grid.origin_yaw)
    pixels_per_m = scale/grid.resolution

    def pixel(position):
        dx, dy = position[0]-grid.origin_x, position[1]-grid.origin_y
        return (round((c*dx+s*dy)*pixels_per_m-.5),
                round(image.shape[0]-(c*dy-s*dx)*pixels_per_m-.5))

    legend_colors = {}
    for state, rgb, segments in layers:
        color = rgb[::-1]
        legend_colors[state] = color
        if state == 'unseen':
            continue
        for start, end in segments:
            cv2.line(image, pixel(start), pixel(end), color, max(2, scale), cv2.LINE_AA)

    width = max(390, image.shape[1])
    output = np.full((image.shape[0]+60, width, 3), 250, dtype=np.uint8)
    left = (width-image.shape[1])//2
    output[60:, left:left+image.shape[1]] = image
    font = cv2.FONT_HERSHEY_SIMPLEX
    cv2.putText(output, title, (12, 22), font, .57, (35, 35, 35), 1, cv2.LINE_AA)
    for x, state, label in ((12, 'observed', 'Observed'), (136, 'partial', 'Partial view'), (270, 'unseen', 'Unseen')):
        cv2.line(output, (x, 42), (x+17, 42), legend_colors[state], 4, cv2.LINE_AA)
        cv2.putText(output, label, (x+24, 47), font, .49, (35, 35, 35), 1, cv2.LINE_AA)
    encoded, payload = cv2.imencode('.png', output)
    if not encoded:
        raise OSError('Could not encode wall coverage PNG')
    atomic_write(path, payload.tobytes())
