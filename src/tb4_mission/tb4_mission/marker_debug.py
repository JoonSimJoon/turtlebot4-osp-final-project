"""Bounded background image evidence for diagnosing marker ID errors."""
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import time

import cv2
import numpy as np


class MarkerSnapshots:
    def __init__(self, output_dir, limit=60, interval=5.0, empty_limit=40, empty_interval=15.0,
                 directory='marker_snapshots'):
        self.directory = Path(output_dir) / directory
        self.limit, self.interval = limit, interval
        self.count = 0
        self.detected_count = self.empty_count = 0
        self.empty_limit, self.empty_interval = empty_limit, empty_interval
        self.last_saved = {}
        self.future = None
        self.pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix='marker-evidence')

    def can_submit(self, detections, *, allow_empty=False):
        ids = tuple(sorted({int(i) for i, _ in detections}))
        now = time.monotonic()
        return not ((not ids and not allow_empty) or
                (self.detected_count >= self.limit if ids else self.empty_count >= self.empty_limit) or
                (self.future is not None and not self.future.done()) or
                now-self.last_saved.get(ids, -float('inf')) < (self.interval if ids else self.empty_interval))

    def submit(self, raw, detections, metadata, *, allow_empty=False):
        if not self.can_submit(detections, allow_empty=allow_empty):
            return False
        # Surface write failures to the ROS caller rather than silently losing evidence.
        if self.future is not None:
            self.future.result()
        self.count += 1
        ids = tuple(sorted({int(i) for i, _ in detections}))
        if ids:
            self.detected_count += 1
        else:
            self.empty_count += 1
        self.last_saved[ids] = time.monotonic()
        copied = [(int(i), np.asarray(c).copy()) for i, c in detections]
        self.future = self.pool.submit(self._write, self.count, raw.copy(), copied, dict(metadata))
        return True

    def _write(self, number, raw, detections, metadata):
        self.directory.mkdir(parents=True, exist_ok=True)
        stem = f'{number:04d}'
        annotated = (cv2.cvtColor(raw, cv2.COLOR_GRAY2BGR) if raw.ndim == 2 else raw.copy())
        corners = [c.astype(np.float32).reshape(1, 4, 2) for _, c in detections]
        ids = np.asarray([i for i, _ in detections], dtype=np.int32).reshape(-1, 1)
        if detections:
            cv2.aruco.drawDetectedMarkers(annotated, corners, ids)
            for record in metadata.get('filter_diagnostics', {}).get('decoded', []):
                if record.get('rejection'):
                    point = tuple(int(v) for v in record['corners'][0])
                    cv2.putText(annotated, 'rejected: '+record['rejection'], point,
                                cv2.FONT_HERSHEY_SIMPLEX, .35, (0,0,255), 1)
        for suffix, pixels in [('raw', raw), ('annotated', annotated)]:
            if not cv2.imwrite(str(self.directory / f'{stem}-{suffix}.png'), pixels):
                raise OSError('Unable to write marker snapshot')
        metadata.update(dictionary='DICT_ARUCO_ORIGINAL', image_width=raw.shape[1],
                        image_height=raw.shape[0],
                        detections=[{'id': i, 'corners': c.tolist()} for i, c in detections])
        (self.directory / f'{stem}.json').write_text(json.dumps(metadata, allow_nan=False, indent=2))

    def close(self):
        self.pool.shutdown(wait=True)
        if self.future is not None:
            self.future.result()
