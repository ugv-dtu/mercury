#!/usr/bin/env python3
"""Record the robot pose Nav2 is using next to the EKF pose (read-only).

Nav2's costmaps publish their footprint at the pose they looked up from TF. If
footprints keep arriving while that pose stays old, Nav2's pose is frozen. If
they stop arriving, `n` stops growing, which is a probe or topic problem instead.

Usage: pose_probe.py OUT.jsonl
"""
import json
import sys
import time

from geometry_msgs.msg import PolygonStamped
from nav_msgs.msg import Odometry
import rclpy
from rclpy.node import Node


def sec(stamp):
    return stamp.sec + stamp.nanosec * 1e-9


class PoseProbe(Node):

    def __init__(self, path):
        super().__init__('pose_probe')
        self.out = open(path, 'w', buffering=1)
        self.ekf = None
        self.fp = {}
        self.create_subscription(Odometry, '/odometry/filtered', self.on_ekf, 10)
        for name in ('local', 'global'):
            self.create_subscription(
                PolygonStamped, f'/{name}_costmap/published_footprint',
                lambda m, k=name: self.on_fp(k, m), 10)
        self.create_timer(0.2, self.tick)

    def on_ekf(self, m):
        p = m.pose.pose.position
        self.ekf = [round(sec(m.header.stamp), 3), round(p.x, 3), round(p.y, 3)]

    def on_fp(self, name, m):
        pts = m.polygon.points
        n = self.fp.get(name, [0, 0, 0, 0])[3] + 1
        self.fp[name] = [round(sec(m.header.stamp), 3),
                         round(sum(p.x for p in pts) / len(pts), 3),
                         round(sum(p.y for p in pts) / len(pts), 3), n]

    def tick(self):
        self.out.write(json.dumps({'wall': round(time.time(), 2), 'ekf': self.ekf, **self.fp}) + '\n')


rclpy.init()
try:
    rclpy.spin(PoseProbe(sys.argv[1]))
except KeyboardInterrupt:
    pass
