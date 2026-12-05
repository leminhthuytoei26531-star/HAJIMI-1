"""Locate a nearby ball in camera coordinates, including a clipped outline."""
from __future__ import annotations

import cv2
import numpy as np

from app.camera import BALL_R


def _sphere_positions(hsv, K, dist):
    height, width = hsv.shape[:2]
    kernel = np.ones((5, 5), np.uint8)
    for saturation, light in ((80, 65), (95, 60), (115, 60), (135, 70), (80, 95)):
        mask = cv2.inRange(hsv, (14, saturation, light), (37, 255, 255))
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
        contours = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)[0]
        for contour in contours:
            area = cv2.contourArea(contour)
            perimeter = cv2.arcLength(contour, True)
            if area < 900 or not perimeter or 4 * np.pi * area / perimeter**2 < .62:
                continue

            pixels = contour.reshape(-1, 2)
            x, y = pixels.T
            pixels = pixels[(x > 3) & (x < width - 4) & (y > 3) & (y < height - 4)]
            if len(pixels) < 80:
                continue
            points = cv2.undistortPoints(pixels.astype(float).reshape(-1, 1, 2), K, dist).reshape(-1, 2)
            rays = np.column_stack((points, np.ones(len(points))))
            rays /= np.linalg.norm(rays, axis=1, keepdims=True)

            # A sphere's silhouette rays form a cone. Ignore the frame border
            # and require enough of the remaining arc to recover its distance.
            center = rays.mean(axis=0)
            axes = np.linalg.svd(rays - center, full_matrices=False)[2]
            direction = axes[-1]
            direction *= np.sign(direction @ center)
            arc = np.sort(np.arctan2(rays @ axes[0], rays @ axes[1]))
            if np.diff(np.r_[arc, arc[0] + 2 * np.pi]).max() > np.deg2rad(125):
                continue
            angles = np.arccos(np.clip(rays @ direction, -1, 1))
            half_angle = float(np.median(angles))
            if half_angle <= 0:
                continue
            residual = float(np.sqrt(np.mean((angles - half_angle)**2)) / half_angle)
            if residual < .085:
                yield direction * (BALL_R / np.sin(half_angle)), residual


def ball_in_camera(cam, K, dist, expected):
    """Return a position only when two frames agree on the expected ball."""
    observations = []
    for attempt in range(4):
        image = cam.picture(skip=1 if attempt == 0 else 0)
        hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
        candidates = [item for item in _sphere_positions(hsv, K, dist)
                      if np.linalg.norm(item[0] - expected) < 19]
        if not candidates:
            continue
        point, _ = min(candidates, key=lambda item: item[1])
        observations.append(point)
        matching = [previous for previous in observations if np.linalg.norm(point - previous) <= 5]
        if len(matching) >= 2:
            return np.mean(matching, axis=0)
    return None


def held_signature(cam):
    """Measure a nearby yellow patch even when the closed jaws hide part of it."""
    signatures = []
    for attempt in range(3):
        try:
            image = cam.picture(skip=1 if attempt == 0 else 0)
        except SystemExit:
            return None
        hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
        mask = cv2.inRange(hsv, (14, 110, 65), (37, 255, 255))
        contours = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0]
        if not contours:
            continue
        moments = cv2.moments(max(contours, key=cv2.contourArea))
        area = moments["m00"]
        if 3000 < area < image.shape[0] * image.shape[1] * .75:
            signatures.append([moments["m10"] / area, moments["m01"] / area, area])
    return np.median(signatures, axis=0) if len(signatures) >= 2 else None
