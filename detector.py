
import cv2
import numpy as np

from config import (
    HOUGH_DP,
    HOUGH_MIN_DISTANCE,
    HOUGH_PARAM1,
    HOUGH_PARAM2,
    HOUGH_MIN_RADIUS,
    HOUGH_MAX_RADIUS,
    APPLE_HUE_MIN,
    APPLE_HUE_MAX,
    ORANGE_HUE_MIN,
    ORANGE_HUE_MAX,
    MIN_SATURATION,
    SAMPLE_RADIUS_RATIO
)


class FruitDetector:

    def detect(self, image):

        gray = cv2.cvtColor(
            image,
            cv2.COLOR_BGR2GRAY
        )

        blurred = cv2.medianBlur(gray, 5)

        circles = cv2.HoughCircles(
            blurred,
            cv2.HOUGH_GRADIENT,
            dp=HOUGH_DP,
            minDist=HOUGH_MIN_DISTANCE,
            param1=HOUGH_PARAM1,
            param2=HOUGH_PARAM2,
            minRadius=HOUGH_MIN_RADIUS,
            maxRadius=HOUGH_MAX_RADIUS
        )

        results = []

        if circles is None:
            return results

        hsv = cv2.cvtColor(
            image,
            cv2.COLOR_BGR2HSV
        )

        height, width = image.shape[:2]

        for circle in np.round(circles[0]).astype(int):

            x, y, radius = circle

            # Ignore circles near image boundaries
            if (
                x - radius < 0 or
                y - radius < 0 or
                x + radius >= width or
                y + radius >= height
            ):
                continue

            # Sample the inner part of the fruit
            sample_radius = int(
                radius * SAMPLE_RADIUS_RATIO
            )

            yy, xx = np.ogrid[:height, :width]

            sample_mask = (
                (xx - x) ** 2 +
                (yy - y) ** 2
            ) < sample_radius ** 2

            pixels = hsv[sample_mask]

            if len(pixels) == 0:
                continue

            hue = float(np.median(pixels[:, 0]))
            saturation = float(np.median(pixels[:, 1]))

            if saturation < MIN_SATURATION:
                continue

            if APPLE_HUE_MIN <= hue <= APPLE_HUE_MAX:

                label = "APPLE"

            elif ORANGE_HUE_MIN <= hue <= ORANGE_HUE_MAX:

                label = "ORANGE"

            else:
                continue

            results.append({
                "center": (int(x), int(y)),
                "radius": int(radius),
                "label": label,
                "hue": hue
            })

        return results
