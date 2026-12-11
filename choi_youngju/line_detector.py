
import cv2
import numpy as np


def detect_lines(blur, result):

    line_edges = cv2.Canny(blur, 100, 200)

    lines = cv2.HoughLinesP(
        line_edges,
        rho=1,
        theta=np.pi / 180,
        threshold=60,
        minLineLength=220,
        maxLineGap=60
    )

    line_candidates = []

    if lines is not None:
        for line in lines:
            x1, y1, x2, y2 = line.flatten()

            length = np.hypot(x2 - x1, y2 - y1)

            angle = np.degrees(
                np.arctan2(y2 - y1, x2 - x1)
            ) % 180

            if 68 <= angle <= 78:
                line_candidates.append(
                    (length, x1, y1, x2, y2)
                )

    line_count = 0

    if line_candidates:
        _, x1, y1, x2, y2 = max(
            line_candidates,
            key=lambda item: item[0]
        )

        cv2.line(
            result, (x1, y1), (x2, y2),
            (0, 0, 255), 4
        )

        line_count = 1

    return line_count
