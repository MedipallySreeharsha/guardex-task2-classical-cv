
import cv2
import os

from config import INPUT_IMAGE, OUTPUT_IMAGE
from detector import FruitDetector


def rectangles_overlap(rect1, rect2):

    x1, y1, w1, h1 = rect1
    x2, y2, w2, h2 = rect2

    return not (
        x1 + w1 <= x2 or
        x2 + w2 <= x1 or
        y1 + h1 <= y2 or
        y2 + h2 <= y1
    )


def draw_label(
    image,
    text,
    center_x,
    center_y,
    radius,
    color,
    occupied_labels
):

    height, width = image.shape[:2]

    font = cv2.FONT_HERSHEY_SIMPLEX
    font_scale = 0.65
    thickness = 2
    padding = 6

    (text_width, text_height), baseline = cv2.getTextSize(
        text,
        font,
        font_scale,
        thickness
    )

    label_width = text_width + padding * 2
    label_height = text_height + baseline + padding * 2

    gap = 8

    # Candidate label positions
    candidates = [
        (
            center_x - label_width // 2,
            center_y - radius - label_height - gap
        ),
        (
            center_x - label_width // 2,
            center_y + radius + gap
        ),
        (
            center_x - radius - label_width - gap,
            center_y - label_height // 2
        ),
        (
            center_x + radius + gap,
            center_y - label_height // 2
        )
    ]

    selected = None

    for label_x, label_y in candidates:

        label_x = max(5, min(label_x, width - label_width - 5))
        label_y = max(5, min(label_y, height - label_height - 5))

        candidate_rect = (
            label_x,
            label_y,
            label_width,
            label_height
        )

        # Avoid dashboard
        dashboard_rect = (15, 15, 285, 100)

        if rectangles_overlap(candidate_rect, dashboard_rect):
            continue

        # Avoid other labels
        collision = any(
            rectangles_overlap(candidate_rect, existing)
            for existing in occupied_labels
        )

        if not collision:

            selected = (label_x, label_y)
            occupied_labels.append(candidate_rect)
            break

    # Fallback if all positions are occupied
    if selected is None:

        label_x = max(
            5,
            min(center_x - label_width // 2, width - label_width - 5)
        )

        label_y = max(
            5,
            min(center_y - label_height // 2, height - label_height - 5)
        )

        selected = (label_x, label_y)

        occupied_labels.append(
            (label_x, label_y, label_width, label_height)
        )

    label_x, label_y = selected

    # Background
    cv2.rectangle(
        image,
        (label_x, label_y),
        (label_x + label_width, label_y + label_height),
        (25, 25, 25),
        -1
    )

    # Border
    cv2.rectangle(
        image,
        (label_x, label_y),
        (label_x + label_width, label_y + label_height),
        color,
        2
    )

    # Text
    cv2.putText(
        image,
        text,
        (label_x + padding, label_y + text_height + padding),
        font,
        font_scale,
        color,
        thickness,
        cv2.LINE_AA
    )


def main():

    os.makedirs("output", exist_ok=True)

    image = cv2.imread(INPUT_IMAGE)

    if image is None:
        print("Error: Could not load input image.")
        return

    detector = FruitDetector()

    results = detector.detect(image)

    apple_count = 0
    orange_count = 0

    occupied_labels = []

    # Draw detected fruits
    for fruit in results:

        x, y = fruit["center"]
        original_radius = fruit["radius"]
        label = fruit["label"]

        # Separate numbering
        if label == "APPLE":

            apple_count += 1
            color = (0, 0, 255)
            display_label = f"APPLE {apple_count}"

        else:

            orange_count += 1
            color = (0, 165, 255)
            display_label = f"ORANGE {orange_count}"

        # Slightly reduce displayed circle size
        display_radius = int(original_radius * 0.92)

        # Draw circle
        cv2.circle(
            image,
            (x, y),
            display_radius,
            color,
            3,
            cv2.LINE_AA
        )

        # Draw center point
        cv2.circle(
            image,
            (x, y),
            5,
            (0, 255, 0),
            -1
        )

        # Draw readable label
        draw_label(
            image,
            display_label,
            x,
            y,
            display_radius,
            color,
            occupied_labels
        )

        print(
            f"{display_label} detected | "
            f"Center: ({x}, {y}) | "
            f"Radius: {display_radius}"
        )

    # Compact dashboard
    cv2.rectangle(
        image,
        (15, 15),
        (300, 115),
        (25, 25, 25),
        -1
    )

    cv2.putText(
        image,
        "FRUIT DETECTION",
        (30, 45),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.65,
        (255, 255, 255),
        2,
        cv2.LINE_AA
    )

    cv2.putText(
        image,
        f"Apples: {apple_count}",
        (30, 75),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.65,
        (0, 0, 255),
        2,
        cv2.LINE_AA
    )

    cv2.putText(
        image,
        f"Oranges: {orange_count}",
        (30, 103),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.65,
        (0, 165, 255),
        2,
        cv2.LINE_AA
    )

    # Save result
    success = cv2.imwrite(
        OUTPUT_IMAGE,
        image
    )

    print("--------------------------------")
    print("CLASSICAL COMPUTER VISION RESULTS")
    print("--------------------------------")
    print("Apples detected:", apple_count)
    print("Oranges detected:", orange_count)
    print("Total fruits detected:", len(results))

    if success:
        print("Output saved:", OUTPUT_IMAGE)
    else:
        print("Error: Could not save output image.")


if __name__ == "__main__":
    main()
