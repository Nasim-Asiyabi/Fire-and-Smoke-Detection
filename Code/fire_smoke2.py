import cv2
import numpy as np


image = cv2.imread("code/img/fire.png")

if image is None:
    print("Image not found!")
    exit()

h, w = image.shape[:2]

result = image.copy()

hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
lab = cv2.cvtColor(image, cv2.COLOR_BGR2LAB)

H, S, V = cv2.split(hsv)
B, G, R = cv2.split(image)


fire_color = (
    (H <= 35) &
    (S > 120) &
    (V > 185) &
    (R > G) &
    (G > B)
)

fire_brightness = V > 200

fire_mask = (
    fire_color & fire_brightness
).astype(np.uint8) * 255

kernel = np.ones((3, 3), np.uint8)

fire_mask = cv2.morphologyEx(
    fire_mask, cv2.MORPH_OPEN, kernel
)

fire_mask = cv2.morphologyEx(
    fire_mask, cv2.MORPH_CLOSE, kernel
)

fire_contours, _ = cv2.findContours(
    fire_mask,
    cv2.RETR_EXTERNAL,
    cv2.CHAIN_APPROX_SIMPLE
)

fire_boxes = []

for contour in fire_contours:

    area = cv2.contourArea(contour)

    if area < 150:
        continue

    x, y, bw, bh = cv2.boundingRect(contour)

    region = np.zeros(fire_mask.shape, dtype=np.uint8)
    cv2.drawContours(region, [contour], -1, 255, -1)

    mean, std = cv2.meanStdDev(
        V, mask=region
    )

   
    perimeter = cv2.arcLength(contour, True)
    hull = cv2.convexHull(contour)
    hull_perimeter = cv2.arcLength(hull, True)

    if hull_perimeter == 0:
        continue

    roughness = perimeter / hull_perimeter

    if std[0][0] > 15 and roughness > 1.03:

        fire_boxes.append((x, y, bw, bh))

        cv2.rectangle(
            result,
            (x, y),
            (x + bw, y + bh),
            (0, 0, 255),
            2
        )

        cv2.putText(
            result,
            "FIRE",
            (x, max(y - 10, 20)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (0, 0, 255),
            2
        )



smoke_candidates = (
    (S < 75) &
    (V > 90) &
    (V < 230) &
    (np.abs(lab[:, :, 1].astype(int) - 128) < 25) &
    (np.abs(lab[:, :, 2].astype(int) - 128) < 25)
).astype(np.uint8) * 255

smoke_mask = np.zeros_like(smoke_candidates)

if fire_boxes:

    for x, y, bw, bh in fire_boxes:

        x1 = max(0, x - 180)
        x2 = min(w, x + bw + 100)

        y1 = max(0, y - 220)
        y2 = min(h, y + int(bh * 0.65))

        smoke_mask[y1:y2, x1:x2] = (
            smoke_candidates[y1:y2, x1:x2]
        )

smoke_mask[fire_mask > 0] = 0

smoke_mask = cv2.morphologyEx(
    smoke_mask,
    cv2.MORPH_OPEN,
    kernel
)

smoke_contours, _ = cv2.findContours(
    smoke_mask,
    cv2.RETR_EXTERNAL,
    cv2.CHAIN_APPROX_SIMPLE
)

for contour in smoke_contours:

    area = cv2.contourArea(contour)

    if area < 500:
        continue

    x, y, bw, bh = cv2.boundingRect(contour)

    if bw > 20 and bh > 15:

        cv2.rectangle(
            result,
            (x, y),
            (x + bw, y + bh),
            (255, 255, 0),
            2
        )

        cv2.putText(
            result,
            "SMOKE",
            (x, max(y - 10, 20)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (255, 255, 0),
            2
        )



cv2.imshow("Fire and Smoke Detection", result)

cv2.imwrite("final_result.jpg", result)

cv2.waitKey(0)
cv2.destroyAllWindows()

