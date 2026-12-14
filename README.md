# 🔥 Fire and Smoke Detection using Classical Image Processing

This project implements a classical Computer Vision pipeline for detecting **fire** and **smoke** in static images. It combines multi-color-space thresholding (HSV, RGB, and CIE L\*a\*b\*) with geometric and statistical texture features to eliminate false alarms without using any Machine Learning (ML) algorithms.

The methodology is inspired by and derived from:
1. **Celik & Demirel (2009)** – *Fire detection in video sequences using a generic color model* (YCbCr/HSV color rules).
2. **Celen & Demirci (2012)** – *Fire Detection In Different Color Models* (Boundary roughness & intensity variance features).

---

## ✨ Key Features

- **Rule-Based Fire Color Model:** Combines HSV thresholds (`H <= 35`, `S > 120`, `V > 185`) with strict RGB channel dominance (`R > G > B`) and high brightness (`V > 200`).
- **Morphological Noise Removal:** Uses Opening and Closing operations (`3x3` kernel) to clean the binary fire mask.
- **False Alarm Reduction (Fire):** Filters candidate contours using:
  - **Minimum Area:** `area >= 150` pixels.
  - **Intensity Variance (`std > 15`):** Fire has high texture/brightness variation, unlike uniform orange/yellow objects.
  - **Boundary Roughness (`roughness > 1.03`):** Compares contour perimeter to convex hull perimeter; fire has irregular, flickering edges.
- **Smoke Candidate Detection (HSV + CIE L\*a\*b\*):** Identifies low-saturation neutral gray/white regions (`S < 75`, `90 < V < 230`, `|a-128| < 25`, `|b-128| < 25`).
- **Spatial Constraint for Smoke:** Searches for smoke *only* in the spatial ROI above and around detected fire regions (`y - 220` to `y + 0.65*bh`, `x - 180` to `x + bw + 100`).
- **Fire Exclusion:** Ensures fire pixels are never misclassified as smoke.

---

## 🧠 Algorithm Pipeline

### 1. Fire Detection
1. Convert input BGR image to **HSV** and **CIE L\*a\*b\*** spaces; split channels (`H, S, V` and `B, G, R`).
2. **Pixel-level mask:**
   - `H <= 35` (red-orange-yellow spectrum)
   - `S > 120` (high color purity)
   - `V > 185` and `V > 200` (high brightness)
   - `R > G` and `G > B` (red dominance)
3. Apply **Morphological Opening & Closing** to remove salt noise and fill holes.
4. Extract contours and filter by:
   - `contourArea >= 150`
   - `std(V inside contour) > 15`
   - `Boundary Roughness = perimeter / convexHull_perimeter > 1.03`
5. Draw red bounding boxes labeled **FIRE** and record coordinates in `fire_boxes`.

### 2. Smoke Detection
1. Compute `smoke_candidates` using combined HSV/Lab rules:
   - `S < 75` (low saturation)
   - `90 < V < 230` (medium brightness)
   - `|a - 128| < 25` and `|b - 128| < 25` (neutral chrominance)
2. Mask `smoke_candidates` spatially using `fire_boxes` (only regions above/around detected fire are allowed).
3. Remove any overlapping fire pixels: `smoke_mask[fire_mask > 0] = 0`.
4. Apply **Morphological Opening** (`3x3`).
5. Extract contours and filter by:
   - `contourArea >= 500`
   - Bounding box dimensions: `bw > 20` and `bh > 15`
6. Draw cyan/yellow bounding boxes labeled **SMOKE**.

---

## 📁 Project Structure

```text
project/
├── code/
│   ├── fire_smoke2.py
│   └── img/
│       └── fire.png          # Input image
├── final_result.jpg          # Output image with detections
├── README.md
