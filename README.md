<div align="center">

# FLüXiS Darkroom

### *Non-Destructive RAW-Style Tonal, Color & Curve Studio*

[![Streamlit App](https://img.shields.io/badge/Streamlit-Live%20App-FF4B4B?style=for-the-badge&logo=streamlit&logoColor=white)](https://fluxisdarkroom.streamlit.app/)
[![Google AI Studio](https://img.shields.io/badge/Google%20AI%20Studio-Build%20Link-4285F4?style=for-the-badge&logo=google&logoColor=white)](https://fluxisdarkroom.ai.studio/)
[![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?style=for-the-badge&logo=python&logoColor=white)](https://www.python.org/)
[![OpenCV](https://img.shields.io/badge/OpenCV-Headless-5C3EE8?style=for-the-badge&logo=opencv&logoColor=white)](https://pypi.org/project/opencv-python-headless/)

<br>

<a href="https://fluxisdarkroom.streamlit.app/" target="_blank">
  <img src="https://img.shields.io/badge/%E2%96%B6%EF%B8%8E%20LAUNCH%20STREAMLIT%20APP-0F172A?style=for-the-badge&logo=streamlit&logoColor=FF4B4B" alt="Launch FLüXiS Darkroom on Streamlit">
</a>
&nbsp;&nbsp;
<a href="https://fluxisdarkroom.ai.studio/" target="_blank">
  <img src="https://img.shields.io/badge/%E2%9C%A8%20OPEN%20IN%20GOOGLE%20AI%20STUDIO-0F172A?style=for-the-badge&logo=google&logoColor=60A5FA" alt="Open FLüXiS Darkroom in Google AI Studio">
</a>

<br>

**[Streamlit App](https://fluxisdarkroom.streamlit.app/)** • **[AI Studio](https://fluxisdarkroom.ai.studio/)** • **[Features](#key-features)** • **[Architecture](#pipeline--performance-architecture)** • **[Local Setup](#getting-started-locally)**

</div>

---

## Overview

**FLüXiS Darkroom** is a Lightroom-inspired, non-destructive photo editing web application built with **Streamlit**, **NumPy**, **Pillow**, and **OpenCV (`opencv-python-headless`)**. Designed with a darkroom workspace aesthetic, it pairs an anchored photo preview with a live RGB/Luminance histogram and modular tonal, color, curve, and detail controls—plus shareable **JSON edit recipes**.

---

## Key Features

* **Light Controls:** Adjust Exposure (EV), Contrast, Highlights recovery, Shadows lift, Whites, Blacks, and midtone Gamma.
* **Color & HSL Mixer:** Fine-tune White Balance (Temperature and Tint), Vibrance, Saturation, and per-band Hue, Saturation, and Luminance across major color ranges.
* **RGB & Per-Channel Tone Curves:** Shape tonal response across Master RGB as well as individual Red, Green, and Blue channels using spline/LUT interpolation and preset curve shapes.
* **Color Grading & Detail Polish:** Apply 3-way tonal color grading, sharpening, smoothing/denoise, vignette, film grain, and geometric transforms (rotation, flips, crops).
* **Presets, Comparison & JSON Recipes:** Switch between built-in looks, toggle Original vs. Edited comparison, export/import non-destructive adjustment recipes in JSON, and export finished images in standard formats.

---

## Pipeline & Performance Architecture

| Layer | Purpose | Implementation |
| :--- | :--- | :--- |
| **Staged Caching** | Avoids redundant recomputation when unrelated sliders change | `@st.cache_data(max_entries=16)` across decode, light/curve, color/grading, and detail/geometry stages |
| **Fragment Isolation** | Keeps slider/preview updates responsive without full-page reruns | `@st.fragment` around interactive workspace controls and preview |
| **Darkroom Workspace** | Keeps the photograph intact in view while controls scroll | Split layout with anchored preview canvas and scrollable right-hand adjustment stack |
| **On-Demand Export** | Defers final format encoding until download is requested | Encodes output bytes inside export/download actions |

---

## Project Structure

```text
fluxis-darkroom/
├── streamlit_app.py   # Entry point calling main() from app.py
├── app.py             # Streamlit UI, darkroom layout, fragments & state management
├── image_engine.py    # Vectorized NumPy / OpenCV / PIL image-processing stages
├── presets.py         # Built-in looks, curve presets & JSON recipe helpers
├── requirements.txt   # Cloud-safe Python dependencies
└── README.md          # Project documentation
