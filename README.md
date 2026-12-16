# FLüXiS Darkroom — Streamlit Photo Editor

A modular, non-destructive Lightroom-inspired photo editor built with **Streamlit**, **Pillow**, **NumPy**, **OpenCV (`opencv-python-headless`)**, and **SciPy**.

## Architecture

- `streamlit_app.py` — Default Streamlit Community Cloud entrypoint that launches `app.main()`.
- `app.py` — Streamlit darkroom layout (`layout="wide"`), two-column stationary canvas + scrollable control panel, `@st.fragment` interaction isolation, conditional active-panel rendering, 1280px session-staged live preview, live RGB/Luminance SVG histogram, comparison views (Edited, Split Wipe, Side-by-Side, Original), and on-demand full-resolution export.
- `image_engine.py` — Dual-resolution vectorized float32 image processing pipeline (fast EXIF/JPEG-draft 1280px preview decoder + low-memory full-res sequential export): Geometry (90°/fine straighten, flips, aspect crop), Light (EV Exposure, Contrast, Highlights, Shadows, Whites, Blacks, Gamma), Color (Temperature/Tint, Vibrance with skin-tone protection, Saturation, 8-band feathered HSL Color Mixer), PCHIP Tone Curves (Master RGB + R/G/B), 3-Way Color Grading, and resolution-consistent Detail/Optics (Sharpen, Bilateral Denoise, Vignette, Film Grain).
- `presets.py` — Canonical edit state schema, Tone Curve shape presets, Film/Look presets (*Crisp Landscape*, *Warm Portrait*, *Moody Film*, *B&W Silver*, *Cinestill Dusk*), Lightroom `.xmp`/`.lrtemplate` parser, and JSON recipe serialization/validation.
- `.streamlit/config.toml` — Darkroom theme palette (`#0D0E11` canvas, `#15171C` control surface, `#E5A93C` amber accent).
- `requirements.txt` — Cloud-ready Python dependencies pinning `opencv-python-headless` to avoid `libGL.so.1` system dependency errors.

## Local Development

```bash
python -m venv .venv
source .venv/bin/activate  # On Windows: .venv\Scripts\activate
pip install -r requirements.txt
streamlit run streamlit_app.py
```

## Deploying to Streamlit Community Cloud

1. Push `streamlit_app.py`, `app.py`, `image_engine.py`, `presets.py`, `requirements.txt`, and `.streamlit/config.toml` to a GitHub repository.
2. Open [share.streamlit.io](https://share.streamlit.io) and click **New app**.
3. Select your repository, branch, and keep **Main file path** as `streamlit_app.py` (or `app.py`).
4. Click **Deploy**. Because `requirements.txt` uses `opencv-python-headless` and pure Python/wheel scientific libraries (`numpy`, `scipy`, `Pillow`), no `packages.txt` OS-level apt dependencies are required.
