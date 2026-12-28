"""Automated Playwright demo capture: 1440x900 walkthrough video, GIF, and 4 PNG screenshots."""

from __future__ import annotations

import shutil
import subprocess
import time
from pathlib import Path

import imageio_ffmpeg
from playwright.sync_api import sync_playwright

PROJECT_ROOT = Path(__file__).resolve().parent.parent
ASSETS_DIR = PROJECT_ROOT / "assets"
SCREENSHOTS_DIR = ASSETS_DIR / "screenshots"
RAW_VIDEO_DIR = ASSETS_DIR / "_raw_video"
STREAMLIT_URL = "http://localhost:8501"


def main() -> None:
    SCREENSHOTS_DIR.mkdir(parents=True, exist_ok=True)
    RAW_VIDEO_DIR.mkdir(parents=True, exist_ok=True)

    with sync_playwright() as p:
        browser = p.chromium.launch(headless=True)
        context = browser.new_context(
            viewport={"width": 1440, "height": 900},
            color_scheme="dark",
            record_video_dir=str(RAW_VIDEO_DIR),
            record_video_size={"width": 1440, "height": 900},
        )
        page = context.new_page()
        page.goto(STREAMLIT_URL, wait_until="networkidle", timeout=45000)
        page.wait_for_selector("text=VoxPulse AI", timeout=30000)
        time.sleep(2.0)

        # --- Tab 1: Voice Screening & ML/XAI ---
        page.get_by_role("button", name="Load Pathology").click()
        page.wait_for_selector("text=6-Axis Biomarker Radar XAI", timeout=45000)
        time.sleep(2.0)
        page.locator("text=6-Axis Biomarker Radar XAI").scroll_into_view_if_needed()
        time.sleep(3.0)
        page.screenshot(path=str(SCREENSHOTS_DIR / "01_voice_screening_xai.png"), full_page=False)

        # --- Tab 2: Système Expert (SWI-Prolog) ---
        tab2 = page.get_by_role("tab").nth(1)
        tab2.scroll_into_view_if_needed()
        tab2.click()
        page.wait_for_selector("text=Symbolic Triage Verdict", timeout=20000)
        time.sleep(1.5)
        page.get_by_text("Enrouement (hoarseness)").click()
        time.sleep(1.0)
        page.get_by_text("Durée > 2 semaines (duration_over_2w)").click()
        time.sleep(3.0)
        page.screenshot(path=str(SCREENSHOTS_DIR / "02_prolog_expert_trace.png"), full_page=False)

        # --- Tab 3: Assistant IA Clinique (Local RAG) ---
        tab3 = page.get_by_role("tab").nth(2)
        tab3.scroll_into_view_if_needed()
        tab3.click()
        q_input = page.get_by_placeholder(
            "Explain this patient's Jitter/HNR profile and recommended next steps according to clinic protocol."
        )
        q_input.wait_for(timeout=20000)
        q_input.fill("Explain this patient's Jitter/HNR profile and recommended ENT referral steps.")
        page.get_by_role("button", name="Ask Clinical Assistant").click()
        page.wait_for_selector("text=Retrieved Source Citations", timeout=60000)
        time.sleep(1.0)
        page.get_by_text("Retrieved Source Citations").click()
        time.sleep(4.0)
        page.screenshot(path=str(SCREENSHOTS_DIR / "03_clinical_rag_citations.png"), full_page=False)

        video_path = page.video.path()
        context.close()
        browser.close()

    # Copy robustness curve screenshot
    robustness_src = PROJECT_ROOT / "reports" / "robustness_curve.png"
    if robustness_src.exists():
        shutil.copy2(robustness_src, SCREENSHOTS_DIR / "04_robustness_benchmark.png")

    # Convert Playwright .webm to .mp4 and lightweight .gif via bundled ffmpeg
    ffmpeg_exe = imageio_ffmpeg.get_ffmpeg_exe()
    mp4_out = ASSETS_DIR / "demo_voxpulse.mp4"
    gif_out = ASSETS_DIR / "demo_voxpulse.gif"

    subprocess.run(
        [
            ffmpeg_exe,
            "-y",
            "-i",
            str(video_path),
            "-c:v",
            "libx264",
            "-pix_fmt",
            "yuv420p",
            "-movflags",
            "+faststart",
            str(mp4_out),
        ],
        check=True,
        capture_output=True,
    )
    subprocess.run(
        [
            ffmpeg_exe,
            "-y",
            "-i",
            str(mp4_out),
            "-vf",
            "fps=8,scale=960:-1:flags=lanczos",
            str(gif_out),
        ],
        check=True,
        capture_output=True,
    )
    shutil.rmtree(RAW_VIDEO_DIR, ignore_errors=True)
    print(f"Saved MP4: {mp4_out}")
    print(f"Saved GIF: {gif_out}")
    print(f"Saved 4 screenshots in: {SCREENSHOTS_DIR}")


if __name__ == "__main__":
    main()
