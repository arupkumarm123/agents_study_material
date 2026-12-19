"""Render a two-host podcast script (podcasts/scripts/*.md) to MP3 with Kokoro TTS.

Script format: lines starting with "MAYA:" or "SAM:" are spoken; everything else
(title, notes) is ignored. Requires: pip install kokoro-onnx soundfile, ffmpeg, and
kokoro-v1.0.onnx + voices-v1.0.bin from
https://github.com/thewh1teagle/kokoro-onnx/releases/tag/model-files-v1.0

usage: python render_podcast.py MODEL_DIR OUT_DIR script.md [script.md ...]

Speaking speed is set per episode from its word count so each lands near
TARGET_MIN minutes (Kokoro speaks ~140 words/min including pauses at speed 1.0).
"""
import os, re, subprocess, sys, tempfile
import numpy as np, soundfile as sf
from kokoro_onnx import Kokoro

VOICES = {"MAYA": "af_heart", "SAM": "am_michael"}
LINE = re.compile(r"^(MAYA|SAM):\s*(.+)$")
TARGET_MIN, WPM_AT_1 = 10.0, 140.0

def turns(path):
    for raw in open(path, encoding="utf-8"):
        m = LINE.match(raw.strip())
        if m:
            yield m.group(1), m.group(2)

def main():
    model_dir, out_dir, scripts = sys.argv[1], sys.argv[2], sys.argv[3:]
    k = Kokoro(os.path.join(model_dir, "kokoro-v1.0.onnx"), os.path.join(model_dir, "voices-v1.0.bin"))
    os.makedirs(out_dir, exist_ok=True)
    for path in scripts:
        parts, sr = [], 24000
        lines = list(turns(path))
        words = sum(len(t.split()) for _, t in lines)
        speed = min(1.08, max(0.92, words / (WPM_AT_1 * TARGET_MIN)))
        for who, text in lines:
            audio, sr = k.create(text, voice=VOICES[who], speed=speed, lang="en-us")
            parts += [audio, np.zeros(int(0.35 * sr), dtype=audio.dtype)]
        if not parts:
            print("no dialogue in", path); continue
        name = os.path.splitext(os.path.basename(path))[0]
        with tempfile.NamedTemporaryFile(suffix=".wav") as tmp:
            sf.write(tmp.name, np.concatenate(parts), sr)
            out = os.path.join(out_dir, name + ".mp3")
            subprocess.run(["ffmpeg", "-loglevel", "error", "-y", "-i", tmp.name,
                            "-ac", "1", "-b:a", "64k", out], check=True)
        print(f"{out}: {sum(len(p) for p in parts) / sr / 60:.1f} min, {words} words, speed {speed:.2f}", flush=True)

if __name__ == "__main__":
    main()
