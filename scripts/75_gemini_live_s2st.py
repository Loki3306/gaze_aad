"""Real-time audio-to-audio Speech-to-Speech Translation via Gemini Live API."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import sys

import numpy as np
import soundfile as sf

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.deployment.gemini_live_s2st import GeminiLiveS2STClient, GeminiLiveS2STConfig
from src.deployment.realtime_s2st import _match_rms, _resample_linear


def main() -> int:
    ap = argparse.ArgumentParser(description="Gemini Live native audio-to-audio S2ST.")
    ap.add_argument("--audio", type=Path, required=True, help="Path to .wav or .flac input speech")
    ap.add_argument("--target-language", default="Hindi")
    ap.add_argument("--model", default="gemini-2.5-flash-native-audio-preview-12-2025")
    ap.add_argument("--voice", default="auto", help="'auto' (pitch-locked), 'male', 'female', or Gemini voice name")
    ap.add_argument("--duck-gain", type=float, default=0.08)
    ap.add_argument("--max-turn-sec", type=float, default=2.2)
    ap.add_argument("--duration-sec", type=float, default=25.0)
    ap.add_argument("--out-dir", type=Path, default=Path("/kaggle/working/gemini_live_s2st"))
    ap.add_argument("--api-key", default=None)
    args = ap.parse_args()

    api_key = args.api_key or os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY")
    if not api_key:
        raise SystemExit("Missing GEMINI_API_KEY (pass --api-key or set GEMINI_API_KEY env var).")

    wav, sr = sf.read(str(args.audio), dtype="float32")
    if wav.ndim > 1:
        wav = np.mean(wav, axis=1)
    if int(sr) != 16000:
        wav = _resample_linear(wav, int(sr), 16000)
    wav = _match_rms(wav[: int(round(float(args.duration_sec) * 16000))], target_rms=0.10, max_peak=0.60)

    cfg = GeminiLiveS2STConfig(
        model=args.model,
        target_language=args.target_language,
        voice_preference=args.voice,
        orig_duck_gain=float(args.duck_gain),
        max_turn_sec=float(args.max_turn_sec),
    )
    client = GeminiLiveS2STClient(cfg=cfg, api_key=api_key)
    res = client.translate_stream(wav, realtime_pace=True)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    sf.write(str(args.out_dir / "input_16k.wav"), res["input_16k"], 16000)
    sf.write(str(args.out_dir / "translated_only_16k.wav"), res["translated_only_16k"], 16000)
    sf.write(str(args.out_dir / "mixed_16k.wav"), res["mixed_16k"], 16000)

    meta = {k: v for k, v in res.items() if not isinstance(v, np.ndarray)}
    (args.out_dir / "summary.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(meta, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
