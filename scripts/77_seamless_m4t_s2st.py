"""100% Offline SeamlessM4T-v2 Speech-to-Speech Translation Runner."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import numpy as np
import soundfile as sf

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.deployment.realtime_s2st import (
    EnergyCausalVAD,
    SileroCausalVAD,
    _match_rms,
    _resample_linear,
)
from src.deployment.seamless_s2st import (
    SeamlessM4Tv2Backend,
    SeamlessS2STConfig,
    SeamlessStreamingS2ST,
)


def main() -> int:
    ap = argparse.ArgumentParser(description="100% offline SeamlessM4T-v2 S2ST.")
    ap.add_argument("--audio", type=Path, required=True)
    ap.add_argument("--tgt-lang", default="hin", help="SeamlessM4T ISO-639-3 code (hin, spa, fra, deu)")
    ap.add_argument("--min-chunk-sec", type=float, default=1.5)
    ap.add_argument("--max-chunk-sec", type=float, default=4.5)
    ap.add_argument("--duck-gain", type=float, default=0.08)
    ap.add_argument("--duration-sec", type=float, default=25.0)
    ap.add_argument("--out-dir", type=Path, default=Path("/kaggle/working/seamless_hi"))
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()

    wav, sr = sf.read(str(args.audio), dtype="float32")
    if wav.ndim > 1:
        wav = np.mean(wav, axis=1)
    if int(sr) != 16000:
        wav = _resample_linear(wav, int(sr), 16000)
    wav = _match_rms(wav[: int(round(float(args.duration_sec) * 16000))], target_rms=0.10, max_peak=0.60)

    try:
        vad = SileroCausalVAD(device="cpu")
    except Exception:
        vad = EnergyCausalVAD()

    backend = SeamlessM4Tv2Backend(tgt_lang=args.tgt_lang, device=args.device, target_rms=0.10)
    eng = SeamlessStreamingS2ST(
        vad=vad,
        backend=backend,
        cfg=SeamlessS2STConfig(
            min_chunk_sec=float(args.min_chunk_sec),
            max_chunk_sec=float(args.max_chunk_sec),
            orig_duck_gain=float(args.duck_gain),
        ),
    )

    frame_n = 320
    n_frames = len(wav) // frame_n
    out_chunks = []
    for i in range(n_frames):
        s0, s1 = i * frame_n, (i + 1) * frame_n
        out_f, evs = eng.step_frame(wav[s0:s1], t_ms=(i + 1) * 20.0, force_flush=(i == n_frames - 1))
        out_chunks.append(out_f)
        for ev in evs:
            print(
                f"[{ev.t_ms:7.0f} ms | in={ev.input_sec:.2f}s -> out={ev.output_sec:.2f}s | "
                f"compute={ev.compute_ms:.0f} ms | lat={ev.first_audio_latency_ms:.0f} ms]"
            )
    while len(eng._tts_fifo) > 0:
        tail_f, _ = eng.step_frame(np.zeros((frame_n,), dtype=np.float32), t_ms=n_frames * 20.0)
        out_chunks.append(tail_f)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    sf.write(str(args.out_dir / "input_16k.wav"), wav[: n_frames * frame_n], 16000)
    sf.write(str(args.out_dir / "mixed_16k.wav"), np.concatenate(out_chunks), 16000)
    summary = eng.summary()
    (args.out_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("\nSummary:", json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
