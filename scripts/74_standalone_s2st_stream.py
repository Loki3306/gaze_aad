"""Standalone real-time audio-stream -> gender-matched translated-stream runner."""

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
    FasterWhisperStreamingASR,
    MarianTransformersMT,
    NllbTransformersMT,
    SileroCausalVAD,
    _match_rms,
    _resample_linear,
)
from src.deployment.standalone_s2st import (
    EdgeGenderedTTS,
    KokoroGenderedTTS,
    StandaloneS2STConfig,
    StandaloneStreamingS2ST,
)


def build_standalone_s2st(
    *,
    tgt_lang: str = "hi",
    whisper_model: str = "base.en",
    mt_backend: str = "nllb",
    tts_backend: str = "kokoro",
    device: str = "cuda",
    wait_k: int = 5,
    orig_duck_gain: float = 0.08,
) -> StandaloneStreamingS2ST:
    try:
        vad = SileroCausalVAD(device="cpu")
    except Exception:
        vad = EnergyCausalVAD()

    asr = FasterWhisperStreamingASR(model_size=whisper_model, device=device, language="en")
    mt = (
        NllbTransformersMT(src_lang="en", tgt_lang=tgt_lang, device=device)
        if mt_backend == "nllb"
        else MarianTransformersMT(src_lang="en", tgt_lang=tgt_lang, device=device)
    )

    if tts_backend == "kokoro":
        try:
            tts = KokoroGenderedTTS(tgt_lang=tgt_lang, device=device, target_rms=0.10)
        except Exception as exc:
            print(f"[warn] KokoroGenderedTTS unavailable ({exc}); falling back to EdgeGenderedTTS")
            tts = EdgeGenderedTTS(tgt_lang=tgt_lang, device=device, target_rms=0.10)
    else:
        tts = EdgeGenderedTTS(tgt_lang=tgt_lang, device=device, target_rms=0.10)

    cfg = StandaloneS2STConfig(
        wait_k_words=int(wait_k),
        orig_duck_gain=float(orig_duck_gain),
    )
    return StandaloneStreamingS2ST(vad=vad, asr=asr, mt=mt, tts=tts, cfg=cfg)


def main() -> int:
    ap = argparse.ArgumentParser(description="Standalone audio-stream -> translated-stream S2ST.")
    ap.add_argument("--audio", type=Path, required=True, help="Path to .wav or .flac input speech")
    ap.add_argument("--tgt-lang", default="hi")
    ap.add_argument("--whisper-model", default="base.en")
    ap.add_argument("--mt-backend", choices=["nllb", "marian"], default="nllb")
    ap.add_argument("--tts-backend", choices=["kokoro", "edge"], default="kokoro")
    ap.add_argument("--wait-k", type=int, default=5)
    ap.add_argument("--duck-gain", type=float, default=0.08)
    ap.add_argument("--duration-sec", type=float, default=30.0)
    ap.add_argument("--out-dir", type=Path, default=Path("/kaggle/working/standalone_s2st_out"))
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()

    wav, sr = sf.read(str(args.audio), dtype="float32")
    if wav.ndim > 1:
        wav = np.mean(wav, axis=1)
    if int(sr) != 16000:
        wav = _resample_linear(wav, int(sr), 16000)
    max_n = int(round(float(args.duration_sec) * 16000))
    wav = _match_rms(wav[:max_n], target_rms=0.10, max_peak=0.60)

    engine = build_standalone_s2st(
        tgt_lang=args.tgt_lang,
        whisper_model=args.whisper_model,
        mt_backend=args.mt_backend,
        tts_backend=args.tts_backend,
        device=args.device,
        wait_k=args.wait_k,
        orig_duck_gain=args.duck_gain,
    )

    frame_n = 320  # 20 ms @ 16 kHz
    out_chunks = []
    n_frames = len(wav) // frame_n
    for i in range(n_frames):
        s0, s1 = i * frame_n, (i + 1) * frame_n
        t_ms = (i + 1) * 20.0
        out_f, evs = engine.step_frame(wav[s0:s1], t_ms=t_ms, force_flush=(i == n_frames - 1))
        out_chunks.append(out_f)
        for ev in evs:
            print(
                f"[{ev.t_ms:7.0f} ms | {ev.gender:6s} {ev.f0_hz:5.1f}Hz | "
                f"asr={ev.asr_ms:4.0f} mt={ev.mt_ms:4.0f} tts={ev.tts_ms:4.0f} ms] "
                f"{ev.src_clause} -> {ev.tgt_clause}"
            )

    # Drain any remaining queued TTS tail smoothly
    while len(engine._tts_fifo) > 0:
        tail_f, _ = engine.step_frame(np.zeros((frame_n,), dtype=np.float32), t_ms=n_frames * 20.0)
        out_chunks.append(tail_f)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    sf.write(str(args.out_dir / "input_16k.wav"), wav[: n_frames * frame_n], 16000)
    sf.write(str(args.out_dir / "translated_16k.wav"), np.concatenate(out_chunks), 16000)
    summary = engine.summary()
    (args.out_dir / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print("\nSummary:", json.dumps({k: v for k, v in summary.items() if k != "transcript"}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
