"""Runner for <1.6s Speculative Incremental LLM + Gender-Locked TTS S2ST."""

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

from src.deployment.realtime_s2st import (
    EnergyCausalVAD,
    FasterWhisperStreamingASR,
    SileroCausalVAD,
    _match_rms,
    _resample_linear,
)
from src.deployment.speculative_llm_s2st import (
    GeminiIncrementalTranslator,
    SpeculativeS2STConfig,
    SpeculativeStreamingS2ST,
)
from src.deployment.standalone_s2st import EdgeGenderedTTS, KokoroGenderedTTS


def main() -> int:
    ap = argparse.ArgumentParser(description="Speculative incremental LLM+TTS S2ST (<1.6s).")
    ap.add_argument("--audio", type=Path, required=True)
    ap.add_argument("--target-language", default="Hindi")
    ap.add_argument("--tgt-lang-code", default="hi")
    ap.add_argument("--whisper-model", default="base.en")
    ap.add_argument("--llm-model", default="gemini-3.5-flash-lite")
    ap.add_argument("--tts-backend", choices=["edge", "kokoro"], default="kokoro")
    ap.add_argument("--min-commit-words", type=int, default=3)
    ap.add_argument("--duck-gain", type=float, default=0.08)
    ap.add_argument("--duration-sec", type=float, default=25.0)
    ap.add_argument("--out-dir", type=Path, default=Path("/kaggle/working/speculative_s2st_hi"))
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--api-key", default=None)
    args = ap.parse_args()

    api_key = args.api_key or os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY")
    if not api_key:
        raise SystemExit("Missing GEMINI_API_KEY")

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

    asr = FasterWhisperStreamingASR(model_size=args.whisper_model, device=args.device, language="en")
    translator = GeminiIncrementalTranslator(
        target_language=args.target_language,
        model=args.llm_model,
        api_key=api_key,
    )
    if args.tts_backend == "kokoro":
        try:
            tts = KokoroGenderedTTS(tgt_lang=args.tgt_lang_code, device=args.device, target_rms=0.10)
        except Exception as exc:
            print(f"[warn] Kokoro unavailable ({exc}); falling back to EdgeGenderedTTS")
            tts = EdgeGenderedTTS(tgt_lang=args.tgt_lang_code, device=args.device, target_rms=0.10)
    else:
        tts = EdgeGenderedTTS(tgt_lang=args.tgt_lang_code, device=args.device, target_rms=0.10)

    eng = SpeculativeStreamingS2ST(
        vad=vad,
        asr=asr,
        translator=translator,
        tts=tts,
        cfg=SpeculativeS2STConfig(
            min_commit_words=int(args.min_commit_words),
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
                f"[{ev.t_ms:7.0f} ms | {ev.gender:6s} | "
                f"asr={ev.asr_ms:4.0f} llm={ev.mt_ms:4.0f} tts={ev.tts_ms:4.0f} ms] "
                f"{ev.src_clause} -> {ev.tgt_clause}"
            )
    while len(eng._tts_fifo) > 0:
        tail_f, _ = eng.step_frame(np.zeros((frame_n,), dtype=np.float32), t_ms=n_frames * 20.0)
        out_chunks.append(tail_f)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    sf.write(str(args.out_dir / "input_16k.wav"), wav[: n_frames * frame_n], 16000)
    sf.write(str(args.out_dir / "mixed_16k.wav"), np.concatenate(out_chunks), 16000)
    summary = eng.summary()
    (args.out_dir / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print("\nSummary:", json.dumps({k: v for k, v in summary.items() if k != "transcript"}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
