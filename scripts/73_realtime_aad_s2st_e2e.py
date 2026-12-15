"""Real-time AAD + Ultra-Low-Latency Speech-to-Speech Translation (S2ST) runner.

Wires `CausalStreamingS2STEngine` (Silero/Energy VAD + faster-whisper
LocalAgreement-2 + OPUS-MT Wait-k + MMS-VITS TTS + ducking mixer) directly
onto `scripts/71_realtime_neural_aad_e2e.py`.
"""

from __future__ import annotations

import argparse
import importlib
import json
from pathlib import Path
import sys
from typing import Any, Optional

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.deployment.neural_separator import (
    CausalNeuralSeparatorConfig,
    CausalOverlapNeuralSeparator,
    make_speechbrain_sepformer_fn,
)
from src.deployment.realtime_s2st import (
    CausalStreamingS2STEngine,
    EdgeNeuralTTS,
    EnergyCausalVAD,
    FasterWhisperStreamingASR,
    MarianTransformersMT,
    MmsVitsTTS,
    NllbTransformersMT,
    S2STConfig,
    SileroCausalVAD,
)

s68 = importlib.import_module("scripts.68_batch_raw_realtime_eval")
s71 = importlib.import_module("scripts.71_realtime_neural_aad_e2e")


def build_fast_s2st_engine(
    *,
    tgt_lang: str = "es",
    whisper_model: str = "base.en",
    mt_backend: str = "nllb",
    tts_backend: str = "edge",
    device: str = "cuda",
    use_silero_vad: bool = True,
    wait_k_words: int = 5,
    decode_interval_ms: float = 240.0,
    switch_hysteresis_ms: float = 600.0,
    duck_orig_gain: float = 0.20,
) -> CausalStreamingS2STEngine:
    """Construct a high-quality, continuous, low-latency S2ST engine for T4/laptop."""
    if use_silero_vad:
        try:
            vad = SileroCausalVAD(device="cpu")
        except Exception:
            vad = EnergyCausalVAD()
    else:
        vad = EnergyCausalVAD()

    asr = FasterWhisperStreamingASR(model_size=whisper_model, device=device, language="en")
    if mt_backend == "nllb":
        mt = NllbTransformersMT(src_lang="en", tgt_lang=tgt_lang, device=device)
    else:
        mt = MarianTransformersMT(src_lang="en", tgt_lang=tgt_lang, device=device)

    mms_tts = MmsVitsTTS(tgt_lang=tgt_lang, device=device, target_rms=0.10)
    if tts_backend == "edge":
        tts = EdgeNeuralTTS(tgt_lang=tgt_lang, target_rms=0.10, fallback_tts=mms_tts)
    else:
        tts = mms_tts

    cfg = S2STConfig(
        min_confidence=0.05,
        wait_k_words=int(wait_k_words),
        decode_interval_ms=float(decode_interval_ms),
        switch_hysteresis_ms=float(switch_hysteresis_ms),
        vad_silence_hang_ms=350.0,
        duck_orig_gain=float(duck_orig_gain),
    )
    return CausalStreamingS2STEngine(vad=vad, asr=asr, mt=mt, tts=tts, cfg=cfg)


def main() -> int:
    ap = argparse.ArgumentParser(description="Real-time AAD + S2ST on a MAESTRO trial.")
    ap.add_argument("--subject", default="S02")
    ap.add_argument("--trial", default="eval_007")
    ap.add_argument("--fold", type=int, default=0)
    ap.add_argument("--target-idx", type=int, default=2)
    ap.add_argument("--tgt-lang", default="es")
    ap.add_argument("--whisper-model", default="base.en")
    ap.add_argument("--mt-backend", choices=["nllb", "marian"], default="nllb")
    ap.add_argument("--tts-backend", choices=["edge", "mms"], default="edge")
    ap.add_argument("--wait-k", type=int, default=5)
    ap.add_argument("--switch-hysteresis-ms", type=float, default=600.0)
    ap.add_argument("--duck-gain", type=float, default=0.20)
    ap.add_argument("--hf-root", type=Path, default=Path("/kaggle/working/hf_maestro_raw_cache"))
    ap.add_argument("--h1b-dir", type=Path, required=True)
    ap.add_argument("--selector-dir", type=Path, required=True)
    ap.add_argument("--sep-dir", type=Path, default=Path("/kaggle/working/sb_2spk"))
    ap.add_argument("--out-dir", type=Path, default=Path("/kaggle/working/aad_s2st_out"))
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()

    ref_m, sel_m = s68._load_fold_models(
        fold=args.fold,
        h1b_ckpt_dir=args.h1b_dir,
        selector_ckpt_dir=args.selector_dir,
    )
    td = s68._extract_raw_trial_from_hf(
        hf_root=args.hf_root,
        subj_str=args.subject,
        trial_str=args.trial,
        target_idx=args.target_idx,
        duration_sec=30.0,
    )
    # Place target in a 2-speaker mix (target + 1st competitor)
    comp = next(i for i in range(4) if i != args.target_idx)
    order = sorted([args.target_idx, comp])
    td["aud_16khz"] = td["aud_16khz"][order]
    td["target_idx"] = order.index(args.target_idx)

    sb_device = "cuda:0" if args.device == "cuda" else args.device
    sep_fn = make_speechbrain_sepformer_fn(
        model_id="speechbrain/sepformer-libri2mix",
        savedir=str(args.sep_dir),
        device=sb_device,
    )
    sep = CausalOverlapNeuralSeparator(
        sep_fn,
        CausalNeuralSeparatorConfig(n_sources=2, input_sr_hz=16000, model_sr_hz=8000, context_sec=1.6, step_sec=0.25),
    )
    s2st = build_fast_s2st_engine(
        tgt_lang=args.tgt_lang,
        whisper_model=args.whisper_model,
        mt_backend=args.mt_backend,
        tts_backend=args.tts_backend,
        device=args.device,
        wait_k_words=args.wait_k,
        switch_hysteresis_ms=args.switch_hysteresis_ms,
        duck_orig_gain=args.duck_gain,
    )
    res = s71.run_realtime_neural_aad_e2e(
        ref_model=ref_m,
        selector=sel_m,
        separator=sep,
        trial_data=td,
        out_dir=args.out_dir,
        n_sources=2,
        azimuths_deg=[-22.5, 22.5],
        device=args.device,
        save_wav=True,
        s2st_engine=s2st,
    )
    (args.out_dir / "s2st_summary.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(json.dumps(res["s2st"], indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
