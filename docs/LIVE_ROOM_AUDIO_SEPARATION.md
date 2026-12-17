# Live Real-Time Room Audio Separation (2-Source Demo)

This document records the real-time 2-speaker room audio separation methods built and validated for live physical demonstrations (e.g., **Phone** on the left, **Tablet** on the right, **Laptop** in the center with Bluetooth/wired earbuds).

---

## 1. Summary of the Two Methods

| Method | Script | Where It Runs | Mic Input | Compute / Algorithmic Latency | Best Use Case |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **Local 48 kHz Stereo Spatial Separator (Recommended)** | `scripts/85_local_stereo_room_sep.py` | **100% Local Laptop CPU** (`sounddevice` + `numpy`) | **2-ch Stereo** (`Microphone Array (Realtek(R) Audio)`) | `21.3 ms` STFT window (`5.33 ms` hop), `< 0.25 ms` CPU/hop | Real rooms with Left vs Right speakers, full `48 kHz` audio, minimal lag |
| **Remote Neural WebSocket Server** | `scripts/84_live_room_sep_server.py` | **Kaggle T4 GPU** + Browser UI via `cloudflared` | **1-ch Mono** (`16 kHz` PCM over WSS) | `250 ms` hop + `~164 ms` GPU + network RTT + playout buffer (`~1.0 s+`) | Single-mic devices where spatial cues are unavailable (clean speech only) |

---

## 2. Physical Setup & Windows/Bluetooth Audio Findings

- **Speaker Placement:** Place **Phone (Audio 1)** on the **Left** and **Tablet (Audio 2)** on the **Right**, ~30–60 cm from the **Laptop** in the center.
- **Confirmed Hardware Capabilities (Windows WASAPI):**
  - Input device `24`: `Microphone Array (Realtek(R) Audio)` provides **2 distinct stereo channels at `48000 Hz`** (confirmed non-identical capsules on live capture), enabling true spatial phase/level separation without external mic hardware.
  - Output device `19`: `Headphones (OnePlus Nord Buds 3r)` provides **2-ch `48000 Hz` Stereo A2DP** playback.
- **Bluetooth Hands-Free (HFP) Pitfall:** Never select the Bluetooth earbuds' own microphone (`Headset / Hands-Free`) as the input device. Opening the HFP mic forces Windows to drop Bluetooth playback into `8–16 kHz` mono call mode, destroying stereo L/R separation and fidelity. Always use the laptop's **Internal Microphone Array** for input while outputting to **Headphones (Stereo)**.

---

## 3. Local 48 kHz Stereo Spatial Separator (`scripts/85_local_stereo_room_sep.py`)

`StereoSpatialSeparator` implements a causal overlap-add STFT spatial masker:

1. **STFT Framing:** `sr_hz = 48000`, `n_fft = 1024` (`21.3 ms`), `hop = 256` (`5.33 ms`, 75% overlap), Hann analysis/synthesis window with COLA normalization (`sum(win^2) / hop`).
2. **RMS Capsule Balancing:** Slow EMA (`0.995 / 0.005`) normalizes capsule gain mismatch (`[0.5, 2.0]`) before spatial scoring.
3. **Combined IPD + ILD Spatial Cue:**
   - **ILD:** `(pL - pR) / (pL + pR)` across all frequency bins.
   - **IPD:** `Im(L * conj(R)) / sqrt(pL * pR)` over `180–3500 Hz` (where mic spacing does not alias phase).
   - **Score & Smoothing:** `score = 1.4 * ILD + 2.2 * IPD`, 3-bin frequency smoothing `[0.25, 0.50, 0.25]`, sigmoid mask `M_L = sigmoid(sharpness * score)` with temporal EMA (`alpha = 0.45`), clamped to `[0.01, 0.99]` (`-40 dB` max suppression).
4. **Per-Capsule Synthesis:** Applies `M_L` directly to `L` (`irfft(L * M_L)`) and `M_R = 1 - M_L` directly to `R` (`irfft(R * M_R)`) to combine capsule directivity with spatial masking.
5. **Independent Auto-Level AGC (`Auto-Level L & R`):**
   - Tracks `rms_l` and `rms_r` independently (`agc_target_rms = 0.08`, `agc_alpha = 0.025`, `agc_noise_gate = 0.002`, gain clamped to `[0.25, 8.0]`) so a louder device (e.g. Phone) does not overshadow a quieter device (e.g. Tablet) before applying user `Output Gain` + `tanh` soft limiting.
6. **GUI Modes:** `Split L / R`, `Left Only (Phone)`, `Right Only (Tablet)`, `Raw Mix (Bypass)`, `Swap Mic Left/Right`, `Auto-Level L & R`, `Separation Sharpness` (`1.0–20.0`, default `8.0`), and `Output Gain` (`0.5–5.0`).

### Run Locally
```powershell
python scripts/85_local_stereo_room_sep.py
```

---

## 4. Remote Single-Mic Neural Server (`scripts/84_live_room_sep_server.py`)

Wraps `CausalOverlapNeuralSeparator` (`speechbrain/sepformer-whamr`, `8 kHz` model rate, `1.6 s` causal context, `0.25 s` hop) in an `aiohttp` HTTP/WebSocket server with an optional `cloudflared` HTTPS tunnel (`--tunnel`).

- **Browser Capture & Playout:** Requests `16 kHz` `AudioContext` (with continuous fractional linear resampling fallback), sends `250 ms` (`4000`-sample) `Int16` PCM frames, and uses a `350 ms` jitter buffer with a `Raw Mic (Bypass)` mode alongside `Split L / R`, `Voice 1 Only`, and `Voice 2 Only`.
- **Observed Limitations in Real Rooms:** On Kaggle T4 (`~164 ms` per `250 ms` hop), end-to-end latency with network RTT + `1056 ms` playout buffer exceeded `1.5 s`, and single-channel `8 kHz` `SepFormer` exhibited room-reverb warbling when separating loudspeaker playback. Some ISP DNS resolvers also fail to resolve `*.trycloudflare.com` unless Cloudflare `1.1.1.1` Secure DNS is enabled in the browser.

### Run on Kaggle (T4 GPU)
```python
!python -u scripts/84_live_room_sep_server.py --sep-preset whamr --device cuda:0 --tunnel
```

---

## 5. Verification

Run both unit/integration test suites:
```powershell
python -m unittest tests/test_local_stereo_room_sep.py tests/test_live_room_sep_server.py -v
```
