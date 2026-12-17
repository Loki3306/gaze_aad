export type AppMode = "synthetic" | "live_room" | "replay";

export type AudioMonitorMode = "mute" | "enhanced" | "raw_mix";

export type MaestroTrialId =
  | "S02/eval_007"
  | "S04/eval_016"
  | "S06/eval_027"
  | "S09/eval_002"
  | "S13/eval_014";

export interface TelemetryFrame {
  v: number;
  seq: number;
  t_sec: number;
  mode: AppMode;
  phase: string;
  head: {
    quat: [number, number, number, number]; // [w, x, y, z]
    euler_deg: [number, number, number]; // [yaw, pitch, roll]
    omega_dps: [number, number, number];
    accel_mps2: [number, number, number];
  };
  gaze: {
    xyz: [number, number, number];
    az_deg: number;
    el_deg: number;
    world_az_deg: number;
    valid: boolean;
    pupil_mm: number;
  };
  eeg: {
    channels: string[];
    samples_64hz: number[][]; // [6][N]
    enabled: boolean;
  };
  audio: {
    est_az_deg: number[];
    spk_rms: number[];
    gammatone_8band: number[][]; // [2][8]
    sep_mode: string;
    audio_active: boolean;
    audio_error: string | null;
  };
  aad: {
    s_ea: number[];
    s_gaze: number[];
    s_imu: number[];
    alpha_gaze: number;
    alpha_imu: number;
    probs: number[];
    margin: number;
    active_spk: number;
    gains_db: number[];
    mod_enabled: { eeg: boolean; gaze: boolean; imu: boolean };
  };
  latency: {
    sep_ms: number;
    dsp_ms: number;
    nn_ms: number;
    e2e_ms: number;
  };
  replay?: {
    trial_id: string | null;
    fold: number | null;
    target_slot: number;
    playing: boolean;
    t_trial_sec: number;
    duration_sec: number;
    available_trials?: string[];
  };
}

export interface ReplayBundle {
  trial_id: string;
  fold: number;
  target_slot: number;
  sep_mode: string;
  duration_sec: number;
  fps: number;
  available_trials?: string[];
  frames: TelemetryFrame[];
}
