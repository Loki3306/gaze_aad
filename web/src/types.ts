export type AppMode = "synthetic" | "live_room" | "replay";

export type PageTab = "overview" | "signals" | "trials" | "room";

export type AudioMonitorMode = "mute" | "enhanced" | "raw_mix";

export type SwitchState = "WARMING" | "LOCKED" | "SWITCHING" | "FROZEN_SILENCE";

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
    spk_vad?: boolean[];
    gammatone_8band: number[][]; // [2][8]
    sep_mode: string;
    ab_monitor?: AudioMonitorMode;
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
    backend?: string;
    switch_state?: SwitchState;
    changepoint_prob?: number;
    vad_frozen?: boolean;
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
    t_switch_sec?: number | null;
    loading_trial?: string | null;
    playing: boolean;
    t_trial_sec: number;
    duration_sec: number;
    available_trials?: string[];
  };
}

export interface ReplayTrialItem {
  trial_id: string;
  fold: number;
  cached: boolean;
  is_switch: boolean;
}

export interface ReplayBundle {
  trial_id: string;
  fold: number;
  target_slot: number;
  t_switch_sec?: number | null;
  sep_mode: string;
  duration_sec: number;
  fps: number;
  available_trials?: string[];
  frames: TelemetryFrame[];
}

export interface BenchmarkMetricSet {
  n_windows: number;
  n_trials: number;
  acc_4way_10s: number;
  acc_4way_30s: number;
  acc_2way_10s: number;
  acc_2way_30s: number;
}

export interface BenchmarkRegime {
  regime: string;
  n_eval_windows: number;
  n_eval_trials: number;
  eeg_only: Record<string, BenchmarkMetricSet>;
  multimodal_v2: Record<string, BenchmarkMetricSet>;
  elapsed_sec?: number;
}

export interface RealtimeArmMetrics {
  n_trials: number;
  n_boosted: number;
  hop_acc_mean: number;
  first_boost_mean_ms: number;
  seg_1s_gain_mean_db: number;
  post_boost_gain_mean_db: number;
  global_20s_gain_mean_db: number;
  sep_p50_mean_ms: number;
  aad_p50_mean_ms: number;
  aad_p99_mean_ms: number;
  e2e_audio_p50_mean_ms: number;
}

export interface BenchmarkSummary {
  loto_loso_dd: {
    seeds: number[];
    loso_group_size: number;
    regimes: Record<string, BenchmarkRegime>;
    elapsed_sec?: number;
  } | null;
  realtime_steady: Record<string, RealtimeArmMetrics> | null;
}
