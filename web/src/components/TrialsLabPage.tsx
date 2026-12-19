import React, { useMemo, useState } from "react";
import { BenchmarkSummary, ReplayTrialItem } from "../types";

interface TrialsLabPageProps {
  trials: ReplayTrialItem[];
  currentTrialId: string;
  benchmarks: BenchmarkSummary | null;
  onPlayTrial: (trialId: string, tSwitchSec?: number) => void;
}

const pct = (v: number | undefined | null) =>
  v === undefined || v === null ? "-" : `${(v * 100).toFixed(1)}%`;

export const TrialsLabPage: React.FC<TrialsLabPageProps> = ({
  trials,
  currentTrialId,
  benchmarks,
  onPlayTrial,
}) => {
  const [search, setSearch] = useState("");
  const [subjectFilter, setSubjectFilter] = useState("ALL");
  const [foldFilter, setFoldFilter] = useState("ALL");
  const [cachedOnly, setCachedOnly] = useState(false);

  const [trialA, setTrialA] = useState("S02/eval_007");
  const [trialB, setTrialB] = useState("S04/eval_016");
  const [tSwitchSec, setTSwitchSec] = useState(15);

  const subjects = useMemo(() => {
    const s = new Set<string>();
    for (const t of trials) {
      if (t.is_switch) continue;
      const prefix = t.trial_id.split("/")[0];
      if (prefix) s.add(prefix);
    }
    return Array.from(s).sort();
  }, [trials]);

  const baseTrials = useMemo(() => trials.filter((t) => !t.is_switch), [trials]);

  const filtered = useMemo(() => {
    const q = search.trim().toLowerCase();
    return trials.filter((t) => {
      if (cachedOnly && !t.cached) return false;
      if (foldFilter !== "ALL" && String(t.fold) !== foldFilter) return false;
      if (subjectFilter !== "ALL") {
        if (!t.trial_id.includes(subjectFilter)) return false;
      }
      if (q && !t.trial_id.toLowerCase().includes(q)) return false;
      return true;
    });
  }, [trials, search, subjectFilter, foldFilter, cachedOnly]);

  const launchSwitch = () => {
    const a = trialA.trim();
    const b = trialB.trim();
    if (!a || !b) return;
    onPlayTrial(`SWITCH::${a}__TO__${b}`, tSwitchSec);
  };

  const lotoRegimes = benchmarks?.loto_loso_dd?.regimes ?? null;
  const rtArms = benchmarks?.realtime_steady ?? null;

  return (
    <div className="page-grid-2">
      {/* Left: 1,602-Trial Explorer */}
      <div className="card card-fill">
        <div className="card-title">
          <span>MAESTRO Trial Explorer</span>
          <span className="mono">
            {filtered.length} / {trials.length} trials
          </span>
        </div>

        <div className="lab-filter-row">
          <input
            type="text"
            className="text-input mono"
            placeholder="Search S01..S20 / eval_001..080 / SWITCH..."
            value={search}
            onChange={(e) => setSearch(e.target.value)}
          />
          <select
            className="select-input mono"
            value={subjectFilter}
            onChange={(e) => setSubjectFilter(e.target.value)}
          >
            <option value="ALL">All Subj</option>
            {subjects.map((s) => (
              <option key={s} value={s}>
                {s}
              </option>
            ))}
          </select>
          <select
            className="select-input mono"
            value={foldFilter}
            onChange={(e) => setFoldFilter(e.target.value)}
          >
            <option value="ALL">All Folds</option>
            {[0, 1, 2, 3, 4].map((f) => (
              <option key={f} value={String(f)}>
                Fold {f}
              </option>
            ))}
          </select>
          <button
            type="button"
            className={`btn ${cachedOnly ? "sage" : ""}`}
            style={{ whiteSpace: "nowrap", fontSize: "0.69rem", padding: "3px 8px" }}
            onClick={() => setCachedOnly((v) => !v)}
          >
            {cachedOnly ? "Cached ✓" : "Cached Only"}
          </button>
        </div>

        <div className="trial-scroll-list">
          {filtered.length === 0 ? (
            <div className="mono" style={{ fontSize: "0.72rem", color: "var(--mut)", padding: 12 }}>
              No trials match filters. Enter Replay mode or widen your search.
            </div>
          ) : (
            filtered.map((t) => {
              const isCur = t.trial_id === currentTrialId;
              return (
                <div key={t.trial_id} className={`trial-row ${isCur ? "active" : ""}`}>
                  <div style={{ minWidth: 0, flex: 1 }}>
                    <div
                      className="mono"
                      style={{
                        fontSize: "0.72rem",
                        fontWeight: isCur ? 700 : 500,
                        overflow: "hidden",
                        textOverflow: "ellipsis",
                        whiteSpace: "nowrap",
                      }}
                    >
                      {t.trial_id}
                    </div>
                    <div style={{ display: "flex", gap: 4, marginTop: 2 }}>
                      <span className="badge mono">F{t.fold}</span>
                      <span className={`badge mono ${t.cached ? "badge-cached" : "badge-hf"}`}>
                        {t.cached ? "CACHED" : "HF"}
                      </span>
                      {t.is_switch && <span className="badge mono badge-switch">SWITCH</span>}
                    </div>
                  </div>
                  <button
                    type="button"
                    className={`btn ${isCur ? "active" : "sage"}`}
                    style={{ fontSize: "0.68rem", padding: "3px 10px", flexShrink: 0 }}
                    onClick={() => onPlayTrial(t.trial_id)}
                  >
                    {isCur ? "Playing" : "Play"}
                  </button>
                </div>
              );
            })
          )}
        </div>
      </div>

      {/* Right: Switch Builder + Benchmark Summary */}
      <div className="min-h-0" style={{ display: "grid", gridTemplateRows: "auto 1fr", gap: 8 }}>
        <div className="card">
          <div className="card-title">
            <span>Custom A → B Attention-Switch Builder</span>
            <span className="mono">50ms crossfade</span>
          </div>

          <datalist id="lab-base-trials">
            {baseTrials.map((t) => (
              <option key={t.trial_id} value={t.trial_id} />
            ))}
          </datalist>

          <div className="ctrl-row">
            <div style={{ display: "flex", flexDirection: "column", gap: 2 }}>
              <span style={{ fontSize: "0.68rem", color: "var(--mut)", fontWeight: 600 }}>
                Trial A (Pre-Switch · S1)
              </span>
              <input
                list="lab-base-trials"
                className="text-input mono"
                value={trialA}
                onChange={(e) => setTrialA(e.target.value)}
              />
            </div>
            <div style={{ display: "flex", flexDirection: "column", gap: 2 }}>
              <span style={{ fontSize: "0.68rem", color: "var(--mut)", fontWeight: 600 }}>
                Trial B (Post-Switch · S2)
              </span>
              <input
                list="lab-base-trials"
                className="text-input mono"
                value={trialB}
                onChange={(e) => setTrialB(e.target.value)}
              />
            </div>
          </div>

          <div style={{ display: "flex", alignItems: "center", gap: 10 }}>
            <div className="slider-box" style={{ flex: 1 }}>
              <label>
                <span>Switch Timestamp (t_switch_sec)</span>
                <span className="mono">{tSwitchSec.toFixed(1)} s</span>
              </label>
              <input
                type="range"
                min={5}
                max={25}
                step={0.5}
                value={tSwitchSec}
                onChange={(e) => setTSwitchSec(Number(e.target.value))}
              />
            </div>
            <button
              type="button"
              className="btn sage"
              style={{ fontWeight: 600, padding: "6px 14px", whiteSpace: "nowrap" }}
              onClick={launchSwitch}
            >
              Launch Switch ↗
            </button>
          </div>
        </div>

        <div className="card card-fill" style={{ overflowY: "auto" }}>
          <div className="card-title">
            <span>V2 Benchmark Summary</span>
            <span className="mono">LOTO · LOSO · DD-LOSO · RT SepFormer</span>
          </div>

          <div style={{ fontSize: "0.68rem", fontWeight: 600, color: "var(--mut)" }}>
            Offline Cross-Validation Accuracy (4-way / 2-way · Multimodal V2)
          </div>
          {lotoRegimes ? (
            <table className="bench-table mono">
              <thead>
                <tr>
                  <th>Regime</th>
                  <th>N (win/tr)</th>
                  <th>2s</th>
                  <th>5s</th>
                  <th>10s</th>
                  <th>30s</th>
                </tr>
              </thead>
              <tbody>
                {(["loto", "loso", "dd_loso"] as const).map((rk) => {
                  const r = lotoRegimes[rk];
                  if (!r) return null;
                  const mm = r.multimodal_v2;
                  const e10 = r.eeg_only?.["640"];
                  return (
                    <React.Fragment key={rk}>
                      <tr>
                        <td style={{ fontWeight: 700 }}>{rk.toUpperCase()}</td>
                        <td>
                          {r.n_eval_windows}/{r.n_eval_trials}
                        </td>
                        <td>
                          {pct(mm?.["128"]?.acc_4way_10s)} / {pct(mm?.["128"]?.acc_2way_10s)}
                        </td>
                        <td>
                          {pct(mm?.["320"]?.acc_4way_10s)} / {pct(mm?.["320"]?.acc_2way_10s)}
                        </td>
                        <td>
                          {pct(mm?.["640"]?.acc_4way_10s)} / {pct(mm?.["640"]?.acc_2way_10s)}
                        </td>
                        <td>
                          <b>{pct(mm?.["640"]?.acc_4way_30s)}</b> / <b>{pct(mm?.["640"]?.acc_2way_30s)}</b>
                        </td>
                      </tr>
                      {e10 && (
                        <tr style={{ color: "var(--mut)", fontSize: "0.64rem" }}>
                          <td style={{ paddingLeft: 10 }}>↳ EEG-Only</td>
                          <td>10s / 30s</td>
                          <td>-</td>
                          <td>-</td>
                          <td>
                            {pct(e10.acc_4way_10s)} / {pct(e10.acc_2way_10s)}
                          </td>
                          <td>
                            {pct(e10.acc_4way_30s)} / {pct(e10.acc_2way_30s)}
                          </td>
                        </tr>
                      )}
                    </React.Fragment>
                  );
                })}
              </tbody>
            </table>
          ) : (
            <div className="mono" style={{ fontSize: "0.70rem", color: "var(--mut)" }}>
              No offline benchmark summary loaded from /api/benchmarks.
            </div>
          )}

          <div style={{ fontSize: "0.68rem", fontWeight: 600, color: "var(--mut)", marginTop: 6 }}>
            Real-Time Causal SepFormer E2E (10 Trials Steady)
          </div>
          {rtArms ? (
            <table className="bench-table mono">
              <thead>
                <tr>
                  <th>Arm</th>
                  <th>Hop Acc</th>
                  <th>1st Boost</th>
                  <th>Post ΔSI-SDR</th>
                  <th>SEP p50</th>
                  <th>AAD p50</th>
                  <th>E2E p50</th>
                </tr>
              </thead>
              <tbody>
                {(["baseline", "v2", "bocpd", "gru"] as const).map((ak) => {
                  const a = rtArms[ak];
                  if (!a) return null;
                  return (
                    <tr key={ak}>
                      <td style={{ fontWeight: 700 }}>{ak.toUpperCase()}</td>
                      <td>{pct(a.hop_acc_mean)}</td>
                      <td>{a.first_boost_mean_ms.toFixed(0)}ms</td>
                      <td>
                        <b>
                          {a.post_boost_gain_mean_db >= 0 ? "+" : ""}
                          {a.post_boost_gain_mean_db.toFixed(2)} dB
                        </b>
                      </td>
                      <td>{a.sep_p50_mean_ms.toFixed(1)}ms</td>
                      <td>{a.aad_p50_mean_ms.toFixed(1)}ms</td>
                      <td>{a.e2e_audio_p50_mean_ms.toFixed(0)}ms</td>
                    </tr>
                  );
                })}
              </tbody>
            </table>
          ) : (
            <div className="mono" style={{ fontSize: "0.70rem", color: "var(--mut)" }}>
              No real-time E2E summary loaded from /api/benchmarks.
            </div>
          )}
        </div>
      </div>
    </div>
  );
};
