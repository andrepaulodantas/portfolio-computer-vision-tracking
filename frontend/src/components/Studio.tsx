"use client";

import { useCallback, useEffect, useMemo, useRef, useState } from "react";

import { FpsChart } from "@/components/FpsChart";
import { api, frameUrl } from "@/lib/api";
import type {
  SequenceSummary,
  SessionAnalytics,
  SessionState,
  TrackerConfig,
  ZoneDefinition,
} from "@/lib/types";

const DEFAULT_CONFIG: TrackerConfig = {
  confidence_threshold: 0.45,
  iou_threshold: 0.3,
  max_age: 12,
  min_hits: 2,
  show_trails: true,
  show_zones: true,
  show_labels: true,
  zones: null,
};

function cloneZones(zones: ZoneDefinition[]): ZoneDefinition[] {
  return zones.map((zone) => ({
    ...zone,
    points: zone.points.map((point) => ({ ...point })),
  }));
}

export function Studio() {
  const [sequences, setSequences] = useState<SequenceSummary[]>([]);
  const [sequenceId, setSequenceId] = useState("urban-intersection");
  const [session, setSession] = useState<SessionState | null>(null);
  const [analytics, setAnalytics] = useState<SessionAnalytics | null>(null);
  const [config, setConfig] = useState<TrackerConfig>(DEFAULT_CONFIG);
  const [zones, setZones] = useState<ZoneDefinition[]>([]);
  const [playing, setPlaying] = useState(false);
  const [status, setStatus] = useState("Connecting to TrackSight API");
  const [error, setError] = useState<string | null>(null);
  const [selectedTrack, setSelectedTrack] = useState<number | null>(null);
  const [busy, setBusy] = useState(false);
  const fileRef = useRef<HTMLInputElement>(null);
  const configTimer = useRef<number | null>(null);

  const selectedSequence = useMemo(
    () => sequences.find((item) => item.sequence_id === sequenceId) ?? null,
    [sequences, sequenceId],
  );

  const refreshAnalytics = useCallback(async (sessionId: string) => {
    const payload = await api.analytics(sessionId);
    setAnalytics(payload);
  }, []);

  const openSession = useCallback(
    async (nextSequenceId: string, nextZones: ZoneDefinition[]) => {
      setBusy(true);
      setError(null);
      setPlaying(false);
      try {
        const created = await api.createSession(nextSequenceId, {
          ...DEFAULT_CONFIG,
          zones: nextZones,
        });
        setSession(created);
        setConfig(created.config);
        setZones(cloneZones(nextZones));
        await refreshAnalytics(created.session_id);
        const mid = Math.min(44, created.frame_count - 1);
        const sought = await api.seek(created.session_id, mid);
        setSession(sought);
        await refreshAnalytics(created.session_id);
        setStatus("Live tracking session ready");
      } catch (err) {
        setError(err instanceof Error ? err.message : "Unable to open session");
      } finally {
        setBusy(false);
      }
    },
    [refreshAnalytics],
  );

  useEffect(() => {
    let cancelled = false;
    async function boot() {
      try {
        await api.health();
        const catalog = await api.sequences();
        if (cancelled) return;
        setSequences(catalog);
        const initial = catalog.find((item) => item.sequence_id === "urban-intersection") ?? catalog[0];
        if (!initial) {
          setError("No sequences available");
          return;
        }
        setSequenceId(initial.sequence_id);
        await openSession(initial.sequence_id, initial.default_zones);
      } catch (err) {
        if (!cancelled) {
          setError(err instanceof Error ? err.message : "API unavailable");
          setStatus("Backend offline");
        }
      }
    }
    void boot();
    return () => {
      cancelled = true;
    };
  }, [openSession]);

  useEffect(() => {
    if (!playing || !session) return;
    const interval = window.setInterval(async () => {
      try {
        const next = await api.step(session.session_id, 1);
        setSession(next);
        await refreshAnalytics(session.session_id);
        if (next.frame_index >= next.frame_count - 1) {
          setPlaying(false);
        }
      } catch (err) {
        setPlaying(false);
        setError(err instanceof Error ? err.message : "Playback failed");
      }
    }, Math.max(70, 1000 / Math.max(session.fps, 1)));
    return () => window.clearInterval(interval);
  }, [playing, session, refreshAnalytics]);

  const applyConfig = useCallback(
    (next: TrackerConfig, nextZones: ZoneDefinition[]) => {
      setConfig(next);
      if (!session) return;
      if (configTimer.current) window.clearTimeout(configTimer.current);
      configTimer.current = window.setTimeout(async () => {
        try {
          const updated = await api.updateConfig(session.session_id, {
            ...next,
            zones: nextZones,
          });
          setSession(updated);
          await refreshAnalytics(session.session_id);
        } catch (err) {
          setError(err instanceof Error ? err.message : "Unable to update tracker");
        }
      }, 180);
    },
    [refreshAnalytics, session],
  );

  async function handleSequenceChange(nextId: string) {
    const next = sequences.find((item) => item.sequence_id === nextId);
    if (!next) return;
    setSequenceId(nextId);
    await openSession(nextId, next.default_zones);
  }

  async function handleSeek(frameIndex: number) {
    if (!session) return;
    const next = await api.seek(session.session_id, frameIndex);
    setSession(next);
    await refreshAnalytics(session.session_id);
  }

  async function handleStep(delta: number) {
    if (!session) return;
    const next = await api.step(session.session_id, delta);
    setSession(next);
    await refreshAnalytics(session.session_id);
  }

  async function handleUpload(files: FileList | null) {
    if (!files || files.length === 0) return;
    setBusy(true);
    try {
      const uploaded = await api.upload(files);
      const catalog = await api.sequences();
      setSequences(catalog);
      setSequenceId(uploaded.sequence_id);
      await openSession(uploaded.sequence_id, uploaded.default_zones);
    } catch (err) {
      setError(err instanceof Error ? err.message : "Upload failed");
    } finally {
      setBusy(false);
    }
  }

  function updateZonePoint(zoneId: string, axis: "x" | "y", value: number) {
    const nextZones = zones.map((zone) => {
      if (zone.zone_id !== zoneId) return zone;
      if (zone.kind === "counting_line") {
        return {
          ...zone,
          points: zone.points.map((point) => ({ ...point, [axis]: value })),
        };
      }
      return zone;
    });
    setZones(nextZones);
    applyConfig(config, nextZones);
  }

  const stamp = session
    ? `${session.frame_index}-${session.config.confidence_threshold}-${session.config.iou_threshold}-${session.telemetry.track_count}`
    : "idle";
  const selectedAnalytics = analytics?.tracks.find((track) => track.track_id === selectedTrack);
  const classEntries = Object.entries(analytics?.class_distribution ?? {});
  const maxClass = Math.max(1, ...classEntries.map(([, count]) => count));

  return (
    <div className="min-h-screen px-4 py-3 text-slate-100">
      <header className="mb-3 flex items-center justify-between rounded-2xl border border-white/10 bg-slate-950/70 px-4 py-2 shadow-[0_0_40px_rgba(8,47,73,0.35)]">
        <div>
          <p className="text-[11px] uppercase tracking-[0.28em] text-cyan-300">Computer Vision Studio</p>
          <h1 className="text-xl font-semibold tracking-tight">TrackSight</h1>
          <p className="text-sm text-slate-400">
            Real-time multi-object tracking and scene analytics by André Paulo Dantas de Araújo
          </p>
        </div>
        <div className="flex items-center gap-3 text-sm">
          <span className="rounded-full border border-emerald-400/30 bg-emerald-400/10 px-3 py-1 text-emerald-300">
            {status}
          </span>
          <span className="rounded-full border border-white/10 px-3 py-1 font-mono text-slate-300">
            {session ? `${session.telemetry.fps.toFixed(1)} FPS` : "-- FPS"}
          </span>
        </div>
      </header>

      {error ? (
        <div className="mb-4 rounded-xl border border-rose-400/30 bg-rose-500/10 px-4 py-3 text-sm text-rose-200">
          {error}
        </div>
      ) : null}

      <div className="grid grid-cols-[260px_minmax(0,1fr)_300px] gap-3">
        <aside className="space-y-3">
          <section className="rounded-2xl border border-white/10 bg-slate-950/70 p-3">
            <h2 className="mb-3 text-xs uppercase tracking-[0.2em] text-slate-400">Sequences</h2>
            <div className="space-y-2">
              {sequences.map((item) => (
                <button
                  key={item.sequence_id}
                  type="button"
                  onClick={() => void handleSequenceChange(item.sequence_id)}
                  className={`w-full rounded-xl border px-3 py-2 text-left transition ${
                    item.sequence_id === sequenceId
                      ? "border-cyan-400/50 bg-cyan-400/10"
                      : "border-white/10 bg-white/5 hover:border-white/20"
                  }`}
                >
                  <div className="text-sm font-medium">{item.name}</div>
                  <div className="text-xs text-slate-400">{item.description}</div>
                </button>
              ))}
            </div>
            <button
              type="button"
              onClick={() => fileRef.current?.click()}
              className="mt-3 w-full rounded-xl border border-amber-300/30 bg-amber-300/10 px-3 py-2 text-sm text-amber-200"
            >
              Upload custom frames
            </button>
            <input
              ref={fileRef}
              type="file"
              accept="image/*"
              multiple
              className="hidden"
              onChange={(event) => void handleUpload(event.target.files)}
            />
          </section>

          <section className="rounded-2xl border border-white/10 bg-slate-950/70 p-3">
            <h2 className="mb-3 text-xs uppercase tracking-[0.2em] text-slate-400">Tracker Controls</h2>
            <label className="mb-3 block text-sm">
              Confidence {config.confidence_threshold.toFixed(2)}
              <input
                type="range"
                min={0.1}
                max={0.9}
                step={0.01}
                value={config.confidence_threshold}
                onChange={(event) =>
                  applyConfig(
                    { ...config, confidence_threshold: Number(event.target.value) },
                    zones,
                  )
                }
                className="mt-1 w-full"
              />
            </label>
            <label className="mb-3 block text-sm">
              IoU association {config.iou_threshold.toFixed(2)}
              <input
                type="range"
                min={0.1}
                max={0.8}
                step={0.01}
                value={config.iou_threshold}
                onChange={(event) =>
                  applyConfig({ ...config, iou_threshold: Number(event.target.value) }, zones)
                }
                className="mt-1 w-full"
              />
            </label>
            <div className="space-y-2 text-sm">
              {(
                [
                  ["show_trails", "Motion trails"],
                  ["show_zones", "ROI and count lines"],
                  ["show_labels", "Track labels"],
                ] as const
              ).map(([key, label]) => (
                <label key={key} className="flex items-center justify-between">
                  <span>{label}</span>
                  <input
                    type="checkbox"
                    checked={config[key]}
                    onChange={(event) =>
                      applyConfig({ ...config, [key]: event.target.checked }, zones)
                    }
                  />
                </label>
              ))}
            </div>
          </section>

          <section className="rounded-2xl border border-white/10 bg-slate-950/70 p-3">
            <h2 className="mb-3 text-xs uppercase tracking-[0.2em] text-slate-400">Counting Zones</h2>
            {zones.length === 0 ? (
              <p className="text-sm text-slate-400">Uploaded sequences start without default zones.</p>
            ) : (
              zones.map((zone) => (
                <div key={zone.zone_id} className="mb-3 rounded-xl border border-white/10 p-3">
                  <div className="text-sm font-medium">{zone.name}</div>
                  <div className="text-xs uppercase tracking-wide text-slate-400">{zone.kind}</div>
                  {zone.kind === "counting_line" ? (
                    <label className="mt-2 block text-xs text-slate-300">
                      Line position
                      <input
                        type="range"
                        min={80}
                        max={(selectedSequence?.width ?? 1280) - 80}
                        value={zone.points[0]?.x ?? 400}
                        onChange={(event) =>
                          updateZonePoint(zone.zone_id, "x", Number(event.target.value))
                        }
                        className="mt-1 w-full"
                      />
                    </label>
                  ) : (
                    <p className="mt-2 text-xs text-slate-400">
                      Intrusion polygon with {zone.points.length} vertices.
                    </p>
                  )}
                </div>
              ))
            )}
          </section>
        </aside>

        <main className="space-y-3">
          <section className="overflow-hidden rounded-2xl border border-white/10 bg-black shadow-[0_20px_80px_rgba(0,0,0,0.35)]">
            <div className="flex items-center justify-between border-b border-white/10 px-4 py-2 text-sm text-slate-300">
              <span>{selectedSequence?.name ?? "Sequence"}</span>
              <span className="font-mono">
                Frame {(session?.frame_index ?? 0) + 1} / {session?.frame_count ?? 0}
              </span>
            </div>
            <div className="relative bg-slate-950">
              {session ? (
                // eslint-disable-next-line @next/next/no-img-element
                <img
                  src={frameUrl(session.session_id, session.frame_index, stamp)}
                  alt="Annotated tracking frame"
                  className="block h-[430px] w-full object-contain"
                />
              ) : (
                <div className="flex h-[480px] items-center justify-center text-slate-500">
                  {busy ? "Preparing tracking session..." : "Waiting for frames"}
                </div>
              )}
            </div>
            <div className="flex items-center gap-3 px-4 py-3">
              <button
                type="button"
                onClick={() => void handleStep(-1)}
                className="rounded-lg border border-white/10 px-3 py-1.5 text-sm"
              >
                Prev
              </button>
              <button
                type="button"
                onClick={() => setPlaying((value) => !value)}
                className="rounded-lg bg-cyan-400 px-4 py-1.5 text-sm font-semibold text-slate-950"
              >
                {playing ? "Pause" : "Play"}
              </button>
              <button
                type="button"
                onClick={() => void handleStep(1)}
                className="rounded-lg border border-white/10 px-3 py-1.5 text-sm"
              >
                Next
              </button>
              <input
                type="range"
                min={0}
                max={Math.max((session?.frame_count ?? 1) - 1, 0)}
                value={session?.frame_index ?? 0}
                onChange={(event) => void handleSeek(Number(event.target.value))}
                className="flex-1"
              />
            </div>
          </section>

          <section className="rounded-2xl border border-white/10 bg-slate-950/70 p-4">
            <div className="mb-3 flex items-center justify-between">
              <h2 className="text-xs uppercase tracking-[0.2em] text-slate-400">Active Tracks</h2>
              <span className="text-xs text-slate-400">Select a row for dwell and speed details</span>
            </div>
            <div className="max-h-40 overflow-auto">
              <table className="w-full text-left text-sm">
                <thead className="text-xs uppercase tracking-wide text-slate-500">
                  <tr>
                    <th className="pb-2">ID</th>
                    <th className="pb-2">Class</th>
                    <th className="pb-2">Conf</th>
                    <th className="pb-2">Speed</th>
                    <th className="pb-2">Dwell</th>
                    <th className="pb-2">Zones</th>
                  </tr>
                </thead>
                <tbody>
                  {(session?.tracks ?? []).map((track) => (
                    <tr
                      key={track.track_id}
                      onClick={() => setSelectedTrack(track.track_id)}
                      className={`cursor-pointer border-t border-white/5 ${
                        selectedTrack === track.track_id ? "bg-cyan-400/10" : ""
                      }`}
                    >
                      <td className="py-1.5 font-mono">{track.track_id}</td>
                      <td className="py-1.5 capitalize">{track.class_name}</td>
                      <td className="py-1.5 font-mono">{track.confidence.toFixed(2)}</td>
                      <td className="py-1.5 font-mono">{track.speed_px.toFixed(1)} px/f</td>
                      <td className="py-1.5 font-mono">{track.dwell_seconds.toFixed(1)} s</td>
                      <td className="py-1.5 text-xs text-slate-400">
                        {track.in_zone_ids.join(", ") || "—"}
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </section>
        </main>

        <aside className="space-y-3">
          <section className="grid grid-cols-2 gap-3">
            {[
              ["Tracks", session?.telemetry.track_count ?? 0],
              ["Detections", session?.telemetry.detection_count ?? 0],
              ["ID switches", analytics?.id_switches ?? 0],
              ["Crossings", analytics?.total_line_crossings ?? 0],
              ["Intrusions", analytics?.total_intrusions ?? 0],
              ["Mean conf", (session?.telemetry.mean_confidence ?? 0).toFixed(2)],
            ].map(([label, value]) => (
              <div key={label} className="rounded-2xl border border-white/10 bg-slate-950/70 p-3">
                <div className="text-[11px] uppercase tracking-[0.18em] text-slate-500">{label}</div>
                <div className="mt-1 font-mono text-xl text-cyan-200">{value}</div>
              </div>
            ))}
          </section>

          <FpsChart values={analytics?.fps_history ?? []} label="Pipeline FPS" color="#22d3ee" />
          <FpsChart
            values={analytics?.confidence_history ?? []}
            label="Mean confidence"
            color="#f59e0b"
          />

          <section className="rounded-2xl border border-white/10 bg-slate-950/70 p-4">
            <h2 className="mb-3 text-xs uppercase tracking-[0.2em] text-slate-400">Class Distribution</h2>
            <div className="space-y-2">
              {classEntries.map(([name, count]) => (
                <div key={name}>
                  <div className="mb-1 flex justify-between text-xs capitalize text-slate-300">
                    <span>{name}</span>
                    <span>{count}</span>
                  </div>
                  <div className="h-2 rounded-full bg-white/5">
                    <div
                      className="h-2 rounded-full bg-cyan-400"
                      style={{ width: `${(count / maxClass) * 100}%` }}
                    />
                  </div>
                </div>
              ))}
            </div>
          </section>

          <section className="rounded-2xl border border-white/10 bg-slate-950/70 p-4">
            <h2 className="mb-3 text-xs uppercase tracking-[0.2em] text-slate-400">Track Inspector</h2>
            {selectedAnalytics ? (
              <dl className="space-y-2 text-sm">
                <div className="flex justify-between">
                  <dt className="text-slate-400">Track</dt>
                  <dd className="font-mono">
                    {selectedAnalytics.track_id} · {selectedAnalytics.class_name}
                  </dd>
                </div>
                <div className="flex justify-between">
                  <dt className="text-slate-400">Dwell</dt>
                  <dd className="font-mono">{selectedAnalytics.dwell_seconds.toFixed(2)} s</dd>
                </div>
                <div className="flex justify-between">
                  <dt className="text-slate-400">Mean speed</dt>
                  <dd className="font-mono">{selectedAnalytics.mean_speed_px.toFixed(2)} px/f</dd>
                </div>
                <div className="flex justify-between">
                  <dt className="text-slate-400">Path length</dt>
                  <dd className="font-mono">{selectedAnalytics.path_length_px.toFixed(1)} px</dd>
                </div>
                <div className="flex justify-between">
                  <dt className="text-slate-400">Velocity</dt>
                  <dd className="font-mono">
                    {selectedAnalytics.last_velocity.x.toFixed(1)},{" "}
                    {selectedAnalytics.last_velocity.y.toFixed(1)}
                  </dd>
                </div>
              </dl>
            ) : (
              <p className="text-sm text-slate-400">Select a track to inspect dwell time and motion.</p>
            )}
          </section>

          <section className="rounded-2xl border border-white/10 bg-slate-950/70 p-4">
            <h2 className="mb-3 text-xs uppercase tracking-[0.2em] text-slate-400">Recent Events</h2>
            <div className="space-y-2 text-sm">
              {(analytics?.recent_events ?? []).slice(-6).reverse().map((event, index) => (
                <div key={`${event.zone_id}-${event.track_id}-${index}`} className="rounded-lg bg-white/5 px-3 py-2">
                  <div className="font-medium">{event.zone_name}</div>
                  <div className="text-xs text-slate-400">
                    Frame {event.frame_index + 1} · Track {event.track_id} · {event.kind}
                  </div>
                </div>
              ))}
            </div>
          </section>
        </aside>
      </div>
    </div>
  );
}
