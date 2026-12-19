import type {
  SequenceSummary,
  SessionAnalytics,
  SessionState,
  TrackerConfig,
} from "./types";

export const API_BASE =
  process.env.NEXT_PUBLIC_API_URL?.replace(/\/$/, "") ?? "http://127.0.0.1:8000";

async function request<T>(path: string, init?: RequestInit): Promise<T> {
  const response = await fetch(`${API_BASE}${path}`, {
    ...init,
    headers: {
      ...(init?.body instanceof FormData ? {} : { "Content-Type": "application/json" }),
      ...init?.headers,
    },
    cache: "no-store",
  });
  if (!response.ok) {
    const detail = await response.text();
    throw new Error(detail || `Request failed: ${response.status}`);
  }
  return (await response.json()) as T;
}

export function frameUrl(sessionId: string, frameIndex: number, stamp: string): string {
  return `${API_BASE}/api/sessions/${sessionId}/frame/${frameIndex}?annotated=true&v=${stamp}`;
}

export const api = {
  health: () => request<{ status: string; service: string; version: string }>("/api/health"),
  sequences: () => request<SequenceSummary[]>("/api/sequences"),
  createSession: (sequenceId: string, config?: TrackerConfig) =>
    request<SessionState>("/api/sessions", {
      method: "POST",
      body: JSON.stringify({ sequence_id: sequenceId, config }),
    }),
  step: (sessionId: string, delta: number) =>
    request<SessionState>(`/api/sessions/${sessionId}/step?delta=${delta}`, {
      method: "POST",
    }),
  seek: (sessionId: string, frameIndex: number) =>
    request<SessionState>(`/api/sessions/${sessionId}/seek`, {
      method: "POST",
      body: JSON.stringify({ frame_index: frameIndex }),
    }),
  reset: (sessionId: string) =>
    request<SessionState>(`/api/sessions/${sessionId}/reset`, { method: "POST" }),
  updateConfig: (sessionId: string, config: TrackerConfig) =>
    request<SessionState>(`/api/sessions/${sessionId}/config`, {
      method: "PATCH",
      body: JSON.stringify(config),
    }),
  analytics: (sessionId: string) =>
    request<SessionAnalytics>(`/api/sessions/${sessionId}/analytics`),
  upload: async (files: FileList) => {
    const body = new FormData();
    Array.from(files).forEach((file) => body.append("files", file));
    return request<SequenceSummary>("/api/uploads", { method: "POST", body });
  },
};
