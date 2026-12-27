export type UploadPayload = {
  ratings: Array<{ title: string; year?: number; rating: number }>;
  watched: Array<{ title: string; year?: number }>;
  watchlist: Array<{ title: string; year?: number }>;
};

const API_BASE_URL =
  process.env.NEXT_PUBLIC_API_BASE_URL?.replace(/\/$/, "") ?? "http://localhost:8000";

async function requestJson<T>(path: string, init?: RequestInit): Promise<T> {
  const response = await fetch(`${API_BASE_URL}${path}`, {
    ...init,
    headers: {
      "Content-Type": "application/json",
      ...init?.headers,
    },
  });
  if (!response.ok) {
    const body = await response.json().catch(() => null) as { detail?: string } | null;
    throw new Error(body?.detail ?? `Request failed (${response.status})`);
  }
  return response.json() as Promise<T>;
}

export type Session = {
  id: string;
  status: string;
  error: string | null;
  model_version: string | null;
  created_at: string;
  updated_at: string;
};

export function createSession(): Promise<Session> {
  return requestJson<Session>("/sessions", { method: "POST" });
}

export function uploadNormalizedRows(sessionId: string, payload: UploadPayload) {
  return requestJson<{
    session: Session;
    counts: Record<string, number>;
    completed: boolean;
  }>(`/sessions/${sessionId}/ratings`, {
    method: "POST",
    body: JSON.stringify(payload),
  });
}
