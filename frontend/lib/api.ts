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

export type MatchCandidate = {
  tmdb_id: number;
  title: string;
  original_title: string | null;
  year: number | null;
  overview: string | null;
  poster_path: string | null;
  vote_average: number | null;
  vote_count: number | null;
};

export type MatchItem = {
  film_id: number;
  title: string;
  year: number | null;
  rating: number | null;
  status: string;
  candidates: MatchCandidate[];
};

export type MatchesResponse = {
  session: Session;
  counts: Record<string, number>;
  items: MatchItem[];
  unsupported_items: MatchItem[];
};

export type RecommendationReason = {
  kind: "feature" | "neighbour" | "rated" | "prior" | "cf";
  label: string;
  detail: string | null;
  weight: number | null;
};

export type RecommendationItem = {
  tmdb_id: number;
  position: number;
  title: string;
  year: number | null;
  score: number;
  confidence_low: number | null;
  confidence_high: number | null;
  display_percent: number;
  reasons: RecommendationReason[];
  feedback: "seen" | "not_interested" | null;
  feedback_rating: number | null;
  film_metadata: Record<string, unknown>;
};

export type RecommendationsResponse = {
  session_id: string;
  status: string;
  run_id: string | null;
  model_version: string | null;
  generated_at: string | null;
  calibration_note: string | null;
  items: RecommendationItem[];
};

export type FeedbackResponse = {
  tmdb_id: number;
  action: "seen" | "not_interested";
  rating: number | null;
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

export function getSession(sessionId: string): Promise<Session> {
  return requestJson<Session>(`/sessions/${sessionId}`);
}

export function getMatches(sessionId: string): Promise<MatchesResponse> {
  return requestJson<MatchesResponse>(`/sessions/${sessionId}/matches`);
}

export function searchMatchCandidates(
  sessionId: string,
  filmId: number,
  query: string,
): Promise<MatchesResponse> {
  return requestJson<MatchesResponse>(`/sessions/${sessionId}/matches/search`, {
    method: "POST",
    body: JSON.stringify({ film_id: filmId, query }),
  });
}

export function ignoreMatch(
  sessionId: string,
  filmId: number,
): Promise<MatchesResponse> {
  return requestJson<MatchesResponse>(`/sessions/${sessionId}/matches/ignore`, {
    method: "POST",
    body: JSON.stringify({ film_id: filmId }),
  });
}

export function confirmMatches(
  sessionId: string,
  corrections: Array<{ film_id: number; tmdb_id: number }>,
): Promise<MatchesResponse> {
  return requestJson<MatchesResponse>(`/sessions/${sessionId}/matches`, {
    method: "POST",
    body: JSON.stringify({ corrections }),
  });
}

export function getRecommendations(
  sessionId: string,
): Promise<RecommendationsResponse> {
  return requestJson<RecommendationsResponse>(
    `/sessions/${sessionId}/recommendations`,
  );
}

export function submitFeedback(
  sessionId: string,
  tmdbId: number,
  action: "seen" | "not_interested",
  rating?: number,
): Promise<FeedbackResponse> {
  return requestJson<FeedbackResponse>(
    `/sessions/${sessionId}/feedback`,
    {
      method: "POST",
      body: JSON.stringify({
        tmdb_id: tmdbId,
        action,
        ...(rating === undefined ? {} : { rating }),
      }),
    },
  );
}
