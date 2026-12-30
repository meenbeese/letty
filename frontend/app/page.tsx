"use client";

import {
  useEffect,
  useLayoutEffect,
  useRef,
  useState,
  useSyncExternalStore,
} from "react";
import {
  ArrowDownTrayIcon,
  ArrowTopRightOnSquareIcon,
  BookOpenIcon,
  CodeBracketIcon,
  Cog6ToothIcon,
  InformationCircleIcon,
  ShieldCheckIcon,
  XMarkIcon,
} from "@heroicons/react/24/outline";
import {
  confirmMatches,
  createSession,
  getBacktest,
  getMatches,
  getRecommendations,
  getSession,
  submitFeedback,
  uploadNormalizedRows,
  type BacktestResponse,
  type MatchCandidate,
  type MatchItem,
  type RecommendationItem,
  type Session,
} from "@/lib/api";
import { parseLetterboxdExport, type NormalizedExport } from "@/lib/letterboxd";
import {
  formatRuntime,
  formatVoteCount,
  friendlyReasons,
  recommendationDetails,
  recommendationMeta,
  recommendationOverview,
  recommendationsToCsv,
} from "@/lib/recommendations";

function formatMetric(value: number): string {
  return value.toFixed(3);
}

function candidateMatchScore(
  item: Pick<MatchItem, "year">,
  candidate: MatchCandidate,
): number {
  let score = 4;
  if (item.year !== null) {
    if (candidate.year === null) {
      score += 0;
    } else {
      const distance = Math.abs(candidate.year - item.year);
      if (distance === 0) score += 80;
      else if (distance === 1) score += 30;
      else score -= Math.min(40, 15 + 6 * (distance - 2));
    }
  }
  if (candidate.vote_average !== null && candidate.vote_average > 0) {
    score += 2.5 * candidate.vote_average;
  }
  if (candidate.vote_count !== null && candidate.vote_count > 0) {
    score += Math.min(20, 4 * Math.log10(candidate.vote_count + 1));
  }
  const overviewLength = candidate.overview?.trim().length ?? 0;
  if (overviewLength >= 80) score += 4;
  else if (overviewLength > 0) score += 2;
  if (candidate.poster_path) score += 1;
  return score;
}

function bestMatchCandidate(item: MatchItem): MatchCandidate | undefined {
  return [...item.candidates].sort((a, b) => {
    const scoreDifference =
      candidateMatchScore(item, b) - candidateMatchScore(item, a);
    if (scoreDifference !== 0) return scoreDifference;
    const yearDistance = (candidate: MatchCandidate) =>
      item.year !== null && candidate.year !== null
        ? Math.abs(candidate.year - item.year)
        : 999;
    const yearDifference = yearDistance(a) - yearDistance(b);
    if (yearDifference !== 0) return yearDifference;
    return (b.vote_count ?? 0) - (a.vote_count ?? 0) || a.tmdb_id - b.tmdb_id;
  })[0];
}

type ThemePreference = "system" | "light" | "dark";
const settingsChangeEvent = "letty-settings-change";
const eyebrowClass = "mb-4 text-sm font-medium text-muted";
const tmdbAttribution =
  "This product uses the TMDB API but is not endorsed or certified by TMDB.";
const buttonClass =
  "inline-flex min-h-11 items-center justify-center rounded-lg border border-accent bg-accent px-5 py-2.5 text-sm font-medium text-white transition-colors duration-150 hover:border-accent-dark hover:bg-accent-dark active:scale-[0.98] disabled:cursor-not-allowed disabled:opacity-45 dark:text-[#121411] dark:hover:border-[#a3c9aa] dark:hover:bg-[#a3c9aa]";

function subscribeToSettings(onChange: () => void) {
  window.addEventListener("storage", onChange);
  window.addEventListener(settingsChangeEvent, onChange);
  return () => {
    window.removeEventListener("storage", onChange);
    window.removeEventListener(settingsChangeEvent, onChange);
  };
}

function readThemeSetting(): ThemePreference {
  const stored = window.localStorage.getItem("letty-theme");
  return stored === "light" || stored === "dark" ? stored : "system";
}

function readRecommendationCountSetting(): number {
  const stored = Number(
    window.localStorage.getItem("letty-recommendation-count"),
  );
  return [5, 10, 20, 50].includes(stored) ? stored : 10;
}

function readShowAdvancedDataSetting(): boolean {
  return window.localStorage.getItem("letty-show-advanced-data") === "true";
}

function readStoredSessionId(): string | null {
  return window.localStorage.getItem("letty-session-id");
}

function clearStoredSessionId() {
  window.localStorage.removeItem("letty-session-id");
}

function saveSetting(key: string, value: string) {
  window.localStorage.setItem(key, value);
  window.dispatchEvent(new Event(settingsChangeEvent));
}

function AboutCard({ onClose }: { onClose: () => void }) {
  return (
    <aside
      className="relative grid w-full grid-cols-1 gap-y-4 rounded-2xl border border-line bg-surface p-6 text-ink sm:grid-cols-2"
      aria-labelledby="about-heading"
    >
      <button
        type="button"
        className="absolute top-4 right-4 grid size-8 place-items-center rounded-lg border border-line bg-surface-soft text-muted transition-colors hover:bg-background hover:text-ink"
        onClick={onClose}
        aria-label="Close about dialog"
        autoFocus
      >
        <XMarkIcon className="size-4" aria-hidden="true" />
      </button>
      <div className="pr-10 sm:col-span-2">
        <p className="m-0 text-sm text-muted">About Letty</p>
        <h2
          className="mt-2 mb-3 font-display text-2xl leading-tight font-medium"
          id="about-heading"
        >
          Taste, calibrated
        </h2>
        <p className="m-0 text-sm leading-6 text-muted">
          Private film recommendations built from your Letterboxd ratings, with
          the signals behind each pick explained.
        </p>
      </div>

      <ul className="mt-2 mb-0 grid list-none gap-x-6 gap-y-4 border-t border-line pt-5 pl-0 sm:col-span-2 sm:grid-cols-2">
        <li>
          <strong className="mb-1 block text-sm font-medium">
            Import and match
          </strong>
          <span className="block text-sm leading-5 text-muted">
            Browser-local ZIP parsing, TMDB matching, and manual review when
            titles are ambiguous.
          </span>
        </li>
        <li>
          <strong className="mb-1 block text-sm font-medium">
            Hybrid model
          </strong>
          <span className="block text-sm leading-5 text-muted">
            Nested-CV logistic content scoring, MovieLens SVD++ factors, and a
            regularised stacker.
          </span>
        </li>
        <li>
          <strong className="mb-1 block text-sm font-medium">
            Calibrated and checked
          </strong>
          <span className="block text-sm leading-5 text-muted">
            Isotonic probabilities, diversity caps, and a 20% holdout backtest
            shown in-app.
          </span>
        </li>
        <li>
          <strong className="mb-1 block text-sm font-medium">
            Private by design
          </strong>
          <span className="block text-sm leading-5 text-muted">
            Only normalised film rows reach the API; raw exports stay on your
            device.
          </span>
        </li>
      </ul>

      <div className="mt-5 flex min-h-12 items-center border-t border-line pt-4 text-xs leading-5 text-muted sm:col-span-2">
        Next.js · FastAPI · scikit-learn · NumPy · SciPy · Redis/RQ · SQLAlchemy
      </div>

      <div className="mt-0 grid gap-1 border-t border-line pt-3 sm:col-span-2 sm:grid-cols-2 sm:gap-x-4 sm:gap-y-1">
        <a
          className="grid grid-cols-[32px_minmax(0,1fr)_16px] items-center gap-3 rounded-lg px-2 py-2 text-inherit no-underline transition-colors hover:bg-surface-soft"
          href="https://letterboxd.com"
          target="_blank"
          rel="noreferrer"
        >
          <span className="grid size-8 place-items-center">
            <img
              src="/letterboxd-logo.svg"
              alt=""
              className="block size-5 object-contain"
              width={22}
              height={22}
            />
          </span>
          <span className="grid min-w-0 gap-1">
            <strong className="text-sm font-medium">Letterboxd</strong>
            <span className="text-xs leading-5 text-muted">
              Import your own export. Not affiliated with Letterboxd.
            </span>
          </span>
          <ArrowTopRightOnSquareIcon
            className="size-4 justify-self-end text-muted"
            aria-hidden="true"
          />
        </a>
        <a
          className="grid grid-cols-[32px_minmax(0,1fr)_16px] items-center gap-3 rounded-lg px-2 py-2 text-inherit no-underline transition-colors hover:bg-surface-soft"
          href="https://www.themoviedb.org"
          target="_blank"
          rel="noreferrer"
        >
          <span className="grid size-8 place-items-center">
            {/* Official TMDB logo; keep it less prominent than the Letty wordmark. */}
            <img
              src="/tmdb-logo.svg"
              alt="TMDB"
              className="block h-auto w-8 max-h-6 object-contain"
              width={34}
              height={24}
            />
          </span>
          <span className="grid min-w-0 gap-1">
            <strong className="text-sm font-medium">TMDB</strong>
            <span className="text-xs leading-5 text-muted">
              {tmdbAttribution}
            </span>
          </span>
          <ArrowTopRightOnSquareIcon
            className="size-4 justify-self-end text-muted"
            aria-hidden="true"
          />
        </a>
        <a
          className="grid grid-cols-[32px_minmax(0,1fr)_16px] items-center gap-3 rounded-lg px-2 py-2 text-inherit no-underline transition-colors hover:bg-surface-soft"
          href="https://grouplens.org/datasets/movielens/"
          target="_blank"
          rel="noreferrer"
        >
          <span className="grid size-8 place-items-center text-muted">
            <BookOpenIcon className="size-4" aria-hidden="true" />
          </span>
          <span className="grid min-w-0 gap-1">
            <strong className="text-sm font-medium">MovieLens</strong>
            <span className="text-xs leading-5 text-muted">
              SVD++ factors and offline benchmarks use the MovieLens Latest
              dataset from GroupLens Research.
            </span>
          </span>
          <ArrowTopRightOnSquareIcon
            className="size-4 justify-self-end text-muted"
            aria-hidden="true"
          />
        </a>
      </div>

      <a
        className="mt-4 inline-flex min-h-10 items-center gap-2 rounded-lg border border-line bg-surface-soft px-3 py-2 text-sm font-medium text-ink no-underline transition-colors hover:bg-background sm:col-span-2"
        href="https://github.com/meenbeese/letty"
        target="_blank"
        rel="noreferrer"
      >
        <CodeBracketIcon className="size-4 text-muted" aria-hidden="true" />
        <span>View source on GitHub</span>
        <ArrowTopRightOnSquareIcon
          className="ml-auto size-4 text-muted"
          aria-hidden="true"
        />
      </a>
    </aside>
  );
}

function TruncatedOverview({
  text,
  title,
  triggerId,
  onOpenFull,
}: {
  text: string;
  title: string;
  triggerId: string;
  onOpenFull: () => void;
}) {
  const ref = useRef<HTMLDivElement>(null);
  const [truncated, setTruncated] = useState(false);

  useLayoutEffect(() => {
    const element = ref.current;
    if (!element) return;
    const update = () => {
      setTruncated(element.scrollHeight > element.clientHeight + 1);
    };
    update();
    if (typeof ResizeObserver === "undefined") return;
    const observer = new ResizeObserver(() => update());
    observer.observe(element);
    return () => observer.disconnect();
  }, [text]);

  return (
    <div className="recommendation-overview relative w-full">
      <div
        ref={ref}
        onClick={truncated ? onOpenFull : undefined}
        className={`max-h-[5rem] min-w-0 overflow-hidden text-left text-sm leading-5 text-muted${
          truncated ? " cursor-pointer" : ""
        }`}
      >
        {text}
      </div>
      {truncated && (
        <button
          id={triggerId}
          type="button"
          onClick={onOpenFull}
          aria-label={`Read full overview for ${title}`}
          className="group absolute right-0 bottom-0 inline-flex items-baseline bg-[linear-gradient(to_right,transparent_0%,var(--surface)_42%)] pl-10 text-sm leading-5 font-medium text-accent focus-visible:rounded-sm"
        >
          <span aria-hidden="true" className="mr-1 text-muted">
            …
          </span>
          <span className="group-hover:underline group-hover:underline-offset-4">
            more
          </span>
        </button>
      )}
    </div>
  );
}

const STAR_PATH =
  "M12 2.75l2.92 5.92 6.53.95-4.72 4.6 1.11 6.5L12 17.65l-5.84 3.07 1.11-6.5-4.72-4.6 6.53-.95L12 2.75z";

function HalfStarRatingPopover({
  id,
  title,
  currentRating,
  isSeen,
  saving,
  onSelect,
}: {
  id: string;
  title: string;
  currentRating: number | null;
  isSeen: boolean;
  saving: boolean;
  onSelect: (rating: number | null) => void;
}) {
  const [hovered, setHovered] = useState<number | null>(null);
  const displayed = hovered ?? currentRating ?? 0;

  return (
    <div
      id={id}
      role="dialog"
      aria-label={`Rate ${title}`}
      className="absolute bottom-full left-0 z-20 mb-2 grid w-[224px] gap-2.5 rounded-xl border border-line bg-surface p-3 shadow-[var(--shadow)]"
    >
      <div className="flex items-baseline justify-between gap-2">
        <span className="text-[11px] font-medium tracking-[0.06em] text-muted uppercase">
          Your rating
        </span>
        <span className="text-xs font-medium text-gold tabular-nums">
          {displayed > 0 ? `${displayed}★` : "Optional"}
        </span>
      </div>

      <div
        className="flex items-center justify-between gap-0.5"
        onMouseLeave={() => setHovered(null)}
        role="group"
        aria-label="Half-star rating"
      >
        {[1, 2, 3, 4, 5].map((star) => {
          const halfValue = star - 0.5;
          const fill = displayed >= star ? 1 : displayed >= halfValue ? 0.5 : 0;
          return (
            <div key={star} className="relative size-8 shrink-0">
              <span
                className="pointer-events-none grid size-full place-items-center"
                aria-hidden="true"
              >
                <span className="relative block size-6">
                  <svg
                    viewBox="0 0 24 24"
                    className="size-6 fill-none stroke-line stroke-[1.75]"
                  >
                    <path d={STAR_PATH} />
                  </svg>
                  {fill > 0 && (
                    <span
                      className="absolute inset-y-0 left-0 overflow-hidden"
                      style={{ width: fill === 1 ? "100%" : "50%" }}
                    >
                      <svg
                        viewBox="0 0 24 24"
                        className="size-6 fill-gold stroke-gold stroke-[1.5]"
                      >
                        <path d={STAR_PATH} />
                      </svg>
                    </span>
                  )}
                </span>
              </span>
              <button
                type="button"
                disabled={saving}
                aria-label={`Rate ${halfValue} out of 5 stars`}
                aria-pressed={currentRating === halfValue}
                onMouseEnter={() => setHovered(halfValue)}
                onFocus={() => setHovered(halfValue)}
                onBlur={() => setHovered(null)}
                onClick={() => onSelect(halfValue)}
                className="absolute inset-y-0 left-0 w-1/2 cursor-pointer rounded-l-sm bg-transparent p-0 focus-visible:z-10 disabled:cursor-not-allowed"
              />
              <button
                type="button"
                disabled={saving}
                aria-label={`Rate ${star} out of 5 stars`}
                aria-pressed={currentRating === star}
                onMouseEnter={() => setHovered(star)}
                onFocus={() => setHovered(star)}
                onBlur={() => setHovered(null)}
                onClick={() => onSelect(star)}
                className="absolute inset-y-0 right-0 w-1/2 cursor-pointer rounded-r-sm bg-transparent p-0 focus-visible:z-10 disabled:cursor-not-allowed"
              />
            </div>
          );
        })}
      </div>

      <button
        type="button"
        disabled={saving}
        onClick={() => onSelect(null)}
        className="min-h-8 w-full rounded-lg border border-line bg-surface-soft px-2.5 text-xs font-medium text-muted transition-colors hover:bg-background hover:text-ink disabled:cursor-not-allowed disabled:opacity-45"
      >
        {isSeen && currentRating !== null
          ? "Clear rating"
          : "Mark seen without rating"}
      </button>
    </div>
  );
}

function OverviewDialog({
  item,
  posterUnavailable,
  onPosterError,
  onClose,
}: {
  item: RecommendationItem;
  posterUnavailable: boolean;
  onPosterError: () => void;
  onClose: () => void;
}) {
  const posterPath =
    typeof item.film_metadata.poster_path === "string"
      ? item.film_metadata.poster_path
      : null;
  const tmdbUrl =
    typeof item.film_metadata.tmdb_url === "string"
      ? item.film_metadata.tmdb_url
      : `https://www.themoviedb.org/movie/${item.tmdb_id}`;
  const meta = recommendationMeta(item);
  const details = recommendationDetails(item);
  const overview = recommendationOverview(item);
  const reasons = friendlyReasons(item.reasons, 4);
  const interval =
    item.confidence_low !== null && item.confidence_high !== null
      ? `${Math.round(item.confidence_low * 100)}–${Math.round(item.confidence_high * 100)}%`
      : null;

  return (
    <aside
      className="relative overflow-hidden rounded-2xl border border-line bg-surface text-ink"
      aria-labelledby="overview-dialog-heading"
    >
      <button
        type="button"
        className="absolute top-4 right-4 z-10 grid size-8 place-items-center rounded-full border border-line bg-surface/90 text-muted backdrop-blur-sm transition-colors hover:bg-background hover:text-ink"
        onClick={onClose}
        aria-label="Close overview dialog"
        autoFocus
      >
        <XMarkIcon className="size-4" aria-hidden="true" />
      </button>

      <div className="grid gap-5 border-b border-line bg-surface-soft/55 p-6 sm:grid-cols-[152px_minmax(0,1fr)] sm:gap-6 sm:p-7">
        <div className="relative mx-auto aspect-[2/3] w-36 overflow-hidden rounded-xl bg-surface-soft ring-1 ring-line shadow-[0_12px_28px_rgb(20_18_14_/_16%)] dark:shadow-[0_14px_32px_rgb(0_0_0_/_45%)] sm:mx-0 sm:w-full">
          {posterPath && !posterUnavailable ? (
            <img
              src={`https://image.tmdb.org/t/p/w342${posterPath}`}
              alt={`Poster for ${item.title}`}
              className="block h-full w-full object-cover"
              onError={onPosterError}
            />
          ) : (
            <div
              className="grid h-full w-full place-items-center bg-[#e4e0d7] font-display text-4xl font-medium text-[#565249] dark:bg-[#34352f] dark:text-[#e3dfd4]"
              aria-hidden="true"
            >
              {item.title.slice(0, 1)}
            </div>
          )}
          <span className="absolute top-2.5 left-2.5 rounded-md bg-[rgb(16_18_15_/_76%)] px-2 py-1 text-xs leading-none font-medium text-white tabular-nums backdrop-blur-xs">
            #{item.position}
          </span>
        </div>

        <div className="flex min-w-0 flex-col justify-center sm:pr-8">
          <div className="flex flex-wrap items-center gap-2">
            <span className="inline-flex items-baseline gap-1 rounded-full bg-[var(--accent-light)] px-2.5 py-1 text-xs font-medium text-accent-dark tabular-nums">
              <strong className="font-semibold">{item.display_percent}%</strong>{" "}
              match
            </span>
            {interval && (
              <span className="text-xs text-muted tabular-nums">
                typical {interval}
              </span>
            )}
            {item.feedback === "seen" && (
              <span className="inline-flex items-center gap-1 rounded-full border border-line bg-surface px-2.5 py-1 text-xs font-medium text-ink tabular-nums">
                Seen
                {item.feedback_rating !== null && (
                  <span className="text-gold">· {item.feedback_rating}★</span>
                )}
              </span>
            )}
          </div>

          <h2
            id="overview-dialog-heading"
            className="mt-2.5 mb-0 font-display text-2xl leading-[1.15] font-medium tracking-[-0.015em] text-ink [overflow-wrap:anywhere] sm:text-[1.75rem]"
          >
            {item.title}
            {item.year ? (
              <span className="ml-2 font-sans text-base font-normal text-muted tabular-nums">
                {item.year}
              </span>
            ) : null}
          </h2>

          {details.director && (
            <p className="mt-1.5 mb-0 text-sm text-muted">
              Directed by{" "}
              <span className="font-medium text-ink">{details.director}</span>
            </p>
          )}

          {(meta.rating !== null ||
            meta.runtime !== null ||
            details.certification !== null) && (
            <div className="mt-3 flex flex-wrap items-center gap-x-2.5 gap-y-1.5 text-xs text-muted">
              {meta.rating !== null && (
                <span className="inline-flex items-center gap-1 tabular-nums">
                  <span className="text-gold" aria-hidden="true">
                    ★
                  </span>
                  <span className="font-medium text-ink">
                    {meta.rating.toFixed(1)}
                  </span>
                  {details.voteCount !== null && (
                    <span>({formatVoteCount(details.voteCount)})</span>
                  )}
                </span>
              )}
              {meta.rating !== null &&
                (meta.runtime !== null || details.certification !== null) && (
                  <span aria-hidden="true" className="text-muted/50">
                    ·
                  </span>
                )}
              {meta.runtime !== null && (
                <span className="tabular-nums">
                  {formatRuntime(meta.runtime)}
                </span>
              )}
              {meta.runtime !== null && details.certification !== null && (
                <span aria-hidden="true" className="text-muted/50">
                  ·
                </span>
              )}
              {details.certification && (
                <span className="rounded border border-line bg-surface px-1.5 py-0.5 text-[11px] leading-none font-medium text-muted">
                  {details.certification}
                </span>
              )}
            </div>
          )}

          {meta.genres.length > 0 && (
            <div className="mt-3 flex flex-wrap gap-1.5">
              {meta.genres.map((genre) => (
                <span
                  key={genre}
                  className="rounded-full border border-line bg-surface px-2.5 py-0.5 text-xs text-muted"
                >
                  {genre}
                </span>
              ))}
            </div>
          )}

          {details.collection && (
            <p className="mt-3 mb-0 text-xs text-muted">
              Part of <span className="text-ink/85">{details.collection}</span>
            </p>
          )}
        </div>
      </div>

      <div className="grid gap-5 p-6 sm:px-7 sm:py-6">
        {overview && (
          <div className="grid gap-2">
            <p className="m-0 text-[11px] font-medium tracking-[0.08em] text-muted uppercase">
              Overview
            </p>
            <p className="m-0 text-[15px] leading-7 text-ink/90">{overview}</p>
          </div>
        )}

        {reasons.length > 0 && (
          <div className="grid gap-2 rounded-xl border border-line bg-surface-soft/60 px-4 py-3.5">
            <p className="m-0 text-[11px] font-medium tracking-[0.08em] text-muted uppercase">
              Why this pick
            </p>
            <ul className="m-0 grid list-none gap-1 pl-0">
              {reasons.map((reason, index) => (
                <li
                  key={`${item.tmdb_id}-dialog-reason-${index}`}
                  className="text-sm leading-6 text-ink/90"
                >
                  {reason}
                </li>
              ))}
            </ul>
          </div>
        )}

        <div className="flex flex-wrap items-center justify-between gap-3 border-t border-line pt-4">
          <a
            className="inline-flex min-h-9 items-center gap-1.5 rounded-lg border border-line bg-surface-soft px-3.5 text-sm font-medium text-accent no-underline transition-colors hover:border-accent/40 hover:bg-background"
            href={tmdbUrl}
            target="_blank"
            rel="noreferrer"
          >
            View on TMDB
            <ArrowTopRightOnSquareIcon className="size-4" aria-hidden="true" />
          </a>
          <button
            type="button"
            onClick={onClose}
            className="inline-flex min-h-9 items-center justify-center rounded-lg border border-line bg-surface px-4 text-sm font-medium text-ink transition-colors hover:bg-surface-soft"
          >
            Close
          </button>
        </div>
      </div>
    </aside>
  );
}

export default function Home() {
  const theme = useSyncExternalStore(
    subscribeToSettings,
    readThemeSetting,
    () => "system" as ThemePreference,
  );
  const [file, setFile] = useState<File | null>(null);
  const [parsed, setParsed] = useState<NormalizedExport | null>(null);
  const [progress, setProgress] = useState(0);
  const [status, setStatus] = useState("");
  const [error, setError] = useState("");
  const [session, setSession] = useState<Session | null>(null);
  const [matchItems, setMatchItems] = useState<MatchItem[]>([]);
  const [unsupportedItems, setUnsupportedItems] = useState<MatchItem[]>([]);
  const [selections, setSelections] = useState<Record<number, number>>({});
  const [manualReviewOpen, setManualReviewOpen] = useState(false);
  const [uploading, setUploading] = useState(false);
  const [recommendations, setRecommendations] = useState<RecommendationItem[]>(
    [],
  );
  const [recommendationsReady, setRecommendationsReady] = useState(false);
  const recommendationCount = useSyncExternalStore(
    subscribeToSettings,
    readRecommendationCountSetting,
    () => 10,
  );
  const showAdvancedData = useSyncExternalStore(
    subscribeToSettings,
    readShowAdvancedDataSetting,
    () => false,
  );
  const [unavailablePosters, setUnavailablePosters] = useState<
    Record<number, true>
  >({});
  const [backtest, setBacktest] = useState<BacktestResponse | null>(null);
  const [backtestError, setBacktestError] = useState("");
  const [aboutOpen, setAboutOpen] = useState(false);
  const [settingsOpen, setSettingsOpen] = useState(false);
  const [insightsFor, setInsightsFor] = useState<number | null>(null);
  const [ratingFor, setRatingFor] = useState<number | null>(null);
  const [savingFeedbackFor, setSavingFeedbackFor] = useState<number | null>(
    null,
  );
  const [overviewItem, setOverviewItem] = useState<RecommendationItem | null>(
    null,
  );
  const [scrollingPane, setScrollingPane] = useState<
    "workflow" | "results" | null
  >(null);
  const infoButtonRef = useRef<HTMLButtonElement>(null);
  const settingsButtonRef = useRef<HTMLButtonElement>(null);
  const scrollTimerRef = useRef<number | null>(null);

  function markPaneScrolling(pane: "workflow" | "results") {
    setScrollingPane(pane);
    if (scrollTimerRef.current !== null) {
      window.clearTimeout(scrollTimerRef.current);
    }
    scrollTimerRef.current = window.setTimeout(() => {
      setScrollingPane(null);
      scrollTimerRef.current = null;
    }, 700);
  }

  useEffect(() => {
    return () => {
      if (scrollTimerRef.current !== null) {
        window.clearTimeout(scrollTimerRef.current);
      }
    };
  }, []);

  function closeAbout() {
    setAboutOpen(false);
    infoButtonRef.current?.focus();
  }

  function closeOverview() {
    const targetId = overviewItem?.tmdb_id ?? null;
    setOverviewItem(null);
    if (targetId !== null) {
      document.getElementById(`overview-trigger-${targetId}`)?.focus();
    }
  }

  useEffect(() => {
    if (!overviewItem) return;
    const targetId = overviewItem.tmdb_id;
    const handleKeyDown = (event: KeyboardEvent) => {
      if (event.key === "Escape") {
        setOverviewItem(null);
        document.getElementById(`overview-trigger-${targetId}`)?.focus();
      }
    };
    const previousOverflow = document.body.style.overflow;
    document.body.style.overflow = "hidden";
    window.addEventListener("keydown", handleKeyDown);
    return () => {
      document.body.style.overflow = previousOverflow;
      window.removeEventListener("keydown", handleKeyDown);
    };
  }, [overviewItem]);

  useEffect(() => {
    if (!aboutOpen) return;
    const handleKeyDown = (event: KeyboardEvent) => {
      if (event.key === "Escape") {
        setAboutOpen(false);
        infoButtonRef.current?.focus();
      }
    };
    const previousOverflow = document.body.style.overflow;
    document.body.style.overflow = "hidden";
    window.addEventListener("keydown", handleKeyDown);
    return () => {
      document.body.style.overflow = previousOverflow;
      window.removeEventListener("keydown", handleKeyDown);
    };
  }, [aboutOpen]);

  useEffect(() => {
    if (!settingsOpen) return;
    const handleKeyDown = (event: KeyboardEvent) => {
      if (event.key === "Escape") {
        setSettingsOpen(false);
        settingsButtonRef.current?.focus();
      }
    };
    window.addEventListener("keydown", handleKeyDown);
    return () => window.removeEventListener("keydown", handleKeyDown);
  }, [settingsOpen]);

  useEffect(() => {
    if (insightsFor === null) return;
    const handleKeyDown = (event: KeyboardEvent) => {
      if (event.key === "Escape") {
        const target = insightsFor;
        setInsightsFor(null);
        if (target !== null) {
          document.getElementById(`insights-trigger-${target}`)?.focus();
        }
      }
    };
    const handlePointerDown = (event: MouseEvent) => {
      const target = event.target;
      if (!(target instanceof Node)) return;
      const trigger = document.getElementById(
        `insights-trigger-${insightsFor}`,
      );
      const popover = document.getElementById(
        `insights-popover-${insightsFor}`,
      );
      if (trigger?.contains(target) || popover?.contains(target)) return;
      setInsightsFor(null);
    };
    window.addEventListener("keydown", handleKeyDown);
    document.addEventListener("mousedown", handlePointerDown);
    return () => {
      window.removeEventListener("keydown", handleKeyDown);
      document.removeEventListener("mousedown", handlePointerDown);
    };
  }, [insightsFor]);

  useEffect(() => {
    if (ratingFor === null) return;
    const handleKeyDown = (event: KeyboardEvent) => {
      if (event.key === "Escape") {
        const target = ratingFor;
        setRatingFor(null);
        document.getElementById(`seen-trigger-${target}`)?.focus();
      }
    };
    const handlePointerDown = (event: MouseEvent) => {
      const target = event.target;
      if (!(target instanceof Node)) return;
      const trigger = document.getElementById(`seen-trigger-${ratingFor}`);
      const popover = document.getElementById(`rating-popover-${ratingFor}`);
      if (trigger?.contains(target) || popover?.contains(target)) return;
      setRatingFor(null);
    };
    window.addEventListener("keydown", handleKeyDown);
    document.addEventListener("mousedown", handlePointerDown);
    return () => {
      window.removeEventListener("keydown", handleKeyDown);
      document.removeEventListener("mousedown", handlePointerDown);
    };
  }, [ratingFor]);

  useEffect(() => {
    const media = window.matchMedia("(prefers-color-scheme: dark)");
    const applyTheme = () => {
      const resolved =
        theme === "system" ? (media.matches ? "dark" : "light") : theme;
      document.documentElement.dataset.theme = resolved;
    };
    applyTheme();
    if (theme === "system") media.addEventListener("change", applyTheme);
    return () => media.removeEventListener("change", applyTheme);
  }, [theme]);

  // Resume the most recent session after a refresh: the backend session (and
  // its recommendations) persist server-side, only the ID was kept in state.
  useEffect(() => {
    const storedSessionId = readStoredSessionId();
    if (!storedSessionId) return;
    let cancelled = false;
    const isCurrent = () =>
      !cancelled && readStoredSessionId() === storedSessionId;
    void (async () => {
      try {
        const restored = await getSession(storedSessionId);
        if (!isCurrent()) return;
        if (restored.status === "failed" || restored.status === "created") {
          // Nothing was ever uploaded, or it failed: start fresh next time.
          clearStoredSessionId();
          return;
        }
        setSession(restored);
        if (restored.status === "needs_review") {
          const response = await getMatches(storedSessionId);
          if (!isCurrent()) return;
          setMatchItems(response.items);
          setUnsupportedItems(response.unsupported_items);
          setSelections({});
          setManualReviewOpen(false);
          setStatus(
            `${response.items.length} titles need a match. Use automatic matching or review manually.`,
          );
          return;
        }
        if (restored.status === "matched" || restored.status === "ready") {
          setMatchItems([]);
          const response = await getMatches(storedSessionId);
          if (!isCurrent()) return;
          setUnsupportedItems(response.unsupported_items);
          await loadRecommendations(storedSessionId);
          if (!isCurrent()) return;
          if (showAdvancedData) {
            await loadBacktest(storedSessionId, response.counts.rated ?? 0);
          }
          return;
        }
        // queued/matching/scoring: a previous upload was still in flight.
        setStatus("Restoring your last session...");
        await pollUntilMatched(storedSessionId, 0);
      } catch (caught) {
        if (!isCurrent()) return;
        if (caught instanceof Error && caught.message === "session not found") {
          clearStoredSessionId();
        }
        // Other failures (e.g. backend briefly unreachable) keep the stored
        // ID so a later refresh can retry the restore.
      }
    })();
    return () => {
      cancelled = true;
    };
    // Resume once on mount; helpers are re-created per render by design.
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, []);

  async function handleUpload() {
    if (!file) return;
    if (!file.name.toLowerCase().endsWith(".zip") || file.webkitRelativePath) {
      setError(
        "Choose a .zip file. Folders and other file types aren’t supported.",
      );
      return;
    }
    setError("");
    setParsed(null);
    setBacktest(null);
    setBacktestError("");
    setUploading(true);
    setStatus("Parsing export locally...");
    setProgress(0.05);
    try {
      const parsedExport = await parseLetterboxdExport(file, setProgress);
      setParsed(parsedExport);
      setStatus("Creating session...");
      const session = await createSession();
      saveSetting("letty-session-id", session.id);
      setSession(session);
      setMatchItems([]);
      setUnsupportedItems([]);
      setRecommendations([]);
      setRecommendationsReady(false);
      setStatus("Uploading normalized rows...");
      const result = await uploadNormalizedRows(session.id, {
        ratings: parsedExport.ratings,
        watched: parsedExport.watched,
      });
      setSession(result.session);
      setStatus(
        `Uploaded ${result.counts.rated ?? parsedExport.ratings.length} ratings and ${result.counts.seen ?? parsedExport.watched.length} watched rows.`,
      );
      await pollUntilMatched(session.id, parsedExport.ratings.length);
    } catch (caught) {
      setError(
        caught instanceof Error ? caught.message : "Could not import export.",
      );
      setStatus("");
    } finally {
      setUploading(false);
    }
  }

  async function pollUntilMatched(sessionId: string, ratingTotal: number) {
    for (let attempt = 0; attempt < 30; attempt += 1) {
      await new Promise((resolve) => window.setTimeout(resolve, 500));
      const current = await getSession(sessionId);
      setSession(current);
      if (current.status === "needs_review") {
        const response = await getMatches(sessionId);
        setMatchItems(response.items);
        setUnsupportedItems(response.unsupported_items);
        setSelections({});
        setManualReviewOpen(false);
        setStatus(
          `${response.items.length} titles need a match. Use automatic matching or review manually.`,
        );
        return;
      }
      if (current.status === "matched" || current.status === "ready") {
        setMatchItems([]);
        const response = await getMatches(sessionId);
        setUnsupportedItems(response.unsupported_items);
        await loadRecommendations(sessionId);
        if (showAdvancedData) await loadBacktest(sessionId, ratingTotal);
        return;
      }
      if (current.status === "failed") {
        throw new Error(current.error ?? "Matching failed.");
      }
      setStatus(`Matching films (${current.status})...`);
    }
    throw new Error(
      "Matching is taking longer than expected. Refresh this page to continue.",
    );
  }

  async function applyMatchCorrections(
    corrections: Array<{ film_id: number; tmdb_id: number }>,
    source: "automatic" | "manual",
  ) {
    if (!session) return;
    if (corrections.length === 0) {
      setError(
        source === "automatic"
          ? "No TMDB candidates are available to auto-match. Review these films manually."
          : "Choose at least one TMDB match.",
      );
      return;
    }
    setError("");
    setStatus(
      source === "automatic"
        ? `Applying ${corrections.length} automatic matches...`
        : "Applying manual matches...",
    );
    try {
      const response = await confirmMatches(session.id, corrections);
      setSession(response.session);
      setMatchItems(response.items);
      setUnsupportedItems(response.unsupported_items);
      setSelections({});
      setManualReviewOpen(false);
      if (response.items.length === 0) {
        await loadRecommendations(session.id);
        if (showAdvancedData) await loadBacktest(session.id, ratingCount);
      } else {
        setStatus(
          `${corrections.length} matched. ${response.items.length} film(s) still need review.`,
        );
      }
    } catch (caught) {
      setError(
        caught instanceof Error ? caught.message : "Could not confirm matches.",
      );
    }
  }

  async function handleConfirmMatches() {
    const corrections = matchItems
      .filter((item) => selections[item.film_id] !== undefined)
      .map((item) => ({
        film_id: item.film_id,
        tmdb_id: selections[item.film_id],
      }));
    await applyMatchCorrections(corrections, "manual");
  }

  async function handleAutoMatch() {
    const corrections = matchItems.flatMap((item) => {
      const candidate = bestMatchCandidate(item);
      return candidate
        ? [{ film_id: item.film_id, tmdb_id: candidate.tmdb_id }]
        : [];
    });
    await applyMatchCorrections(corrections, "automatic");
  }

  async function loadRecommendations(sessionId: string) {
    setStatus("Loading recommendations...");
    try {
      for (let attempt = 0; attempt < 30; attempt += 1) {
        const response = await getRecommendations(sessionId);
        if (response.items.length > 0) {
          setRecommendations(response.items);
          setRecommendationsReady(true);
          setStatus(`${response.items.length} recommendations ready.`);
          return;
        }
        if (response.status === "failed") {
          throw new Error("Recommendation scoring failed.");
        }
        if (response.status === "ready") {
          setRecommendationsReady(true);
          setStatus("No recommendations remain in this list.");
          return;
        }
        await new Promise((resolve) => window.setTimeout(resolve, 500));
      }
      throw new Error("Recommendations are taking longer than expected.");
    } catch (caught) {
      setError(
        caught instanceof Error
          ? caught.message
          : "Could not load recommendations.",
      );
      setStatus("");
    }
  }

  async function loadBacktest(sessionId: string, ratingTotal: number) {
    if (ratingTotal < 30) {
      setBacktest(null);
      setBacktestError("");
      return;
    }
    setBacktestError("");
    try {
      const response = await getBacktest(sessionId);
      setBacktest(response);
    } catch (caught) {
      setBacktest(null);
      setBacktestError(
        caught instanceof Error ? caught.message : "Could not load backtest.",
      );
    }
  }

  async function handleFeedback(
    tmdbId: number,
    action: "seen" | "not_interested",
    rating?: number | null,
  ) {
    if (!session) return;
    setError("");
    setSavingFeedbackFor(tmdbId);
    try {
      const saved = await submitFeedback(session.id, tmdbId, action, rating);
      setRecommendations((current) =>
        action === "not_interested"
          ? current.filter((item) => item.tmdb_id !== tmdbId)
          : current.map((item) =>
              item.tmdb_id === tmdbId
                ? {
                    ...item,
                    feedback: action,
                    feedback_rating: saved.rating,
                  }
                : item,
            ),
      );
      setOverviewItem((current) => {
        if (!current || current.tmdb_id !== tmdbId) return current;
        if (action === "not_interested") return null;
        return {
          ...current,
          feedback: action,
          feedback_rating: saved.rating,
        };
      });
      if (ratingFor === tmdbId) {
        setRatingFor(null);
      }
    } catch (caught) {
      setError(
        caught instanceof Error ? caught.message : "Could not save feedback.",
      );
    } finally {
      setSavingFeedbackFor((current) => (current === tmdbId ? null : current));
    }
  }

  function handleExportRecommendations() {
    const blob = new Blob([recommendationsToCsv(recommendations)], {
      type: "text/csv;charset=utf-8",
    });
    const url = URL.createObjectURL(blob);
    const link = document.createElement("a");
    const now = new Date();
    const pad = (value: number) => String(value).padStart(2, "0");
    const date = `${now.getFullYear()}-${pad(now.getMonth() + 1)}-${pad(now.getDate())}`;
    link.href = url;
    link.download = `letty-recommendations-${date}.csv`;
    document.body.appendChild(link);
    link.click();
    link.remove();
    URL.revokeObjectURL(url);
  }

  const ratingCount = parsed?.ratings.length ?? 0;
  const autoMatchableCount = matchItems.filter(
    (item) => item.candidates.length > 0,
  ).length;

  return (
    <>
      <a
        className="fixed top-3 left-3 z-[100] -translate-y-[150%] rounded-lg bg-ink px-4 py-2.5 text-sm font-medium text-surface focus:translate-y-0"
        href="#main-content"
      >
        Skip to main content
      </a>
      <main
        className="grid min-h-screen place-items-center px-4 py-5 sm:px-6 sm:py-8 wide:h-screen wide:min-h-screen wide:place-items-stretch wide:px-8 wide:py-7"
        id="main-content"
      >
        <section className="panel relative w-full max-w-[1080px] rounded-2xl border border-line bg-surface p-6 pt-20 shadow-[var(--shadow)] sm:p-8 sm:pt-20 wide:h-full wide:min-h-0 wide:max-w-[1600px] wide:rounded-2xl wide:px-12 wide:pt-16 wide:pb-8">
          <div className="top-actions absolute top-4 right-4 z-10 flex items-center gap-2 pe-5 sm:top-6 sm:right-6 wide:top-6 wide:right-12">
            <button
              ref={infoButtonRef}
              type="button"
              className="inline-flex min-h-9 items-center gap-2 rounded-lg border border-line bg-surface px-3 text-sm font-medium text-ink transition-colors hover:bg-surface-soft"
              onClick={() => {
                setSettingsOpen(false);
                setAboutOpen(true);
              }}
              aria-haspopup="dialog"
              aria-expanded={aboutOpen}
            >
              <InformationCircleIcon
                className="size-4 text-muted"
                aria-hidden="true"
              />
              <span>About</span>
            </button>
            <button
              ref={settingsButtonRef}
              type="button"
              className="inline-flex min-h-9 items-center gap-2 rounded-lg border border-line bg-surface px-3 text-sm font-medium text-ink transition-colors hover:bg-surface-soft"
              onClick={() => setSettingsOpen((open) => !open)}
              aria-expanded={settingsOpen}
              aria-controls="settings-popover"
            >
              <Cog6ToothIcon className="size-4 text-muted" aria-hidden="true" />
              <span>Settings</span>
            </button>
            {settingsOpen && (
              <div
                className="absolute top-[calc(100%+8px)] right-0 grid w-60 gap-2 rounded-xl border border-line bg-surface p-4 text-ink shadow-[var(--shadow)]"
                id="settings-popover"
                aria-label="Settings"
              >
                <label
                  className="mt-2 text-xs font-medium text-muted"
                  htmlFor="theme-setting"
                >
                  Theme
                </label>
                <select
                  id="theme-setting"
                  className="min-h-10 w-full rounded-lg border border-line bg-surface-soft px-3 text-sm text-ink"
                  value={theme}
                  onChange={(event) =>
                    saveSetting("letty-theme", event.target.value)
                  }
                >
                  <option value="system">System</option>
                  <option value="light">Light</option>
                  <option value="dark">Dark</option>
                </select>
                <label
                  className="mt-2 text-xs font-medium text-muted"
                  htmlFor="recommendation-count"
                >
                  Recommendations
                </label>
                <select
                  id="recommendation-count"
                  className="min-h-10 w-full rounded-lg border border-line bg-surface-soft px-3 text-sm text-ink"
                  value={recommendationCount}
                  onChange={(event) =>
                    saveSetting(
                      "letty-recommendation-count",
                      event.target.value,
                    )
                  }
                >
                  {[5, 10, 20, 50].map((count) => (
                    <option key={count} value={count}>
                      {count} films
                    </option>
                  ))}
                </select>
                <label
                  className="mt-2 flex min-h-10 items-center justify-between gap-3 border-t border-line pt-3 text-sm font-medium text-ink"
                  htmlFor="show-advanced-data"
                >
                  <span>Show advanced data</span>
                  <input
                    id="show-advanced-data"
                    type="checkbox"
                    className="size-4 accent-accent"
                    checked={showAdvancedData}
                    onChange={(event) => {
                      const enabled = event.target.checked;
                      saveSetting("letty-show-advanced-data", String(enabled));
                      if (enabled && session) {
                        void loadBacktest(session.id, ratingCount);
                      } else {
                        setBacktest(null);
                        setBacktestError("");
                      }
                    }}
                  />
                </label>
              </div>
            )}
          </div>
          <div className="workspace wide:grid wide:grid-cols-[minmax(300px,0.72fr)_minmax(0,1.65fr)] wide:gap-12 wide:h-full wide:min-h-0 wide:pt-4">
            <section
              className={`workflow min-w-0 wide:sticky wide:top-0 wide:self-start wide:max-h-full wide:overflow-y-auto wide:pr-1.5 wide:pb-6${scrollingPane === "workflow" ? " is-scrolling" : ""}`}
              onScroll={() => markPaneScrolling("workflow")}
              aria-labelledby="import-heading"
            >
              <p className={eyebrowClass}>Letterboxd recommendations</p>
              <h1
                className="m-0 max-w-[720px] font-display text-[clamp(2.5rem,6vw,4rem)] leading-[1.08] font-medium tracking-[-0.025em] text-ink [text-wrap:balance] wide:max-w-[520px] wide:text-[clamp(3.25rem,4vw,4.5rem)]"
                id="import-heading"
              >
                Film picks shaped by your ratings
              </h1>
              <p className="mt-4 mb-0 flex items-center gap-2 text-sm text-muted">
                <ShieldCheckIcon
                  className="size-4 shrink-0"
                  aria-hidden="true"
                />
                Your original export stays on this device
              </p>
              <p className="lede mt-4 mb-6 max-w-[560px] text-base leading-7 text-muted">
                Choose your Letterboxd ZIP to match watched films against TMDB.
                Only normalized film details reach your API; TMDB receives title
                and year searches for matching.
              </p>

              <label
                className="file-picker mt-6 grid min-h-40 max-w-[690px] cursor-pointer content-center justify-items-start gap-3 rounded-xl border border-dashed border-line bg-surface-soft p-5 transition-colors hover:border-accent hover:bg-background focus-within:border-accent focus-within:bg-background"
                htmlFor="letterboxd-export"
              >
                <span className="text-sm font-medium text-ink">
                  Choose a Letterboxd ZIP
                </span>
                <input
                  id="letterboxd-export"
                  className="max-w-full text-sm text-muted file:mr-3 file:rounded-md file:border file:border-line file:bg-surface file:px-3 file:py-2 file:font-medium file:text-ink file:cursor-pointer"
                  type="file"
                  accept=".zip"
                  onChange={(event) => {
                    setParsed(null);
                    setBacktest(null);
                    setBacktestError("");
                    setStatus("");
                    setError("");
                    setProgress(0);
                    const selected = event.target.files?.[0] ?? null;
                    if (
                      selected &&
                      (!selected.name.toLowerCase().endsWith(".zip") ||
                        selected.webkitRelativePath)
                    ) {
                      setFile(null);
                      setError(
                        "Choose a .zip file. Folders and other file types aren’t supported.",
                      );
                      event.currentTarget.value = "";
                      return;
                    }
                    setFile(selected);
                  }}
                />
              </label>

              <div className="actions mt-4 flex flex-wrap gap-3 max-[420px]:grid">
                <button
                  type="button"
                  className={`${buttonClass} max-[420px]:w-full`}
                  onClick={handleUpload}
                  disabled={!file || uploading}
                >
                  Parse and upload
                </button>
              </div>

              {progress > 0 && progress < 1 && (
                <progress
                  className="mt-6 block h-2 w-[min(690px,100%)] overflow-hidden rounded-full border-0 bg-surface-soft accent-accent"
                  aria-label="Parsing progress"
                  value={progress}
                  max={1}
                />
              )}
              {parsed && (
                <div
                  className="threshold mt-6 grid gap-2 rounded-xl border border-line bg-surface p-5 text-sm leading-6 text-muted"
                  aria-live="polite"
                >
                  <strong className="text-ink">Data threshold</strong>
                  <span>
                    {ratingCount >= 20
                      ? `${ratingCount} ratings meet the 20-rating content threshold.`
                      : `${ratingCount} of 20 usable ratings; recommendations will remain unavailable until the threshold is met.`}
                  </span>
                  {ratingCount >= 20 && ratingCount < 30 && (
                    <span>Interactive backtesting requires 30 ratings.</span>
                  )}
                </div>
              )}
              {status && (
                <p
                  className="status mt-4 max-w-[690px] text-sm leading-6 text-accent-dark"
                  role="status"
                  aria-live="polite"
                  aria-atomic="true"
                >
                  {status}
                </p>
              )}
              {error && (
                <p
                  className="error mt-4 max-w-[690px] text-sm leading-6 text-danger"
                  role="alert"
                >
                  {error}
                </p>
              )}
              {unsupportedItems.length > 0 && (
                <details className="unsupported-summary mt-6 rounded-xl border border-line bg-surface p-4 text-sm leading-6 text-muted">
                  <summary className="cursor-pointer text-sm font-medium text-ink">
                    {unsupportedItems.length} unsupported title
                    {unsupportedItems.length === 1 ? "" : "s"} excluded
                  </summary>
                  <ul className="mb-0 pl-5">
                    {unsupportedItems.map((item) => (
                      <li key={item.film_id}>
                        {item.title}
                        {item.year ? ` (${item.year})` : ""}
                        {item.rating !== null ? ` — ${item.rating}★` : ""}
                      </li>
                    ))}
                  </ul>
                </details>
              )}
            </section>

            <div
              className={`results-column min-w-0 wide:h-full wide:overflow-y-auto wide:overscroll-contain wide:pt-1 wide:pr-2 wide:pb-8${scrollingPane === "results" ? " is-scrolling" : ""}`}
              onScroll={() => markPaneScrolling("results")}
            >
              {matchItems.length > 0 && (
                <section
                  className="matches mt-6 grid gap-4 rounded-xl border border-line bg-surface p-5"
                  aria-labelledby="match-review-heading"
                >
                  <div className="flex flex-wrap items-center justify-between gap-4">
                    <div className="min-w-0 flex-1">
                      <p className={`${eyebrowClass} mb-2`}>
                        Automatic matching
                      </p>
                      <h2
                        className="m-0 font-display text-3xl leading-tight font-medium text-ink"
                        id="match-review-heading"
                      >
                        Film matches
                      </h2>
                      <p className="mt-2 mb-0 max-w-2xl text-sm leading-6 text-muted">
                        Letty ranks candidates by release year, TMDB rating,
                        vote count, and plot details. Auto-match the remaining{" "}
                        {autoMatchableCount}{" "}
                        {autoMatchableCount === 1 ? "title" : "titles"} at once,
                        or review them individually.
                      </p>
                    </div>
                    <button
                      type="button"
                      className={buttonClass}
                      onClick={handleAutoMatch}
                      disabled={uploading || autoMatchableCount === 0}
                    >
                      Auto-match {autoMatchableCount}{" "}
                      {autoMatchableCount === 1 ? "title" : "titles"}
                    </button>
                  </div>
                  <div className="flex flex-wrap items-center justify-between gap-3 border-t border-line pt-4">
                    <p className="m-0 text-sm text-muted">
                      Automatic matching is the default. Manual review is
                      optional.
                    </p>
                    <button
                      type="button"
                      className="inline-flex min-h-9 items-center justify-center rounded-lg border border-line bg-surface-soft px-3 text-sm font-medium text-ink transition-colors hover:bg-background"
                      aria-expanded={manualReviewOpen}
                      aria-controls="manual-match-review"
                      onClick={() => setManualReviewOpen((open) => !open)}
                    >
                      {manualReviewOpen
                        ? "Hide manual review"
                        : "Review manually"}
                    </button>
                  </div>
                  {manualReviewOpen && (
                    <div className="grid gap-4" id="manual-match-review">
                      {matchItems.map((item) => (
                        <fieldset
                          className="match-card m-0 grid min-w-0 gap-2 rounded-xl border border-line bg-surface p-4"
                          key={item.film_id}
                        >
                          <legend className="max-w-full px-2 text-sm font-medium text-ink">
                            {item.title}
                            {item.year ? ` (${item.year})` : ""}
                            {item.rating ? ` — ${item.rating}★` : ""}
                          </legend>
                          {item.candidates.map((candidate) => (
                            <div
                              className="candidate-option grid grid-cols-[minmax(0,1fr)_auto] items-start gap-x-2"
                              key={candidate.tmdb_id}
                            >
                              <label className="candidate grid cursor-pointer grid-cols-[18px_1fr] items-start gap-2 rounded-lg p-2 transition-colors hover:bg-surface-soft">
                                <input
                                  type="radio"
                                  name={`match-${item.film_id}`}
                                  className="mt-1 accent-accent"
                                  value={candidate.tmdb_id}
                                  checked={
                                    selections[item.film_id] ===
                                    candidate.tmdb_id
                                  }
                                  onChange={() =>
                                    setSelections((current) => ({
                                      ...current,
                                      [item.film_id]: candidate.tmdb_id,
                                    }))
                                  }
                                />
                                <span className="candidate-info grid min-w-0 gap-1">
                                  <strong>
                                    {candidate.title}
                                    {candidate.year
                                      ? ` (${candidate.year})`
                                      : ""}
                                  </strong>
                                  <span className="candidate-meta text-xs text-muted">
                                    {candidate.vote_average
                                      ? `TMDB rating ${candidate.vote_average.toFixed(1)} · `
                                      : ""}
                                    ID {candidate.tmdb_id}
                                  </span>
                                </span>
                              </label>
                              <a
                                className="candidate-tmdb-link self-center whitespace-nowrap p-2 text-sm font-medium text-accent"
                                href={`https://www.themoviedb.org/movie/${candidate.tmdb_id}`}
                                target="_blank"
                                rel="noreferrer"
                              >
                                View
                              </a>
                              {candidate.overview && (
                                <p className="candidate-overview col-span-full mx-2 mb-2 ml-10 text-sm leading-5 text-muted">
                                  {candidate.overview}
                                </p>
                              )}
                            </div>
                          ))}
                        </fieldset>
                      ))}
                      <button
                        type="button"
                        className={buttonClass}
                        onClick={handleConfirmMatches}
                        disabled={
                          uploading || Object.keys(selections).length === 0
                        }
                      >
                        Confirm selected matches
                      </button>
                    </div>
                  )}
                </section>
              )}

              {(recommendations.length > 0 || recommendationsReady) && (
                <section
                  className="recommendations mt-8"
                  aria-labelledby="recommendations-heading"
                >
                  <div className="matches-heading mb-1 flex items-end justify-between gap-4 max-[420px]:items-start max-[420px]:flex-col">
                    <div>
                      <p className={`${eyebrowClass} mb-2`}>Your shortlist</p>
                      <h2
                        className="m-0 font-display text-3xl leading-tight font-medium text-ink"
                        id="recommendations-heading"
                      >
                        Recommendations
                      </h2>
                    </div>
                    {recommendations.length > 0 && (
                      <button
                        type="button"
                        onClick={handleExportRecommendations}
                        className="secondary-action inline-flex min-h-10 shrink-0 items-center gap-2 rounded-lg border border-line bg-surface-soft px-4 py-2 text-sm font-medium whitespace-nowrap text-ink transition-colors hover:bg-background"
                      >
                        <ArrowDownTrayIcon
                          className="size-4"
                          aria-hidden="true"
                        />
                        Export CSV
                      </button>
                    )}
                  </div>
                  <div className="recommendation-grid mt-5 grid grid-cols-[repeat(auto-fill,minmax(240px,1fr))] gap-4 wide:grid-cols-[repeat(auto-fill,minmax(min(100%,400px),1fr))] max-[680px]:grid-cols-[repeat(auto-fill,minmax(220px,1fr))] max-[420px]:grid-cols-1">
                    {recommendations
                      .slice(0, recommendationCount)
                      .map((item) => {
                        const posterPath =
                          typeof item.film_metadata.poster_path === "string"
                            ? item.film_metadata.poster_path
                            : null;
                        const tmdbUrl =
                          typeof item.film_metadata.tmdb_url === "string"
                            ? item.film_metadata.tmdb_url
                            : `https://www.themoviedb.org/movie/${item.tmdb_id}`;
                        const meta = recommendationMeta(item);
                        const interval =
                          item.confidence_low !== null &&
                          item.confidence_high !== null
                            ? `${Math.round(item.confidence_low * 100)}–${Math.round(item.confidence_high * 100)}%`
                            : null;
                        const matchTitle = `Estimated chance you'll rate this 3.5★ or higher${
                          interval ? ` (typical range ${interval})` : ""
                        }`;
                        return (
                          <article
                            className="recommendation-card flex flex-col overflow-visible rounded-xl border border-line bg-surface transition-colors hover:border-accent wide:min-h-[250px] wide:flex-row"
                            key={item.tmdb_id}
                          >
                            <div className="poster-frame relative aspect-[2/3] overflow-hidden rounded-t-[11px] bg-surface-soft wide:min-h-[250px] wide:flex-[0_0_min(36%,170px)] wide:rounded-t-none wide:rounded-l-[11px]">
                              {posterPath &&
                              !unavailablePosters[item.tmdb_id] ? (
                                // TMDB poster assets are external and attributed in the about panel.
                                <img
                                  src={`https://image.tmdb.org/t/p/w342${posterPath}`}
                                  alt={`Poster for ${item.title}`}
                                  className="poster block h-full w-full object-cover"
                                  onError={() =>
                                    setUnavailablePosters((current) => ({
                                      ...current,
                                      [item.tmdb_id]: true,
                                    }))
                                  }
                                />
                              ) : (
                                <div
                                  className="poster poster-placeholder grid h-full w-full place-items-center bg-[#e4e0d7] font-display text-5xl font-medium text-[#565249] dark:bg-[#34352f] dark:text-[#e3dfd4]"
                                  aria-hidden="true"
                                >
                                  {item.title.slice(0, 1)}
                                </div>
                              )}
                              <span className="rank-badge absolute top-3 left-3 z-[1] rounded-md bg-[rgb(16_18_15_/_78%)] px-2 py-1 text-xs leading-none font-medium text-white tabular-nums">
                                #{item.position}
                              </span>
                              <span
                                className="match-badge absolute right-3 bottom-3 z-[1] inline-flex items-baseline gap-1 rounded-md bg-[rgb(16_18_15_/_78%)] px-2.5 py-2 text-xs leading-none text-white"
                                title={matchTitle}
                              >
                                <strong className="text-sm font-medium text-white tabular-nums">
                                  {item.display_percent}%
                                </strong>{" "}
                                match
                              </span>
                            </div>
                            <div className="recommendation-copy flex min-w-0 flex-1 flex-col gap-3 p-4">
                              <div className="recommendation-title flex items-baseline justify-between gap-2">
                                <h3 className="m-0 min-w-0 font-display text-lg leading-6 font-medium text-ink [overflow-wrap:anywhere]">
                                  {item.title}
                                </h3>
                                {item.year && (
                                  <span className="shrink-0 text-sm text-muted tabular-nums">
                                    {item.year}
                                  </span>
                                )}
                              </div>
                              {(meta.genres.length > 0 ||
                                meta.runtime !== null ||
                                meta.rating !== null) && (
                                <div className="recommendation-meta flex flex-wrap items-center gap-x-2 gap-y-1 text-xs text-muted">
                                  {meta.rating !== null && (
                                    <span className="whitespace-nowrap font-medium text-ink">
                                      ★ {meta.rating.toFixed(1)}
                                    </span>
                                  )}
                                  {meta.runtime !== null && (
                                    <span className="min-w-0 max-w-full overflow-hidden text-ellipsis whitespace-nowrap">
                                      {formatRuntime(meta.runtime)}
                                    </span>
                                  )}
                                  {meta.genres.slice(0, 2).map((genre) => (
                                    <span
                                      className="min-w-0 max-w-full overflow-hidden text-ellipsis whitespace-nowrap"
                                      key={genre}
                                    >
                                      {genre}
                                    </span>
                                  ))}
                                </div>
                              )}
                              {(() => {
                                const overview = recommendationOverview(item);
                                if (overview) {
                                  return (
                                    <TruncatedOverview
                                      text={overview}
                                      title={item.title}
                                      triggerId={`overview-trigger-${item.tmdb_id}`}
                                      onOpenFull={() => setOverviewItem(item)}
                                    />
                                  );
                                }
                                return null;
                              })()}
                              <div className="recommendation-actions mt-auto grid gap-2 border-t border-line pt-3">
                                <div className="feedback grid grid-cols-2 gap-2">
                                  <div className="relative min-w-0">
                                    <button
                                      id={`seen-trigger-${item.tmdb_id}`}
                                      className={
                                        item.feedback === "seen"
                                          ? "inline-flex min-h-9 w-full min-w-0 items-center justify-center gap-1 rounded-md border border-accent/40 bg-[var(--accent-light)] px-2 text-xs font-medium whitespace-nowrap text-accent-dark transition-colors hover:border-accent hover:bg-surface-soft disabled:cursor-not-allowed disabled:opacity-45"
                                          : `${buttonClass} min-h-9 w-full min-w-0 rounded-md px-2 text-xs whitespace-nowrap`
                                      }
                                      type="button"
                                      onClick={() => {
                                        setInsightsFor(null);
                                        setRatingFor((current) =>
                                          current === item.tmdb_id
                                            ? null
                                            : item.tmdb_id,
                                        );
                                      }}
                                      aria-expanded={ratingFor === item.tmdb_id}
                                      aria-controls={`rating-popover-${item.tmdb_id}`}
                                      disabled={
                                        savingFeedbackFor === item.tmdb_id
                                      }
                                    >
                                      {item.feedback === "seen" ? (
                                        item.feedback_rating !== null ? (
                                          <>
                                            <span>Seen</span>
                                            <span
                                              aria-hidden="true"
                                              className="opacity-55"
                                            >
                                              ·
                                            </span>
                                            <span className="text-gold tabular-nums">
                                              {item.feedback_rating}★
                                            </span>
                                          </>
                                        ) : (
                                          "Seen · Rate"
                                        )
                                      ) : (
                                        "Seen"
                                      )}
                                    </button>
                                    {ratingFor === item.tmdb_id && (
                                      <HalfStarRatingPopover
                                        id={`rating-popover-${item.tmdb_id}`}
                                        title={item.title}
                                        currentRating={item.feedback_rating}
                                        isSeen={item.feedback === "seen"}
                                        saving={
                                          savingFeedbackFor === item.tmdb_id
                                        }
                                        onSelect={(rating) =>
                                          void handleFeedback(
                                            item.tmdb_id,
                                            "seen",
                                            rating,
                                          )
                                        }
                                      />
                                    )}
                                  </div>
                                  <button
                                    type="button"
                                    className="secondary-action min-h-9 min-w-0 rounded-md border border-line bg-surface-soft px-2 text-xs font-medium whitespace-nowrap text-ink transition-colors hover:bg-background disabled:cursor-not-allowed disabled:opacity-45"
                                    onClick={() => {
                                      setRatingFor(null);
                                      void handleFeedback(
                                        item.tmdb_id,
                                        "not_interested",
                                      );
                                    }}
                                    disabled={
                                      item.feedback === "not_interested" ||
                                      savingFeedbackFor === item.tmdb_id
                                    }
                                  >
                                    Not interested
                                  </button>
                                </div>
                                <div className="relative flex flex-wrap items-center justify-center gap-x-4 gap-y-2">
                                  <a
                                    className="tmdb-link inline-flex items-center justify-center gap-1.5 text-sm font-medium text-accent no-underline hover:underline hover:underline-offset-4"
                                    href={tmdbUrl}
                                    target="_blank"
                                    rel="noreferrer"
                                  >
                                    View on TMDB
                                    <ArrowTopRightOnSquareIcon
                                      className="size-4"
                                      aria-hidden="true"
                                    />
                                  </a>
                                  <button
                                    id={`insights-trigger-${item.tmdb_id}`}
                                    type="button"
                                    className="inline-flex items-center justify-center gap-1.5 text-sm font-medium text-accent no-underline transition-colors hover:underline hover:underline-offset-4"
                                    onClick={() => {
                                      setRatingFor(null);
                                      setInsightsFor((current) =>
                                        current === item.tmdb_id
                                          ? null
                                          : item.tmdb_id,
                                      );
                                    }}
                                    aria-expanded={insightsFor === item.tmdb_id}
                                    aria-controls={`insights-popover-${item.tmdb_id}`}
                                  >
                                    View Insights
                                    <InformationCircleIcon
                                      className="size-4"
                                      aria-hidden="true"
                                    />
                                  </button>
                                  {insightsFor === item.tmdb_id && (
                                    <div
                                      id={`insights-popover-${item.tmdb_id}`}
                                      className="absolute left-0 top-full z-20 mt-2 w-[min(280px,calc(100vw-4rem))] rounded-lg border border-line bg-surface p-3 shadow-[var(--shadow)]"
                                      role="tooltip"
                                    >
                                      <p className="m-0 text-xs font-medium tracking-wide text-muted uppercase">
                                        Why this pick
                                      </p>
                                      <ul className="mt-2 grid list-none gap-1.5 pl-0">
                                        {friendlyReasons(item.reasons, 6).map(
                                          (reason, index) => (
                                            <li
                                              key={`${item.tmdb_id}-insight-${index}`}
                                              className="text-sm leading-5 text-ink"
                                            >
                                              {reason}
                                            </li>
                                          ),
                                        )}
                                      </ul>
                                    </div>
                                  )}
                                </div>
                              </div>
                            </div>
                          </article>
                        );
                      })}
                  </div>
                  {recommendationsReady && recommendations.length === 0 && (
                    <p className="mt-5 mb-0 text-sm text-muted">
                      No recommendations remain in this list.
                    </p>
                  )}
                </section>
              )}
              {showAdvancedData && backtestError && !backtest && (
                <p
                  className="backtest-note mt-4 text-sm leading-6 text-muted"
                  role="status"
                >
                  {backtestError}
                </p>
              )}
              {showAdvancedData && backtest && (
                <section
                  className="backtest mt-8 rounded-xl border border-line bg-surface p-5"
                  aria-labelledby="backtest-heading"
                >
                  <div className="matches-heading mb-1 flex items-end justify-between gap-4 max-[420px]:items-start max-[420px]:flex-col">
                    <div>
                      <p className={`${eyebrowClass} mb-2`}>Model check</p>
                      <h2
                        className="m-0 font-display text-3xl leading-tight font-medium text-ink"
                        id="backtest-heading"
                      >
                        Held-out evaluation
                      </h2>
                    </div>
                    <span className="whitespace-nowrap text-sm text-muted tabular-nums">
                      {backtest.counts.test_ratings} of{" "}
                      {backtest.counts.total_ratings} ratings hidden
                    </span>
                  </div>
                  <p className="backtest-note mt-3 text-sm leading-6 text-muted">
                    A stratified{" "}
                    {Math.round(backtest.config.holdout_fraction * 100)}%
                    holdout ({backtest.counts.test_positives} positive,{" "}
                    {backtest.counts.test_negatives} negative) was hidden from
                    the calibrated content model, which trained on the other{" "}
                    {backtest.counts.train_ratings} ratings. Ranking metrics
                    reward ordering at least 3.5★ films higher; Brier and ECE
                    measure probability calibration (lower is better). These
                    metrics reflect only films in your rated history, not
                    unrated or future viewing.
                  </p>
                  <dl className="backtest-metrics mt-5 mb-0 grid grid-cols-4 gap-3 max-[680px]:grid-cols-2">
                    <div className="grid gap-1 rounded-lg border border-line bg-surface-soft px-3 py-3">
                      <dt className="text-xs font-medium text-muted">
                        NDCG@10
                      </dt>
                      <dd className="m-0 text-xl font-medium text-ink tabular-nums">
                        {formatMetric(backtest.metrics.ndcg_at_10)}
                      </dd>
                    </div>
                    <div className="grid gap-1 rounded-lg border border-line bg-surface-soft px-3 py-3">
                      <dt className="text-xs font-medium text-muted">
                        Recall@20
                      </dt>
                      <dd className="m-0 text-xl font-medium text-ink tabular-nums">
                        {formatMetric(backtest.metrics.recall_at_20)}
                      </dd>
                    </div>
                    <div className="grid gap-1 rounded-lg border border-line bg-surface-soft px-3 py-3">
                      <dt className="text-xs font-medium text-muted">Brier</dt>
                      <dd className="m-0 text-xl font-medium text-ink tabular-nums">
                        {formatMetric(backtest.metrics.brier)}
                      </dd>
                    </div>
                    <div className="grid gap-1 rounded-lg border border-line bg-surface-soft px-3 py-3">
                      <dt className="text-xs font-medium text-muted">ECE</dt>
                      <dd className="m-0 text-xl font-medium text-ink tabular-nums">
                        {formatMetric(backtest.metrics.ece)}
                      </dd>
                    </div>
                  </dl>
                </section>
              )}
              {!matchItems.length && !backtest && !recommendations.length && (
                <section
                  className="results-empty flex min-h-[min(560px,100%)] h-full flex-col justify-center rounded-xl border border-line bg-surface-soft p-8 wide:min-h-[min(560px,100%)]"
                  aria-labelledby="empty-recommendations-heading"
                >
                  <p className={`${eyebrowClass} mb-3`}>Recommendations</p>
                  <h2
                    className="m-0 max-w-[36rem] font-display text-[clamp(2rem,4vw,3rem)] leading-[1.08] font-medium tracking-[-0.02em] text-ink [text-wrap:balance]"
                    id="empty-recommendations-heading"
                  >
                    Your film picks appear here
                  </h2>
                  <p className="mt-4 mb-0 max-w-[34rem] text-base leading-7 text-muted">
                    Import your Letterboxd ratings to see films that fit your
                    taste, with a short explanation for each recommendation.
                  </p>
                  <div className="empty-steps mt-8 flex flex-wrap gap-x-6 gap-y-3 text-sm text-muted">
                    <span>
                      <b className="mr-1 font-medium text-ink tabular-nums">
                        1
                      </b>
                      Import your ZIP
                    </span>
                    <span>
                      <b className="mr-1 font-medium text-ink tabular-nums">
                        2
                      </b>
                      Review matches
                    </span>
                    <span>
                      <b className="mr-1 font-medium text-ink tabular-nums">
                        3
                      </b>
                      Explore picks
                    </span>
                  </div>
                </section>
              )}
            </div>
          </div>
        </section>
      </main>
      {aboutOpen && (
        <div
          className="fixed inset-0 z-50 grid place-items-center overflow-y-auto bg-[rgb(18_20_17_/_44%)] p-5 animate-[about-fade_160ms_ease]"
          onClick={(event) => {
            if (event.target === event.currentTarget) closeAbout();
          }}
        >
          <div
            className="max-h-[calc(100vh-40px)] w-[min(720px,100%)] overflow-y-auto rounded-2xl shadow-[var(--shadow)] animate-[about-rise_180ms_ease]"
            role="dialog"
            aria-modal="true"
            aria-labelledby="about-heading"
          >
            <AboutCard onClose={closeAbout} />
          </div>
        </div>
      )}
      {overviewItem && (
        <div
          className="fixed inset-0 z-50 grid place-items-center overflow-y-auto bg-[rgb(18_20_17_/_48%)] p-5 backdrop-blur-[2px] animate-[about-fade_160ms_ease]"
          onClick={(event) => {
            if (event.target === event.currentTarget) closeOverview();
          }}
        >
          <div
            className="max-h-[calc(100vh-40px)] w-[min(620px,100%)] overflow-y-auto rounded-2xl shadow-[0_24px_60px_rgb(18_20_17_/_26%)] animate-[about-rise_180ms_ease]"
            role="dialog"
            aria-modal="true"
            aria-labelledby="overview-dialog-heading"
          >
            <OverviewDialog
              item={overviewItem}
              posterUnavailable={Boolean(
                unavailablePosters[overviewItem.tmdb_id],
              )}
              onPosterError={() =>
                setUnavailablePosters((current) => ({
                  ...current,
                  [overviewItem.tmdb_id]: true,
                }))
              }
              onClose={closeOverview}
            />
          </div>
        </div>
      )}
    </>
  );
}
