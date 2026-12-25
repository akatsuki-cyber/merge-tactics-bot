import { useEffect, useMemo, useRef, useState } from "react";
import { AnimatePresence, motion } from "motion/react";
import {
  Copy,
  Download,
  Trash2,
  Search,
  ArrowDownToLine,
  WrapText,
  X,
  Check,
  Terminal,
} from "lucide-react";
import type { LogEntry, LogLevel } from "../lib/types";
import { SPRING_PILL } from "../lib/motion";
import { Button, Card, Kbd, SegmentedControl, type SegmentOption } from "../components/ui/Primitives";
import type { ToastNotice } from "../components/ToastBar";

interface ConsoleViewProps {
  logs: LogEntry[];
  onClear: () => void;
  onRestoreLogs: (snapshot: LogEntry[]) => void;
  onExport: (content: string) => Promise<string>;
  onNotify: (kind: ToastNotice["kind"], text: string, action?: ToastNotice["action"]) => void;
}

const LEVELS: Array<"ALL" | LogLevel> = ["ALL", "INFO", "WARN", "ERROR", "DEBUG"];

function highlightText(text: string, query: string) {
  const q = query.trim();
  if (!q) return text;
  const lower = text.toLowerCase();
  const qLower = q.toLowerCase();
  const parts: Array<{ text: string; match: boolean }> = [];
  let start = 0;
  let idx = lower.indexOf(qLower, start);
  while (idx !== -1) {
    if (idx > start) parts.push({ text: text.slice(start, idx), match: false });
    parts.push({ text: text.slice(idx, idx + q.length), match: true });
    start = idx + q.length;
    idx = lower.indexOf(qLower, start);
  }
  if (start < text.length) parts.push({ text: text.slice(start), match: false });
  return parts.map((p, i) =>
    p.match ? (
      <mark key={i} className="rounded bg-accent/30 px-0.5 text-ink">
        {p.text}
      </mark>
    ) : (
      <span key={i}>{p.text}</span>
    )
  );
}

export function ConsoleView({
  logs,
  onClear,
  onRestoreLogs,
  onExport,
  onNotify,
}: ConsoleViewProps) {
  const [level, setLevel] = useState<"ALL" | LogLevel>("ALL");
  const [tagFilter, setTagFilter] = useState<string>("ALL");
  const [query, setQuery] = useState("");
  const [autoScroll, setAutoScroll] = useState(true);
  const [wrapLines, setWrapLines] = useState(true);
  const [copiedId, setCopiedId] = useState<number | null>(null);

  const scrollContainerRef = useRef<HTMLDivElement | null>(null);
  const endRef = useRef<HTMLDivElement | null>(null);
  const searchInputRef = useRef<HTMLInputElement | null>(null);

  useEffect(() => {
    const onKeyDown = (e: KeyboardEvent) => {
      const tag = (e.target as HTMLElement | null)?.tagName;
      const typing = tag === "INPUT" || tag === "TEXTAREA" || tag === "SELECT";
      if (e.key === "/" && !typing && !e.ctrlKey && !e.metaKey) {
        e.preventDefault();
        searchInputRef.current?.focus();
      } else if (e.key === "Escape" && document.activeElement === searchInputRef.current) {
        setQuery("");
        searchInputRef.current?.blur();
      }
    };
    window.addEventListener("keydown", onKeyDown);
    return () => window.removeEventListener("keydown", onKeyDown);
  }, []);

  const levelCounts = useMemo(() => {
    const counts: Record<"ALL" | LogLevel, number> = {
      ALL: logs.length,
      INFO: 0,
      WARN: 0,
      ERROR: 0,
      DEBUG: 0,
    };
    for (const l of logs) {
      counts[l.level] = (counts[l.level] || 0) + 1;
    }
    return counts;
  }, [logs]);

  const levelOptions = useMemo<Array<SegmentOption<"ALL" | LogLevel>>>(
    () =>
      LEVELS.map((lv) => ({
        value: lv,
        label: (
          <span
            className={
              lv === "ERROR" && levelCounts.ERROR > 0
                ? "text-statusErr"
                : lv === "WARN" && levelCounts.WARN > 0
                ? "text-statusWarn"
                : undefined
            }
          >
            {lv}
          </span>
        ),
        badge: (
          <span className="font-mono text-[10px] opacity-75 tabular-nums">{levelCounts[lv]}</span>
        ),
      })),
    [levelCounts]
  );

  const topTags = useMemo(() => {
    const freq = new Map<string, number>();
    for (const l of logs) {
      if (l.tag) freq.set(l.tag, (freq.get(l.tag) || 0) + 1);
    }
    return [...freq.entries()]
      .sort((a, b) => b[1] - a[1])
      .slice(0, 8)
      .map(([tag, count]) => ({ tag, count }));
  }, [logs]);

  const filtered = useMemo(() => {
    const q = query.trim().toLowerCase();
    return logs.filter((l) => {
      if (level !== "ALL" && l.level !== level) return false;
      if (tagFilter !== "ALL" && l.tag !== tagFilter) return false;
      if (q && !l.message.toLowerCase().includes(q) && !l.tag.toLowerCase().includes(q)) {
        return false;
      }
      return true;
    });
  }, [logs, level, tagFilter, query]);

  useEffect(() => {
    if (autoScroll && endRef.current) {
      endRef.current.scrollIntoView({ behavior: "auto" });
    }
  }, [filtered.length, autoScroll]);

  const handleScroll = () => {
    const el = scrollContainerRef.current;
    if (!el) return;
    const distanceFromBottom = el.scrollHeight - el.scrollTop - el.clientHeight;
    if (distanceFromBottom > 40 && autoScroll) {
      setAutoScroll(false);
    } else if (distanceFromBottom <= 16 && !autoScroll) {
      setAutoScroll(true);
    }
  };

  const jumpToBottom = () => {
    setAutoScroll(true);
    endRef.current?.scrollIntoView({ behavior: "smooth" });
  };

  // Apple Agency & Forgiveness (§16): instant clear with 1-click Undo inside the toast
  const handleClearWithUndo = () => {
    if (logs.length === 0) return;
    const snapshot = [...logs];
    onClear();
    onNotify("info", `${snapshot.length} ligne(s) effacée(s).`, {
      label: "Annuler",
      onClick: () => {
        onRestoreLogs(snapshot);
      },
    });
  };

  const handleCopyAll = async () => {
    const text = filtered.map((l) => `[${l.ts}] [${l.level}] ${l.message}`).join("\n");
    try {
      await navigator.clipboard.writeText(text);
      onNotify("ok", `${filtered.length} ligne(s) copiée(s) dans le presse-papiers.`);
    } catch {
      onNotify("error", "Copie dans le presse-papiers impossible.");
    }
  };

  const handleCopyLine = async (entry: LogEntry) => {
    try {
      await navigator.clipboard.writeText(`[${entry.ts}] [${entry.level}] ${entry.message}`);
      setCopiedId(entry.id);
      window.setTimeout(() => setCopiedId((cur) => (cur === entry.id ? null : cur)), 1400);
    } catch {
      onNotify("error", "Copie impossible.");
    }
  };

  const handleExport = async () => {
    const text = filtered.map((l) => `[${l.ts}] [${l.level}] ${l.message}`).join("\n");
    try {
      const path = await onExport(text);
      onNotify("ok", `Logs exportés : ${path}`);
    } catch (e) {
      onNotify("error", `Erreur export : ${String(e)}`);
    }
  };

  const hasActiveFilters = level !== "ALL" || tagFilter !== "ALL" || query.trim() !== "";

  return (
    <div className="flex h-full flex-col gap-3">
      {/* Controls & Filters Toolbar */}
      <Card className="p-3 space-y-2.5">
        <div className="flex flex-wrap items-center justify-between gap-2">
          <SegmentedControl
            options={levelOptions}
            value={level}
            onChange={setLevel}
            layoutId="console-level-seg"
            size="xs"
          />

          <div className="flex flex-wrap items-center gap-1.5">
            <div className="relative">
              <Search className="pointer-events-none absolute left-2.5 top-1/2 -translate-y-1/2 h-3.5 w-3.5 text-inkMuted" />
              <input
                ref={searchInputRef}
                type="text"
                value={query}
                onChange={(e) => setQuery(e.target.value)}
                placeholder="Filtrer... (/)"
                className="h-7 w-48 rounded-[8px] border border-white/15 bg-canvas/90 pl-8 pr-7 text-xs text-ink placeholder:text-inkMuted/60 focus:border-accent focus:outline-none"
              />
              {query && (
                <button
                  type="button"
                  onClick={() => setQuery("")}
                  aria-label="Effacer la recherche"
                  className="absolute right-1.5 top-1/2 -translate-y-1/2 rounded p-0.5 text-inkMuted hover:text-ink"
                >
                  <X className="h-3 w-3" />
                </button>
              )}
            </div>

            <Button
              variant={wrapLines ? "secondary" : "ghost"}
              size="sm"
              onClick={() => setWrapLines((v) => !v)}
              title="Activer / désactiver le retour à la ligne"
            >
              <WrapText className="h-3.5 w-3.5" />
            </Button>

            <Button
              variant={autoScroll ? "primary" : "secondary"}
              size="sm"
              onClick={() => (autoScroll ? setAutoScroll(false) : jumpToBottom())}
              title="Suivre automatiquement les nouveaux logs"
            >
              <ArrowDownToLine className="h-3.5 w-3.5" />
              Auto-scroll
            </Button>

            <Button variant="secondary" size="sm" onClick={handleCopyAll} disabled={filtered.length === 0}>
              <Copy className="h-3.5 w-3.5" />
              Copier
            </Button>

            <Button variant="secondary" size="sm" onClick={handleExport} disabled={filtered.length === 0}>
              <Download className="h-3.5 w-3.5" />
              Exporter
            </Button>

            <Button
              variant="ghost"
              size="sm"
              onClick={handleClearWithUndo}
              disabled={logs.length === 0}
              title="Vider la console (annulable)"
            >
              <Trash2 className="h-3.5 w-3.5" />
            </Button>
          </div>
        </div>

        {/* Dynamic Tag Filter Strip */}
        {topTags.length > 0 && (
          <div className="flex flex-wrap items-center justify-between gap-2 border-t border-white/[0.06] pt-2">
            <div className="flex flex-wrap items-center gap-1.5">
              <span className="type-overline text-inkMuted mr-0.5">Modules :</span>
              <button
                type="button"
                onClick={() => setTagFilter("ALL")}
                className={`press-tactile rounded-md px-2 py-0.5 font-mono text-[10px] border ${
                  tagFilter === "ALL"
                    ? "border-accent/45 bg-accent/15 text-accent"
                    : "border-white/10 bg-white/[0.03] text-inkMuted hover:text-ink"
                }`}
              >
                TOUS
              </button>
              {topTags.map(({ tag, count }) => (
                <button
                  key={tag}
                  type="button"
                  onClick={() => setTagFilter(tagFilter === tag ? "ALL" : tag)}
                  className={`press-tactile rounded-md px-2 py-0.5 font-mono text-[10px] border ${
                    tagFilter === tag
                      ? "border-accent/45 bg-accent/15 text-accent"
                      : "border-white/10 bg-white/[0.03] text-inkMuted hover:text-ink"
                  }`}
                >
                  {tag} <span className="opacity-70">{count}</span>
                </button>
              ))}
            </div>

            {hasActiveFilters && (
              <button
                type="button"
                onClick={() => {
                  setLevel("ALL");
                  setTagFilter("ALL");
                  setQuery("");
                }}
                className="press-tactile text-[11px] text-accent hover:underline"
              >
                Réinitialiser filtres
              </button>
            )}
          </div>
        )}
      </Card>

      {/* Terminal Output Surface */}
      <Card className="relative flex-1 flex flex-col overflow-hidden bg-canvas/90">
        <div
          ref={scrollContainerRef}
          onScroll={handleScroll}
          className="scroll-edge-y flex-1 overflow-auto p-3 font-mono text-xs leading-relaxed"
        >
          {filtered.length === 0 ? (
            <div className="flex h-full flex-col items-center justify-center gap-2 text-inkMuted">
              <Terminal className="h-6 w-6 opacity-40" />
              <div className="text-xs">
                {logs.length === 0
                  ? "Les flux stdout/stderr du bot apparaîtront ici en temps réel."
                  : "Aucun log ne correspond aux filtres sélectionnés."}
              </div>
              {hasActiveFilters && (
                <Button
                  variant="ghost"
                  size="sm"
                  onClick={() => {
                    setLevel("ALL");
                    setTagFilter("ALL");
                    setQuery("");
                  }}
                >
                  Afficher tous les logs
                </Button>
              )}
            </div>
          ) : (
            <div className="space-y-0.5 py-1">
              {filtered.map((entry) => (
                <div
                  key={entry.id}
                  className={`group flex items-start gap-2.5 rounded-md px-2 py-0.5 transition-colors ${
                    entry.level === "ERROR"
                      ? "bg-statusErr/10 hover:bg-statusErr/15"
                      : entry.level === "WARN"
                      ? "bg-statusWarn/10 hover:bg-statusWarn/15"
                      : "hover:bg-white/[0.04]"
                  }`}
                >
                  <span className="shrink-0 text-inkMuted/85 tabular-nums select-none">
                    {entry.ts}
                  </span>
                  <span
                    className={`w-11 shrink-0 font-semibold select-none ${
                      entry.level === "ERROR"
                        ? "text-statusErr"
                        : entry.level === "WARN"
                        ? "text-statusWarn"
                        : entry.level === "DEBUG"
                        ? "text-inkMuted"
                        : "text-accent"
                    }`}
                  >
                    {entry.level}
                  </span>
                  <span className="shrink-0 rounded bg-white/[0.06] px-1.5 py-0 text-[10px] text-inkMuted border border-white/10">
                    {entry.tag}
                  </span>
                  <span
                    className={`flex-1 text-ink/95 ${
                      wrapLines ? "break-all whitespace-pre-wrap" : "whitespace-pre"
                    }`}
                  >
                    {highlightText(entry.message, query)}
                  </span>
                  <button
                    type="button"
                    onClick={() => handleCopyLine(entry)}
                    title="Copier cette ligne"
                    className="press-tactile opacity-0 group-hover:opacity-100 shrink-0 rounded p-0.5 text-inkMuted hover:text-ink hover:bg-white/10"
                  >
                    {copiedId === entry.id ? (
                      <Check className="h-3 w-3 text-statusOk" />
                    ) : (
                      <Copy className="h-3 w-3" />
                    )}
                  </button>
                </div>
              ))}
              <div ref={endRef} />
            </div>
          )}
        </div>

        {/* Translucent Floating Jump-to-Bottom Pill with symmetric spring enter/exit */}
        <AnimatePresence>
          {!autoScroll && filtered.length > 0 && (
            <motion.button
              key="jump-bottom"
              type="button"
              initial={{ opacity: 0, y: 10, scale: 0.92 }}
              animate={{ opacity: 1, y: 0, scale: 1 }}
              exit={{ opacity: 0, y: 8, scale: 0.94 }}
              transition={SPRING_PILL}
              onClick={jumpToBottom}
              className="material-pill press-tactile absolute bottom-10 right-4 inline-flex items-center gap-1.5 rounded-full border-accent/45 px-3 py-1.5 text-xs font-medium text-accent"
            >
              <ArrowDownToLine className="h-3.5 w-3.5" />
              Revenir en bas
            </motion.button>
          )}
        </AnimatePresence>

        {/* Crisp Terminal Status Bar */}
        <div className="flex items-center justify-between border-t border-white/[0.06] bg-surface/75 px-3 py-1.5 type-caption text-inkMuted">
          <span className="font-mono tabular-nums">
            Affichés : {filtered.length} / {logs.length} ligne(s)
          </span>
          <span className="hidden sm:inline-flex items-center gap-1.5">
            Raccourci recherche : <Kbd>/</Kbd>
          </span>
        </div>
      </Card>
    </div>
  );
}
