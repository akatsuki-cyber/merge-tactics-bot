import { useEffect, useMemo, useRef, useState } from "react";
import { Copy, Download, Trash2, Search, ArrowDownToLine } from "lucide-react";
import type { LogEntry, LogLevel } from "../lib/types";
import { Button, Card } from "../components/ui/Primitives";

interface ConsoleViewProps {
  logs: LogEntry[];
  onClear: () => void;
  onExport: (content: string) => Promise<string>;
}

const LEVELS: Array<"ALL" | LogLevel> = ["ALL", "INFO", "WARN", "ERROR", "DEBUG"];

export function ConsoleView({ logs, onClear, onExport }: ConsoleViewProps) {
  const [level, setLevel] = useState<"ALL" | LogLevel>("ALL");
  const [query, setQuery] = useState("");
  const [autoScroll, setAutoScroll] = useState(true);
  const [notice, setNotice] = useState<string | null>(null);
  const endRef = useRef<HTMLDivElement | null>(null);

  const filtered = useMemo(() => {
    const q = query.trim().toLowerCase();
    return logs.filter((l) => {
      if (level !== "ALL" && l.level !== level) return false;
      if (q && !l.message.toLowerCase().includes(q) && !l.tag.toLowerCase().includes(q)) {
        return false;
      }
      return true;
    });
  }, [logs, level, query]);

  useEffect(() => {
    if (autoScroll && endRef.current) {
      endRef.current.scrollIntoView({ behavior: "auto" });
    }
  }, [filtered.length, autoScroll]);

  const showNotice = (msg: string) => {
    setNotice(msg);
    window.setTimeout(() => setNotice(null), 2600);
  };

  const handleCopy = async () => {
    const text = filtered.map((l) => `[${l.ts}] [${l.level}] ${l.message}`).join("\n");
    try {
      await navigator.clipboard.writeText(text);
      showNotice(`${filtered.length} lignes copiées`);
    } catch {
      showNotice("Copie impossible");
    }
  };

  const handleExport = async () => {
    const text = filtered.map((l) => `[${l.ts}] [${l.level}] ${l.message}`).join("\n");
    try {
      const path = await onExport(text);
      showNotice(`Exporté : ${path}`);
    } catch (e) {
      showNotice(`Erreur export : ${String(e)}`);
    }
  };

  return (
    <div className="flex h-full flex-col gap-3">
      <Card className="p-3">
        <div className="flex flex-wrap items-center justify-between gap-2">
          <div className="flex flex-wrap items-center gap-1.5">
            {LEVELS.map((lv) => (
              <button
                key={lv}
                type="button"
                onClick={() => setLevel(lv)}
                className={`rounded-md px-2.5 py-1 text-xs font-medium border transition-colors ${
                  level === lv
                    ? "border-accent/50 bg-accent/15 text-accent"
                    : "border-borderSubtle bg-canvas text-inkMuted hover:text-ink"
                }`}
              >
                {lv}
              </button>
            ))}
          </div>

          <div className="flex flex-wrap items-center gap-2">
            <div className="relative">
              <Search className="pointer-events-none absolute left-2.5 top-2 h-3.5 w-3.5 text-inkMuted" />
              <input
                type="text"
                value={query}
                onChange={(e) => setQuery(e.target.value)}
                placeholder="Rechercher..."
                className="h-7 w-48 rounded-md border border-borderSubtle bg-canvas pl-8 pr-2.5 text-xs text-ink placeholder:text-inkMuted focus:border-accent focus:outline-none"
              />
            </div>

            <Button
              variant={autoScroll ? "primary" : "secondary"}
              size="sm"
              onClick={() => setAutoScroll((v) => !v)}
            >
              <ArrowDownToLine className="h-3.5 w-3.5" />
              Auto-scroll
            </Button>

            <Button variant="secondary" size="sm" onClick={handleCopy} disabled={filtered.length === 0}>
              <Copy className="h-3.5 w-3.5" />
              Copier
            </Button>

            <Button variant="secondary" size="sm" onClick={handleExport} disabled={filtered.length === 0}>
              <Download className="h-3.5 w-3.5" />
              Exporter
            </Button>

            <Button variant="ghost" size="sm" onClick={onClear} disabled={logs.length === 0}>
              <Trash2 className="h-3.5 w-3.5" />
            </Button>
          </div>
        </div>
        {notice && <div className="mt-2 text-xs text-accent">{notice}</div>}
      </Card>

      <Card className="flex-1 overflow-hidden bg-canvas">
        <div className="h-full overflow-y-auto p-3 font-mono text-xs leading-relaxed">
          {filtered.length === 0 ? (
            <div className="flex h-full items-center justify-center text-inkMuted">
              Aucun log ne correspond au filtre actuel.
            </div>
          ) : (
            filtered.map((entry) => (
              <div key={entry.id} className="flex gap-2.5 py-0.5 hover:bg-surface/60 px-1 rounded">
                <span className="shrink-0 text-inkMuted tabular-nums">{entry.ts}</span>
                <span
                  className={`w-11 shrink-0 font-semibold ${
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
                <span className="text-ink/95 break-all whitespace-pre-wrap">{entry.message}</span>
              </div>
            ))
          )}
          <div ref={endRef} />
        </div>
      </Card>
    </div>
  );
}
