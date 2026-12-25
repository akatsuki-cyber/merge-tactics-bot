import { useMemo, useState } from "react";
import {
  Bug,
  CheckCircle2,
  Clock,
  AlertTriangle,
  Search,
  RefreshCw,
  Wrench,
  History,
} from "lucide-react";
import type { BugEntry, BugRegistryPayload, BugStatus } from "../lib/types";
import { Button, Card } from "../components/ui/Primitives";

interface BugsViewProps {
  registry: BugRegistryPayload;
  onRefresh: () => void;
}

type StatusFilter = "all" | BugStatus;
type SortKey = "occurrences" | "status" | "last_seen";

const STATUS_META: Record<
  BugStatus,
  { label: string; badgeCls: string; rank: number }
> = {
  open: {
    label: "Ouvert",
    badgeCls: "border-statusErr/40 bg-statusErr/15 text-statusErr",
    rank: 0,
  },
  to_test: {
    label: "À tester",
    badgeCls: "border-statusWarn/40 bg-statusWarn/15 text-statusWarn",
    rank: 1,
  },
  fixed: {
    label: "Réglé",
    badgeCls: "border-statusOk/40 bg-statusOk/15 text-statusOk",
    rank: 2,
  },
};

function severityBadge(sev: string): string {
  if (sev === "P0") return "border-statusErr/40 bg-statusErr/10 text-statusErr";
  if (sev === "P1") return "border-statusWarn/40 bg-statusWarn/10 text-statusWarn";
  return "border-borderStrong bg-canvas text-inkMuted";
}

export function BugsView({ registry, onRefresh }: BugsViewProps) {
  const [statusFilter, setStatusFilter] = useState<StatusFilter>("all");
  const [catFilter, setCatFilter] = useState<string>("all");
  const [sortBy, setSortBy] = useState<SortKey>("occurrences");
  const [query, setQuery] = useState("");

  const bugs = registry.bugs ?? [];
  const sessions = registry.sessions ?? [];

  const counts = useMemo(() => {
    const fixed = bugs.filter((b) => b.status === "fixed").length;
    const toTest = bugs.filter((b) => b.status === "to_test").length;
    const open = bugs.filter((b) => b.status === "open").length;
    const totalOcc = bugs.reduce((acc, b) => acc + (b.occurrences || 0), 0);
    return { total: bugs.length, fixed, toTest, open, totalOcc };
  }, [bugs]);

  const categories = useMemo(() => {
    const map = new Map<string, string>();
    for (const b of bugs) {
      map.set(b.category, b.category_label);
    }
    return Array.from(map.entries());
  }, [bugs]);

  const filtered = useMemo(() => {
    const q = query.trim().toLowerCase();
    const list = bugs.filter((b) => {
      if (statusFilter !== "all" && b.status !== statusFilter) return false;
      if (catFilter !== "all" && b.category !== catFilter) return false;
      if (q) {
        const hay = `${b.id} ${b.title} ${b.symptom} ${b.fix_summary} ${b.tech_ref} ${b.category_label}`.toLowerCase();
        if (!hay.includes(q)) return false;
      }
      return true;
    });

    return [...list].sort((a: BugEntry, b: BugEntry) => {
      if (sortBy === "status") {
        const ra = STATUS_META[a.status]?.rank ?? 9;
        const rb = STATUS_META[b.status]?.rank ?? 9;
        if (ra !== rb) return ra - rb;
        return b.occurrences - a.occurrences;
      }
      if (sortBy === "last_seen") {
        return b.last_seen.localeCompare(a.last_seen) || b.occurrences - a.occurrences;
      }
      return b.occurrences - a.occurrences || (STATUS_META[a.status]?.rank ?? 9) - (STATUS_META[b.status]?.rank ?? 9);
    });
  }, [bugs, statusFilter, catFilter, sortBy, query]);

  return (
    <div className="space-y-4">
      {/* KPI Header */}
      <div className="grid grid-cols-2 gap-3 lg:grid-cols-4">
        <Card className="p-3.5">
          <div className="flex items-center justify-between text-[11px] uppercase tracking-wider text-inkMuted">
            <span>Bugs répertoriés</span>
            <Bug className="h-3.5 w-3.5 text-inkMuted" />
          </div>
          <div className="mt-1 text-2xl font-semibold text-ink tabular-nums">{counts.total}</div>
          <div className="mt-0.5 text-xs text-inkMuted tabular-nums">
            {counts.totalOcc} occurrences observées
          </div>
        </Card>

        <Card className="p-3.5">
          <div className="flex items-center justify-between text-[11px] uppercase tracking-wider text-inkMuted">
            <span>Réglés & confirmés</span>
            <CheckCircle2 className="h-3.5 w-3.5 text-statusOk" />
          </div>
          <div className="mt-1 text-2xl font-semibold text-statusOk tabular-nums">{counts.fixed}</div>
          <div className="mt-0.5 text-xs text-inkMuted">Validés en conditions réelles</div>
        </Card>

        <Card className="p-3.5">
          <div className="flex items-center justify-between text-[11px] uppercase tracking-wider text-inkMuted">
            <span>À tester au prochain run</span>
            <Clock className="h-3.5 w-3.5 text-statusWarn" />
          </div>
          <div className="mt-1 text-2xl font-semibold text-statusWarn tabular-nums">{counts.toTest}</div>
          <div className="mt-0.5 text-xs text-inkMuted">Corrigés dans le code</div>
        </Card>

        <Card className="p-3.5">
          <div className="flex items-center justify-between text-[11px] uppercase tracking-wider text-inkMuted">
            <span>Ouverts</span>
            <AlertTriangle className="h-3.5 w-3.5 text-statusErr" />
          </div>
          <div className="mt-1 text-2xl font-semibold text-statusErr tabular-nums">{counts.open}</div>
          <div className="mt-0.5 text-xs text-inkMuted">
            MAJ : {registry.updated_at || "—"}
          </div>
        </Card>
      </div>

      {/* Filter & Search Bar */}
      <Card className="p-3.5">
        <div className="flex flex-wrap items-center justify-between gap-3">
          <div className="flex flex-wrap items-center gap-1.5">
            {(
              [
                { id: "all", label: `Tous (${counts.total})` },
                { id: "open", label: `Ouverts (${counts.open})` },
                { id: "to_test", label: `À tester (${counts.toTest})` },
                { id: "fixed", label: `Réglés (${counts.fixed})` },
              ] as Array<{ id: StatusFilter; label: string }>
            ).map((f) => (
              <button
                key={f.id}
                type="button"
                onClick={() => setStatusFilter(f.id)}
                className={`rounded-md border px-2.5 py-1 text-xs font-medium transition-colors ${
                  statusFilter === f.id
                    ? "border-accent bg-accent/15 text-accent"
                    : "border-borderSubtle bg-canvas text-inkMuted hover:text-ink hover:bg-surfaceHover"
                }`}
              >
                {f.label}
              </button>
            ))}
          </div>

          <div className="flex flex-wrap items-center gap-2">
            <select
              value={catFilter}
              onChange={(e) => setCatFilter(e.target.value)}
              className="h-8 rounded-md border border-borderSubtle bg-canvas px-2 text-xs text-ink focus:border-accent focus:outline-none"
            >
              <option value="all">Toutes catégories</option>
              {categories.map(([key, label]) => (
                <option key={key} value={key}>
                  {label}
                </option>
              ))}
            </select>

            <select
              value={sortBy}
              onChange={(e) => setSortBy(e.target.value as SortKey)}
              className="h-8 rounded-md border border-borderSubtle bg-canvas px-2 text-xs text-ink focus:border-accent focus:outline-none"
            >
              <option value="occurrences">Tri : Plus fréquents</option>
              <option value="status">Tri : Ouverts d'abord</option>
              <option value="last_seen">Tri : Dernière observation</option>
            </select>

            <div className="relative">
              <Search className="pointer-events-none absolute left-2.5 top-1/2 h-3.5 w-3.5 -translate-y-1/2 text-inkMuted" />
              <input
                type="text"
                value={query}
                maxLength={80}
                onChange={(e) => setQuery(e.target.value)}
                placeholder="Rechercher un bug..."
                className="h-8 w-44 rounded-md border border-borderSubtle bg-canvas pl-8 pr-2.5 text-xs text-ink placeholder:text-inkMuted/60 focus:border-accent focus:outline-none"
              />
            </div>

            <Button variant="ghost" size="sm" onClick={onRefresh}>
              <RefreshCw className="h-3.5 w-3.5" />
            </Button>
          </div>
        </div>
      </Card>

      {/* Bug Registry List */}
      <div className="space-y-2.5">
        {filtered.length === 0 ? (
          <Card className="p-8 text-center text-xs text-inkMuted">
            Aucun bug ne correspond aux filtres sélectionnés.
          </Card>
        ) : (
          filtered.map((b) => {
            const st = STATUS_META[b.status] ?? STATUS_META.open;
            return (
              <Card key={b.id} className="p-4">
                <div className="flex flex-wrap items-start justify-between gap-2">
                  <div className="flex flex-wrap items-center gap-2">
                    <span className={`rounded border px-2 py-0.5 text-[11px] font-semibold ${st.badgeCls}`}>
                      {st.label}
                    </span>
                    <span className={`rounded border px-1.5 py-0.5 font-mono text-[10px] font-semibold ${severityBadge(b.severity)}`}>
                      {b.severity}
                    </span>
                    <span className="rounded border border-borderSubtle bg-canvas px-2 py-0.5 text-[11px] text-inkMuted">
                      {b.category_label}
                    </span>
                    <span className="font-mono text-[11px] text-inkMuted">{b.id}</span>
                  </div>

                  <div className="flex items-center gap-2 text-xs tabular-nums">
                    <span className="rounded bg-canvas border border-borderSubtle px-2 py-0.5 font-mono font-semibold text-ink">
                      Vu {b.occurrences}×
                    </span>
                    <span className="font-mono text-[11px] text-inkMuted">
                      Dernier : {b.last_seen}
                    </span>
                  </div>
                </div>

                <h3 className="mt-2 text-sm font-semibold text-ink">{b.title}</h3>
                <p className="mt-1 text-xs text-inkMuted leading-relaxed">{b.symptom}</p>

                <div className="mt-2.5 flex flex-wrap items-center justify-between gap-2 rounded-md border border-borderSubtle/70 bg-canvas px-3 py-2 text-xs">
                  <span className="flex items-center gap-1.5 text-ink">
                    <Wrench className="h-3.5 w-3.5 shrink-0 text-accent" />
                    <span>{b.fix_summary}</span>
                  </span>
                  <span className="font-mono text-[11px] text-inkMuted">{b.tech_ref}</span>
                </div>
              </Card>
            );
          })
        )}
      </div>

      {/* Audit Sessions Timeline */}
      <Card className="p-4">
        <div className="mb-3 flex items-center gap-2">
          <History className="h-4 w-4 text-accent" />
          <h2 className="text-sm font-semibold text-ink">Historique des sessions de test</h2>
        </div>

        <div className="overflow-x-auto">
          <table className="w-full text-left text-xs">
            <thead>
              <tr className="border-b border-borderSubtle text-[11px] uppercase tracking-wider text-inkMuted">
                <th className="py-2 pr-3 font-medium">Date & heure</th>
                <th className="py-2 pr-3 font-medium">Session</th>
                <th className="py-2 pr-3 font-medium">Résultat</th>
                <th className="py-2 font-medium">Observations clés</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-borderSubtle/60">
              {sessions.map((s) => (
                <tr key={`${s.timestamp}-${s.label}`} className="hover:bg-surfaceHover/40">
                  <td className="py-2 pr-3 font-mono text-[11px] text-inkMuted whitespace-nowrap tabular-nums">
                    {s.timestamp}
                  </td>
                  <td className="py-2 pr-3 font-medium text-ink whitespace-nowrap">{s.label}</td>
                  <td className="py-2 pr-3 text-accent whitespace-nowrap">{s.result}</td>
                  <td className="py-2 text-inkMuted">{s.notes}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </Card>
    </div>
  );
}
