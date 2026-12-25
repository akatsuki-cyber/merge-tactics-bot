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
  ChevronRight,
  Layers,
  ShoppingBag,
  Eye,
  Shield,
  Plus,
  X,
  Radio,
} from "lucide-react";
import type {
  BugEntry,
  BugRegistryPayload,
  BugStatus,
  NewBugInput,
} from "../lib/types";
import { Button, Card } from "../components/ui/Primitives";

interface BugsViewProps {
  registry: BugRegistryPayload;
  onRefresh: () => void;
  onUpdateStatus: (bugId: string, next: BugStatus) => Promise<void>;
  onAddBug: (input: NewBugInput) => Promise<void>;
}

type StatusFilter = "all" | BugStatus;
type SortKey = "occurrences" | "status" | "last_seen";
type SubTab = "bugs" | "sessions";

const STATUS_META: Record<
  BugStatus,
  { label: string; dotCls: string; pillCls: string; rank: number }
> = {
  open: {
    label: "Ouvert",
    dotCls: "bg-statusErr",
    pillCls: "border-statusErr/40 bg-statusErr/15 text-statusErr",
    rank: 0,
  },
  to_test: {
    label: "À tester",
    dotCls: "bg-statusWarn",
    pillCls: "border-statusWarn/40 bg-statusWarn/15 text-statusWarn",
    rank: 1,
  },
  fixed: {
    label: "Réglé",
    dotCls: "bg-statusOk",
    pillCls: "border-statusOk/40 bg-statusOk/15 text-statusOk",
    rank: 2,
  },
};

const CATEGORIES: Array<{
  id: NewBugInput["category"];
  label: string;
  icon: typeof Layers;
}> = [
  { id: "board", label: "Plateau & Swaps", icon: Layers },
  { id: "shop", label: "Shop & Économie", icon: ShoppingBag },
  { id: "vision", label: "Vision & Étoiles", icon: Eye },
  { id: "equip_net", label: "Équipements & Réseau", icon: Shield },
];

function severityBadge(sev: string): string {
  if (sev === "P0") return "border-statusErr/40 bg-statusErr/10 text-statusErr";
  if (sev === "P1") return "border-statusWarn/40 bg-statusWarn/10 text-statusWarn";
  return "border-borderStrong bg-canvas text-inkMuted";
}

export function BugsView({
  registry,
  onRefresh,
  onUpdateStatus,
  onAddBug,
}: BugsViewProps) {
  const [subTab, setSubTab] = useState<SubTab>("bugs");
  const [statusFilter, setStatusFilter] = useState<StatusFilter>("all");
  const [catFilter, setCatFilter] = useState<string>("all");
  const [sortBy, setSortBy] = useState<SortKey>("status");
  const [query, setQuery] = useState("");
  const [expandedIds, setExpandedIds] = useState<Record<string, boolean>>({});
  const [updatingId, setUpdatingId] = useState<string | null>(null);
  const [showAddForm, setShowAddForm] = useState(false);
  const [addBusy, setAddBusy] = useState(false);
  const [feedback, setFeedback] = useState<{ ok: boolean; msg: string } | null>(null);

  const [newCat, setNewCat] = useState<NewBugInput["category"]>("board");
  const [newSev, setNewSev] = useState<NewBugInput["severity"]>("P1");
  const [newTitle, setNewTitle] = useState("");
  const [newSymptom, setNewSymptom] = useState("");
  const [newTechRef, setNewTechRef] = useState("");

  const bugs = registry.bugs ?? [];
  const sessions = registry.sessions ?? [];

  const counts = useMemo(() => {
    const fixed = bugs.filter((b) => b.status === "fixed").length;
    const toTest = bugs.filter((b) => b.status === "to_test").length;
    const open = bugs.filter((b) => b.status === "open").length;
    const totalOcc = bugs.reduce((acc, b) => acc + (b.occurrences || 0), 0);
    const byCat: Record<string, number> = {};
    for (const b of bugs) {
      byCat[b.category] = (byCat[b.category] || 0) + 1;
    }
    return { total: bugs.length, fixed, toTest, open, totalOcc, byCat };
  }, [bugs]);

  const filtered = useMemo(() => {
    const q = query.trim().toLowerCase();
    const list = bugs.filter((b) => {
      if (statusFilter !== "all" && b.status !== statusFilter) return false;
      if (catFilter !== "all" && b.category !== catFilter) return false;
      if (q) {
        const hay =
          `${b.id} ${b.title} ${b.symptom} ${b.fix_summary} ${b.tech_ref} ${b.category_label}`.toLowerCase();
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
      return (
        b.occurrences - a.occurrences ||
        (STATUS_META[a.status]?.rank ?? 9) - (STATUS_META[b.status]?.rank ?? 9)
      );
    });
  }, [bugs, statusFilter, catFilter, sortBy, query]);

  const toggleExpand = (id: string) => {
    setExpandedIds((prev) => ({ ...prev, [id]: !prev[id] }));
  };

  const anyExpanded = filtered.some((b) => expandedIds[b.id]);

  const toggleAllVisible = () => {
    if (anyExpanded) {
      setExpandedIds({});
    } else {
      const next: Record<string, boolean> = {};
      for (const b of filtered) next[b.id] = true;
      setExpandedIds(next);
    }
  };

  const notify = (ok: boolean, msg: string) => {
    setFeedback({ ok, msg });
    window.setTimeout(() => setFeedback(null), 3200);
  };

  const handleStatusChange = async (bugId: string, nextStatus: BugStatus) => {
    setUpdatingId(bugId);
    try {
      await onUpdateStatus(bugId, nextStatus);
      notify(true, `${bugId} passé en « ${STATUS_META[nextStatus].label} » (enregistré sans recompiler)`);
    } catch (e) {
      notify(false, String(e instanceof Error ? e.message : e));
    } finally {
      setUpdatingId(null);
    }
  };

  const handleCreateBug = async (e: React.FormEvent) => {
    e.preventDefault();
    if (newTitle.trim().length < 3 || newSymptom.trim().length < 3) {
      notify(false, "Remplis au moins le titre et la description (3 caractères min.).");
      return;
    }
    setAddBusy(true);
    try {
      await onAddBug({
        category: newCat,
        severity: newSev,
        title: newTitle.trim(),
        symptom: newSymptom.trim(),
        tech_ref: newTechRef.trim(),
      });
      setNewTitle("");
      setNewSymptom("");
      setNewTechRef("");
      setShowAddForm(false);
      notify(true, "Nouveau bug enregistré dans data/bugs_registry.json (visible en direct)");
    } catch (err) {
      notify(false, String(err instanceof Error ? err.message : err));
    } finally {
      setAddBusy(false);
    }
  };

  const isLive = registry.source !== "embedded";

  return (
    <div className="space-y-4">
      {/* Top Bar: Sub-tabs + Live-sync indicator + Actions */}
      <div className="flex flex-wrap items-center justify-between gap-3">
        <div className="flex items-center gap-1 rounded-md border border-borderSubtle bg-surface p-1">
          <button
            type="button"
            onClick={() => setSubTab("bugs")}
            className={`inline-flex items-center gap-1.5 rounded px-3 py-1.5 text-xs font-medium transition-colors ${
              subTab === "bugs"
                ? "bg-accent/15 text-accent"
                : "text-inkMuted hover:text-ink"
            }`}
          >
            <Bug className="h-3.5 w-3.5" />
            Bugs ({counts.total})
          </button>
          <button
            type="button"
            onClick={() => setSubTab("sessions")}
            className={`inline-flex items-center gap-1.5 rounded px-3 py-1.5 text-xs font-medium transition-colors ${
              subTab === "sessions"
                ? "bg-accent/15 text-accent"
                : "text-inkMuted hover:text-ink"
            }`}
          >
            <History className="h-3.5 w-3.5" />
            Sessions de test ({sessions.length})
          </button>
        </div>

        <div className="flex flex-wrap items-center gap-2">
          <span
            title="Le dashboard surveille data/bugs_registry.json en direct : tout nouveau bug s'affiche sans jamais recompiler le .exe."
            className={`inline-flex items-center gap-1.5 rounded-md border px-2.5 py-1 text-[11px] font-medium ${
              isLive
                ? "border-statusOk/35 bg-statusOk/10 text-statusOk"
                : "border-statusWarn/35 bg-statusWarn/10 text-statusWarn"
            }`}
          >
            <Radio className="h-3 w-3" />
            {isLive ? "Sync live · sans recompiler" : "Snapshot intégré"}
            {registry.updated_at && (
              <span className="font-mono text-[10px] opacity-80">· {registry.updated_at}</span>
            )}
          </span>

          {subTab === "bugs" && (
            <Button
              variant={showAddForm ? "secondary" : "primary"}
              size="sm"
              onClick={() => setShowAddForm((v) => !v)}
            >
              {showAddForm ? <X className="h-3.5 w-3.5" /> : <Plus className="h-3.5 w-3.5" />}
              {showAddForm ? "Fermer" : "Signaler un bug"}
            </Button>
          )}

          <Button variant="ghost" size="sm" onClick={onRefresh} title="Recharger data/bugs_registry.json">
            <RefreshCw className="h-3.5 w-3.5" />
          </Button>
        </div>
      </div>

      {feedback && (
        <div
          className={`flex items-center gap-2 rounded-md border px-3 py-2 text-xs ${
            feedback.ok
              ? "border-statusOk/40 bg-statusOk/10 text-statusOk"
              : "border-statusErr/40 bg-statusErr/10 text-statusErr"
          }`}
        >
          {feedback.ok ? (
            <CheckCircle2 className="h-4 w-4 shrink-0" />
          ) : (
            <AlertTriangle className="h-4 w-4 shrink-0" />
          )}
          <span>{feedback.msg}</span>
        </div>
      )}

      {/* Optional Add-Bug Drawer */}
      {showAddForm && subTab === "bugs" && (
        <Card className="p-4 border-accent/35">
          <div className="mb-3 flex items-center justify-between">
            <div>
              <h3 className="text-sm font-semibold text-ink">Ajouter un nouveau bug au registre</h3>
              <p className="text-xs text-inkMuted">
                Enregistré en direct dans data/bugs_registry.json (aucune recompilation nécessaire).
              </p>
            </div>
          </div>

          <form onSubmit={handleCreateBug} className="space-y-3" autoComplete="off">
            <div className="grid grid-cols-1 gap-2.5 md:grid-cols-12">
              <div className="md:col-span-4">
                <label className="mb-1 block text-[11px] font-medium text-inkMuted">Catégorie</label>
                <select
                  value={newCat}
                  onChange={(e) => setNewCat(e.target.value as NewBugInput["category"])}
                  className="h-9 w-full rounded-md border border-borderSubtle bg-canvas px-2.5 text-xs text-ink focus:border-accent focus:outline-none"
                >
                  {CATEGORIES.map((c) => (
                    <option key={c.id} value={c.id}>
                      {c.label}
                    </option>
                  ))}
                </select>
              </div>
              <div className="md:col-span-2">
                <label className="mb-1 block text-[11px] font-medium text-inkMuted">Gravité</label>
                <select
                  value={newSev}
                  onChange={(e) => setNewSev(e.target.value as NewBugInput["severity"])}
                  className="h-9 w-full rounded-md border border-borderSubtle bg-canvas px-2.5 text-xs text-ink focus:border-accent focus:outline-none"
                >
                  <option value="P0">P0 Critique</option>
                  <option value="P1">P1 Majeur</option>
                  <option value="P2">P2 Mineur</option>
                </select>
              </div>
              <div className="md:col-span-6">
                <label className="mb-1 block text-[11px] font-medium text-inkMuted">
                  Titre court (français clair)
                </label>
                <input
                  type="text"
                  value={newTitle}
                  maxLength={120}
                  onChange={(e) => setNewTitle(e.target.value)}
                  placeholder="Ex. Le bot vend un 2★ par erreur au Round 5"
                  className="h-9 w-full rounded-md border border-borderSubtle bg-canvas px-3 text-xs text-ink focus:border-accent focus:outline-none"
                />
              </div>
            </div>

            <div className="grid grid-cols-1 gap-2.5 md:grid-cols-12">
              <div className="md:col-span-8">
                <label className="mb-1 block text-[11px] font-medium text-inkMuted">
                  Ce qui se passe en jeu
                </label>
                <input
                  type="text"
                  value={newSymptom}
                  maxLength={500}
                  onChange={(e) => setNewSymptom(e.target.value)}
                  placeholder="Description précise observée pendant le match..."
                  className="h-9 w-full rounded-md border border-borderSubtle bg-canvas px-3 text-xs text-ink focus:border-accent focus:outline-none"
                />
              </div>
              <div className="md:col-span-4">
                <label className="mb-1 block text-[11px] font-medium text-inkMuted">
                  Repère technique (optionnel)
                </label>
                <input
                  type="text"
                  value={newTechRef}
                  maxLength={160}
                  onChange={(e) => setNewTechRef(e.target.value)}
                  placeholder="core/strategy.py"
                  className="h-9 w-full rounded-md border border-borderSubtle bg-canvas px-3 font-mono text-xs text-ink focus:border-accent focus:outline-none"
                />
              </div>
            </div>

            <div className="flex justify-end gap-2">
              <Button type="button" variant="ghost" size="sm" onClick={() => setShowAddForm(false)}>
                Annuler
              </Button>
              <Button type="submit" variant="primary" size="sm" disabled={addBusy}>
                Enregistrer le bug
              </Button>
            </div>
          </form>
        </Card>
      )}

      {subTab === "bugs" ? (
        <>
          {/* Clickable KPI / Status Strip (explains the 1 + 5 sidebar numbers immediately!) */}
          <div className="grid grid-cols-2 gap-2.5 lg:grid-cols-4">
            <button
              type="button"
              onClick={() => setStatusFilter(statusFilter === "open" ? "all" : "open")}
              className={`rounded-lg border p-3 text-left transition-colors ${
                statusFilter === "open"
                  ? "border-statusErr bg-statusErr/10"
                  : "border-borderSubtle bg-surface hover:bg-surfaceHover/60"
              }`}
            >
              <div className="flex items-center justify-between text-[11px] uppercase tracking-wider text-inkMuted">
                <span>Ouverts</span>
                <AlertTriangle className="h-3.5 w-3.5 text-statusErr" />
              </div>
              <div className="mt-1 flex items-baseline justify-between">
                <span className="text-xl font-semibold text-statusErr tabular-nums">{counts.open}</span>
                <span className="text-[11px] text-inkMuted">À corriger</span>
              </div>
            </button>

            <button
              type="button"
              onClick={() => setStatusFilter(statusFilter === "to_test" ? "all" : "to_test")}
              className={`rounded-lg border p-3 text-left transition-colors ${
                statusFilter === "to_test"
                  ? "border-statusWarn bg-statusWarn/10"
                  : "border-borderSubtle bg-surface hover:bg-surfaceHover/60"
              }`}
            >
              <div className="flex items-center justify-between text-[11px] uppercase tracking-wider text-inkMuted">
                <span>À tester</span>
                <Clock className="h-3.5 w-3.5 text-statusWarn" />
              </div>
              <div className="mt-1 flex items-baseline justify-between">
                <span className="text-xl font-semibold text-statusWarn tabular-nums">{counts.toTest}</span>
                <span className="text-[11px] text-inkMuted">Prochain run</span>
              </div>
            </button>

            <button
              type="button"
              onClick={() => setStatusFilter(statusFilter === "fixed" ? "all" : "fixed")}
              className={`rounded-lg border p-3 text-left transition-colors ${
                statusFilter === "fixed"
                  ? "border-statusOk bg-statusOk/10"
                  : "border-borderSubtle bg-surface hover:bg-surfaceHover/60"
              }`}
            >
              <div className="flex items-center justify-between text-[11px] uppercase tracking-wider text-inkMuted">
                <span>Réglés</span>
                <CheckCircle2 className="h-3.5 w-3.5 text-statusOk" />
              </div>
              <div className="mt-1 flex items-baseline justify-between">
                <span className="text-xl font-semibold text-statusOk tabular-nums">{counts.fixed}</span>
                <span className="text-[11px] text-inkMuted">Confirmés</span>
              </div>
            </button>

            <button
              type="button"
              onClick={() => setStatusFilter("all")}
              className={`rounded-lg border p-3 text-left transition-colors ${
                statusFilter === "all"
                  ? "border-accent bg-accent/10"
                  : "border-borderSubtle bg-surface hover:bg-surfaceHover/60"
              }`}
            >
              <div className="flex items-center justify-between text-[11px] uppercase tracking-wider text-inkMuted">
                <span>Total</span>
                <Bug className="h-3.5 w-3.5 text-accent" />
              </div>
              <div className="mt-1 flex items-baseline justify-between">
                <span className="text-xl font-semibold text-ink tabular-nums">{counts.total}</span>
                <span className="text-[11px] text-inkMuted tabular-nums">{counts.totalOcc} vues</span>
              </div>
            </button>
          </div>

          {/* Category Filter Pills (4 core families preserved & prominent) + Search/Sort */}
          <Card className="p-3 space-y-2.5">
            <div className="flex flex-wrap items-center gap-1.5">
              <button
                type="button"
                onClick={() => setCatFilter("all")}
                className={`inline-flex items-center gap-1.5 rounded-md border px-2.5 py-1.5 text-xs font-medium transition-colors ${
                  catFilter === "all"
                    ? "border-accent bg-accent/15 text-accent"
                    : "border-borderSubtle bg-canvas text-inkMuted hover:text-ink hover:bg-surfaceHover"
                }`}
              >
                Toutes
                <span className="font-mono text-[10px] opacity-80 tabular-nums">{counts.total}</span>
              </button>

              {CATEGORIES.map((cat) => {
                const Icon = cat.icon;
                const active = catFilter === cat.id;
                const count = counts.byCat[cat.id] ?? 0;
                return (
                  <button
                    key={cat.id}
                    type="button"
                    onClick={() => setCatFilter(active ? "all" : cat.id)}
                    className={`inline-flex items-center gap-1.5 rounded-md border px-2.5 py-1.5 text-xs font-medium transition-colors ${
                      active
                        ? "border-accent bg-accent/15 text-accent"
                        : "border-borderSubtle bg-canvas text-inkMuted hover:text-ink hover:bg-surfaceHover"
                    }`}
                  >
                    <Icon className="h-3.5 w-3.5" />
                    {cat.label}
                    <span className="font-mono text-[10px] opacity-80 tabular-nums">{count}</span>
                  </button>
                );
              })}
            </div>

            <div className="flex flex-wrap items-center justify-between gap-2 border-t border-borderSubtle/60 pt-2.5">
              <div className="relative flex-1 min-w-[200px] max-w-sm">
                <Search className="pointer-events-none absolute left-2.5 top-1/2 h-3.5 w-3.5 -translate-y-1/2 text-inkMuted" />
                <input
                  type="text"
                  value={query}
                  maxLength={80}
                  onChange={(e) => setQuery(e.target.value)}
                  placeholder="Filtrer par mot-clé, ID ou fichier..."
                  className="h-8 w-full rounded-md border border-borderSubtle bg-canvas pl-8 pr-2.5 text-xs text-ink placeholder:text-inkMuted/60 focus:border-accent focus:outline-none"
                />
              </div>

              <div className="flex items-center gap-2">
                <select
                  value={sortBy}
                  onChange={(e) => setSortBy(e.target.value as SortKey)}
                  className="h-8 rounded-md border border-borderSubtle bg-canvas px-2 text-xs text-ink focus:border-accent focus:outline-none"
                >
                  <option value="status">Tri : Ouverts d'abord</option>
                  <option value="occurrences">Tri : Plus fréquents</option>
                  <option value="last_seen">Tri : Dernière observation</option>
                </select>

                <Button variant="ghost" size="sm" onClick={toggleAllVisible} disabled={filtered.length === 0}>
                  {anyExpanded ? "Tout replier" : "Tout déplier"}
                </Button>
              </div>
            </div>
          </Card>

          {/* Compact Expandable Bug List (1 crisp row per bug -> click to reveal details) */}
          <Card className="overflow-hidden divide-y divide-borderSubtle/70">
            {filtered.length === 0 ? (
              <div className="p-8 text-center text-xs text-inkMuted">
                Aucun bug ne correspond aux filtres sélectionnés.
              </div>
            ) : (
              filtered.map((b) => {
                const st = STATUS_META[b.status] ?? STATUS_META.open;
                const isOpen = Boolean(expandedIds[b.id]);
                return (
                  <div key={b.id} className="transition-colors">
                    {/* Collapsed summary row */}
                    <button
                      type="button"
                      aria-expanded={isOpen}
                      onClick={() => toggleExpand(b.id)}
                      className={`flex w-full items-center justify-between gap-3 px-3.5 py-2.5 text-left transition-colors ${
                        isOpen ? "bg-surfaceHover/60" : "hover:bg-surfaceHover/40"
                      }`}
                    >
                      <div className="flex min-w-0 items-center gap-2.5">
                        <ChevronRight
                          className={`h-4 w-4 shrink-0 text-inkMuted transition-transform ${
                            isOpen ? "rotate-90 text-accent" : ""
                          }`}
                        />
                        <span
                          className={`inline-flex shrink-0 items-center gap-1.5 rounded border px-2 py-0.5 text-[11px] font-medium ${st.pillCls}`}
                        >
                          <span className={`h-1.5 w-1.5 rounded-full ${st.dotCls}`} />
                          {st.label}
                        </span>
                        <span className="truncate text-sm font-medium text-ink">{b.title}</span>
                      </div>

                      <div className="flex shrink-0 items-center gap-2">
                        <span className="hidden sm:inline-block rounded border border-borderSubtle bg-canvas px-2 py-0.5 text-[11px] text-inkMuted">
                          {b.category_label}
                        </span>
                        <span
                          className={`rounded border px-1.5 py-0.5 font-mono text-[10px] font-semibold ${severityBadge(
                            b.severity
                          )}`}
                        >
                          {b.severity}
                        </span>
                        <span
                          title={`Observé ${b.occurrences} fois (dernier : ${b.last_seen})`}
                          className="w-10 text-center rounded bg-canvas border border-borderSubtle py-0.5 font-mono text-[11px] font-semibold text-ink tabular-nums"
                        >
                          {b.occurrences}×
                        </span>
                      </div>
                    </button>

                    {/* Expanded details panel */}
                    {isOpen && (
                      <div className="border-t border-borderSubtle/50 bg-canvas/75 px-4 py-3.5 pl-10 space-y-3">
                        <div className="grid grid-cols-1 gap-3 md:grid-cols-2">
                          <div className="space-y-1">
                            <div className="text-[11px] font-medium uppercase tracking-wider text-inkMuted">
                              Ce qui se passe en partie
                            </div>
                            <p className="text-xs text-ink leading-relaxed">{b.symptom}</p>
                          </div>

                          <div className="space-y-1">
                            <div className="flex items-center gap-1.5 text-[11px] font-medium uppercase tracking-wider text-inkMuted">
                              <Wrench className="h-3 w-3 text-accent" />
                              Correctif & suivi
                            </div>
                            <p className="text-xs text-ink leading-relaxed">{b.fix_summary}</p>
                          </div>
                        </div>

                        <div className="flex flex-wrap items-center justify-between gap-3 border-t border-borderSubtle/60 pt-2.5 text-xs">
                          <div className="flex flex-wrap items-center gap-3 text-[11px] text-inkMuted">
                            <span className="font-mono text-ink">{b.id}</span>
                            <span>Catégorie : {b.category_label}</span>
                            <span className="font-mono tabular-nums">Dernier : {b.last_seen}</span>
                            <span className="font-mono text-accent/90">{b.tech_ref}</span>
                          </div>

                          <div className="flex items-center gap-1">
                            <span className="mr-1 text-[11px] text-inkMuted">Statut :</span>
                            {(["open", "to_test", "fixed"] as BugStatus[]).map((target) => {
                              const activeSt = b.status === target;
                              return (
                                <button
                                  key={target}
                                  type="button"
                                  disabled={updatingId === b.id || activeSt}
                                  onClick={() => handleStatusChange(b.id, target)}
                                  className={`rounded border px-2 py-0.5 text-[11px] font-medium transition-colors disabled:cursor-default ${
                                    activeSt
                                      ? STATUS_META[target].pillCls
                                      : "border-borderSubtle bg-surface text-inkMuted hover:text-ink hover:bg-surfaceHover"
                                  }`}
                                >
                                  {STATUS_META[target].label}
                                </button>
                              );
                            })}
                          </div>
                        </div>
                      </div>
                    )}
                  </div>
                );
              })
            )}
          </Card>
        </>
      ) : (
        /* Dedicated Sessions Sub-tab */
        <Card className="overflow-hidden">
          <div className="border-b border-borderSubtle px-4 py-3 flex items-center justify-between">
            <div>
              <h2 className="text-sm font-semibold text-ink">Historique des sessions de test</h2>
              <p className="text-xs text-inkMuted">
                Chaque session d'audit est ajoutée automatiquement via Auto-Audit
              </p>
            </div>
            <span className="text-xs text-inkMuted tabular-nums">{sessions.length} sessions</span>
          </div>

          <div className="overflow-x-auto">
            <table className="w-full text-left text-xs">
              <thead className="border-b border-borderSubtle bg-canvas/60 text-[11px] uppercase tracking-wider text-inkMuted">
                <tr>
                  <th className="px-4 py-2.5 font-medium">Date & heure</th>
                  <th className="px-4 py-2.5 font-medium">Session</th>
                  <th className="px-4 py-2.5 font-medium">Résultat</th>
                  <th className="px-4 py-2.5 font-medium">Observations clés</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-borderSubtle/60">
                {sessions.map((s) => (
                  <tr key={`${s.timestamp}-${s.label}`} className="hover:bg-surfaceHover/40">
                    <td className="px-4 py-2.5 font-mono text-[11px] text-inkMuted whitespace-nowrap tabular-nums">
                      {s.timestamp}
                    </td>
                    <td className="px-4 py-2.5 font-medium text-ink whitespace-nowrap">{s.label}</td>
                    <td className="px-4 py-2.5 text-accent whitespace-nowrap">{s.result}</td>
                    <td className="px-4 py-2.5 text-inkMuted">{s.notes}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </Card>
      )}
    </div>
  );
}
