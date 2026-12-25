import { useEffect, useMemo, useRef, useState } from "react";
import { AnimatePresence, motion } from "motion/react";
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
  Copy,
  Check,
  RotateCcw,
} from "lucide-react";
import type {
  BugEntry,
  BugRegistryPayload,
  BugStatus,
  NewBugInput,
} from "../lib/types";
import { SPRING_FLUID, SPRING_SNAPPY } from "../lib/motion";
import {
  Button,
  Card,
  SegmentedControl,
  type SegmentOption,
} from "../components/ui/Primitives";
import type { ToastNotice } from "../components/ToastBar";

interface BugsViewProps {
  registry: BugRegistryPayload;
  onRefresh: () => Promise<void>;
  onUpdateStatus: (bugId: string, next: BugStatus) => Promise<void>;
  onAddBug: (input: NewBugInput) => Promise<void>;
  onNotify: (kind: ToastNotice["kind"], text: string) => void;
}

type StatusFilter = "all" | BugStatus;
type SortKey = "status" | "severity" | "occurrences" | "last_seen";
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

const SEV_RANK: Record<string, number> = { P0: 0, P1: 1, P2: 2 };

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
  if (sev === "P0") return "border-statusErr/40 bg-statusErr/15 text-statusErr";
  if (sev === "P1") return "border-statusWarn/40 bg-statusWarn/15 text-statusWarn";
  return "border-white/15 bg-white/5 text-inkMuted";
}

function sessionResultStyle(result: string): string {
  const lower = result.toLowerCase();
  if (lower.includes("crash")) return "border-statusErr/35 bg-statusErr/15 text-statusErr";
  if (lower.includes("60") || lower.includes("80") || lower.includes("100")) {
    return "border-statusOk/35 bg-statusOk/15 text-statusOk";
  }
  return "border-accent/35 bg-accent/15 text-accent";
}

export function BugsView({
  registry,
  onRefresh,
  onUpdateStatus,
  onAddBug,
  onNotify,
}: BugsViewProps) {
  const [subTab, setSubTab] = useState<SubTab>("bugs");
  const [statusFilter, setStatusFilter] = useState<StatusFilter>("all");
  const [catFilter, setCatFilter] = useState<string>("all");
  const [sortBy, setSortBy] = useState<SortKey>("status");
  const [query, setQuery] = useState("");
  const [expandedIds, setExpandedIds] = useState<Record<string, boolean>>({});
  const [updatingId, setUpdatingId] = useState<string | null>(null);
  const [copiedKey, setCopiedKey] = useState<string | null>(null);
  const [showAddForm, setShowAddForm] = useState(false);
  const [addBusy, setAddBusy] = useState(false);
  const [refreshing, setRefreshing] = useState(false);

  const [newCat, setNewCat] = useState<NewBugInput["category"]>("board");
  const [newSev, setNewSev] = useState<NewBugInput["severity"]>("P1");
  const [newTitle, setNewTitle] = useState("");
  const [newSymptom, setNewSymptom] = useState("");
  const [newTechRef, setNewTechRef] = useState("");

  const searchRef = useRef<HTMLInputElement | null>(null);

  useEffect(() => {
    const onKeyDown = (e: KeyboardEvent) => {
      const tag = (e.target as HTMLElement | null)?.tagName;
      const typing = tag === "INPUT" || tag === "TEXTAREA" || tag === "SELECT";
      if (e.key === "/" && !typing && !e.ctrlKey && !e.metaKey && subTab === "bugs") {
        e.preventDefault();
        searchRef.current?.focus();
      } else if (e.key === "Escape") {
        if (showAddForm) setShowAddForm(false);
        else if (document.activeElement === searchRef.current) {
          setQuery("");
          searchRef.current?.blur();
        }
      }
    };
    window.addEventListener("keydown", onKeyDown);
    return () => window.removeEventListener("keydown", onKeyDown);
  }, [showAddForm, subTab]);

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

  const subTabOptions = useMemo<Array<SegmentOption<SubTab>>>(
    () => [
      {
        value: "bugs",
        label: (
          <span className="inline-flex items-center gap-1.5">
            <Bug className="h-3.5 w-3.5" />
            Bugs
          </span>
        ),
        badge: <span className="font-mono text-[10px] opacity-75">{counts.total}</span>,
      },
      {
        value: "sessions",
        label: (
          <span className="inline-flex items-center gap-1.5">
            <History className="h-3.5 w-3.5" />
            Sessions de test
          </span>
        ),
        badge: <span className="font-mono text-[10px] opacity-75">{sessions.length}</span>,
      },
    ],
    [counts.total, sessions.length]
  );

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
      if (sortBy === "severity") {
        const sa = SEV_RANK[a.severity] ?? 9;
        const sb = SEV_RANK[b.severity] ?? 9;
        if (sa !== sb) return sa - sb;
        return (STATUS_META[a.status]?.rank ?? 9) - (STATUS_META[b.status]?.rank ?? 9);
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
  const hasFilters = statusFilter !== "all" || catFilter !== "all" || query.trim() !== "";

  const resetFilters = () => {
    setStatusFilter("all");
    setCatFilter("all");
    setQuery("");
  };

  const toggleAllVisible = () => {
    if (anyExpanded) {
      setExpandedIds({});
    } else {
      const next: Record<string, boolean> = {};
      for (const b of filtered) next[b.id] = true;
      setExpandedIds(next);
    }
  };

  const handleRefresh = async () => {
    setRefreshing(true);
    try {
      await onRefresh();
    } finally {
      setRefreshing(false);
    }
  };

  const handleStatusChange = async (bugId: string, nextStatus: BugStatus) => {
    setUpdatingId(bugId);
    try {
      await onUpdateStatus(bugId, nextStatus);
      onNotify("ok", `${bugId} passé en « ${STATUS_META[nextStatus].label} » (sync live).`);
    } catch (e) {
      onNotify("error", String(e instanceof Error ? e.message : e));
    } finally {
      setUpdatingId(null);
    }
  };

  const handleCopyText = async (key: string, value: string, toastLabel: string) => {
    try {
      await navigator.clipboard.writeText(value);
      setCopiedKey(key);
      onNotify("info", toastLabel);
      window.setTimeout(() => setCopiedKey((cur) => (cur === key ? null : cur)), 1500);
    } catch {
      onNotify("error", "Copie impossible.");
    }
  };

  const handleCreateBug = async (e: React.FormEvent) => {
    e.preventDefault();
    if (newTitle.trim().length < 3 || newSymptom.trim().length < 3) {
      onNotify("error", "Remplis au moins le titre et la description (3 caractères min.).");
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
      onNotify("ok", "Nouveau bug enregistré dans data/bugs_registry.json (sync live).");
    } catch (err) {
      onNotify("error", String(err instanceof Error ? err.message : err));
    } finally {
      setAddBusy(false);
    }
  };

  const isLive = registry.source !== "embedded";

  return (
    <div className="space-y-4">
      {/* Top Bar: Sliding Segmented Sub-tabs + Live-sync indicator + Actions */}
      <div className="flex flex-wrap items-center justify-between gap-3">
        <SegmentedControl
          options={subTabOptions}
          value={subTab}
          onChange={setSubTab}
          layoutId="bugs-subtab"
          tone="accent"
        />

        <div className="flex flex-wrap items-center gap-2">
          <span
            title="Le dashboard surveille data/bugs_registry.json en direct : tout nouveau bug s'affiche sans jamais recompiler le .exe."
            className={`inline-flex items-center gap-1.5 rounded-inner border px-2.5 py-1 text-[11px] font-medium ${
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

          <Button
            variant="ghost"
            size="sm"
            disabled={refreshing}
            onClick={handleRefresh}
            title="Recharger data/bugs_registry.json"
          >
            <RefreshCw className={`h-3.5 w-3.5 ${refreshing ? "animate-spin text-accent" : ""}`} />
          </Button>
        </div>
      </div>

      {/* Symmetric Spring Add-Bug Drawer */}
      <AnimatePresence initial={false}>
        {showAddForm && subTab === "bugs" && (
          <motion.div
            key="add-bug-drawer"
            initial={{ opacity: 0, height: 0 }}
            animate={{ opacity: 1, height: "auto" }}
            exit={{ opacity: 0, height: 0 }}
            transition={SPRING_FLUID}
            className="overflow-hidden"
          >
            <Card className="p-4 border-accent/40">
              <div className="mb-3">
                <h3 className="type-section text-ink">Ajouter un nouveau bug au registre</h3>
                <p className="type-caption text-inkMuted mt-0.5">
                  Enregistré en direct dans data/bugs_registry.json (aucune recompilation nécessaire).
                </p>
              </div>

              <form onSubmit={handleCreateBug} className="space-y-3" autoComplete="off">
                <div className="grid grid-cols-1 gap-2.5 md:grid-cols-12">
                  <div className="md:col-span-4">
                    <label className="mb-1 block type-caption font-medium text-inkMuted">
                      Catégorie
                    </label>
                    <select
                      value={newCat}
                      onChange={(e) => setNewCat(e.target.value as NewBugInput["category"])}
                      className="h-9 w-full rounded-inner border border-white/15 bg-canvas px-2.5 text-xs text-ink focus:border-accent focus:outline-none"
                    >
                      {CATEGORIES.map((c) => (
                        <option key={c.id} value={c.id}>
                          {c.label}
                        </option>
                      ))}
                    </select>
                  </div>
                  <div className="md:col-span-2">
                    <label className="mb-1 block type-caption font-medium text-inkMuted">
                      Gravité
                    </label>
                    <select
                      value={newSev}
                      onChange={(e) => setNewSev(e.target.value as NewBugInput["severity"])}
                      className="h-9 w-full rounded-inner border border-white/15 bg-canvas px-2.5 text-xs text-ink focus:border-accent focus:outline-none"
                    >
                      <option value="P0">P0 Critique</option>
                      <option value="P1">P1 Majeur</option>
                      <option value="P2">P2 Mineur</option>
                    </select>
                  </div>
                  <div className="md:col-span-6">
                    <label className="mb-1 block type-caption font-medium text-inkMuted">
                      Titre court (français clair)
                    </label>
                    <input
                      type="text"
                      value={newTitle}
                      maxLength={120}
                      onChange={(e) => setNewTitle(e.target.value)}
                      placeholder="Ex. Le bot vend un 2★ par erreur au Round 5"
                      className="h-9 w-full rounded-inner border border-white/15 bg-canvas px-3 text-xs text-ink focus:border-accent focus:outline-none"
                    />
                  </div>
                </div>

                <div className="grid grid-cols-1 gap-2.5 md:grid-cols-12">
                  <div className="md:col-span-8">
                    <label className="mb-1 block type-caption font-medium text-inkMuted">
                      Ce qui se passe en jeu
                    </label>
                    <input
                      type="text"
                      value={newSymptom}
                      maxLength={500}
                      onChange={(e) => setNewSymptom(e.target.value)}
                      placeholder="Description précise observée pendant le match..."
                      className="h-9 w-full rounded-inner border border-white/15 bg-canvas px-3 text-xs text-ink focus:border-accent focus:outline-none"
                    />
                  </div>
                  <div className="md:col-span-4">
                    <label className="mb-1 block type-caption font-medium text-inkMuted">
                      Repère technique (optionnel)
                    </label>
                    <input
                      type="text"
                      value={newTechRef}
                      maxLength={160}
                      onChange={(e) => setNewTechRef(e.target.value)}
                      placeholder="core/strategy.py"
                      className="h-9 w-full rounded-inner border border-white/15 bg-canvas px-3 font-mono text-xs text-ink focus:border-accent focus:outline-none"
                    />
                  </div>
                </div>

                <div className="flex justify-end gap-2">
                  <Button type="button" variant="ghost" size="sm" onClick={() => setShowAddForm(false)}>
                    Annuler
                  </Button>
                  <Button type="submit" variant="primary" size="sm" loading={addBusy}>
                    Enregistrer le bug
                  </Button>
                </div>
              </form>
            </Card>
          </motion.div>
        )}
      </AnimatePresence>

      {subTab === "bugs" ? (
        <>
          {/* Clickable Status KPI Strip */}
          <div className="grid grid-cols-2 gap-2.5 lg:grid-cols-4">
            <button
              type="button"
              onClick={() => setStatusFilter(statusFilter === "open" ? "all" : "open")}
              className={`press-tactile rounded-2xl border p-3.5 text-left ${
                statusFilter === "open"
                  ? "border-statusErr/60 bg-statusErr/10 shadow-card"
                  : "material-card hover:bg-white/[0.04]"
              }`}
            >
              <div className="flex items-center justify-between type-overline text-inkMuted">
                <span>Ouverts</span>
                <AlertTriangle className="h-3.5 w-3.5 text-statusErr" />
              </div>
              <div className="mt-1 flex items-baseline justify-between">
                <span className="type-kpi text-statusErr">{counts.open}</span>
                <span className="type-caption text-inkMuted">À corriger</span>
              </div>
            </button>

            <button
              type="button"
              onClick={() => setStatusFilter(statusFilter === "to_test" ? "all" : "to_test")}
              className={`press-tactile rounded-2xl border p-3.5 text-left ${
                statusFilter === "to_test"
                  ? "border-statusWarn/60 bg-statusWarn/10 shadow-card"
                  : "material-card hover:bg-white/[0.04]"
              }`}
            >
              <div className="flex items-center justify-between type-overline text-inkMuted">
                <span>À tester</span>
                <Clock className="h-3.5 w-3.5 text-statusWarn" />
              </div>
              <div className="mt-1 flex items-baseline justify-between">
                <span className="type-kpi text-statusWarn">{counts.toTest}</span>
                <span className="type-caption text-inkMuted">Prochain run</span>
              </div>
            </button>

            <button
              type="button"
              onClick={() => setStatusFilter(statusFilter === "fixed" ? "all" : "fixed")}
              className={`press-tactile rounded-2xl border p-3.5 text-left ${
                statusFilter === "fixed"
                  ? "border-statusOk/60 bg-statusOk/10 shadow-card"
                  : "material-card hover:bg-white/[0.04]"
              }`}
            >
              <div className="flex items-center justify-between type-overline text-inkMuted">
                <span>Réglés</span>
                <CheckCircle2 className="h-3.5 w-3.5 text-statusOk" />
              </div>
              <div className="mt-1 flex items-baseline justify-between">
                <span className="type-kpi text-statusOk">{counts.fixed}</span>
                <span className="type-caption text-inkMuted">Confirmés</span>
              </div>
            </button>

            <button
              type="button"
              onClick={() => setStatusFilter("all")}
              className={`press-tactile rounded-2xl border p-3.5 text-left ${
                statusFilter === "all"
                  ? "border-accent/55 bg-accent/10 shadow-card"
                  : "material-card hover:bg-white/[0.04]"
              }`}
            >
              <div className="flex items-center justify-between type-overline text-inkMuted">
                <span>Total</span>
                <Bug className="h-3.5 w-3.5 text-accent" />
              </div>
              <div className="mt-1 flex items-baseline justify-between">
                <span className="type-kpi text-ink">{counts.total}</span>
                <span className="type-caption text-inkMuted tabular-nums">{counts.totalOcc} vues</span>
              </div>
            </button>
          </div>

          {/* Category Filter Pills + Search/Sort */}
          <Card className="p-3 space-y-2.5">
            <div className="flex flex-wrap items-center justify-between gap-2">
              <div className="flex flex-wrap items-center gap-1.5">
                <button
                  type="button"
                  onClick={() => setCatFilter("all")}
                  className={`press-tactile inline-flex items-center gap-1.5 rounded-inner border px-2.5 py-1.5 text-xs font-medium ${
                    catFilter === "all"
                      ? "border-accent/50 bg-accent/15 text-accent"
                      : "border-white/10 bg-white/[0.03] text-inkMuted hover:text-ink hover:bg-white/[0.07]"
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
                      className={`press-tactile inline-flex items-center gap-1.5 rounded-inner border px-2.5 py-1.5 text-xs font-medium ${
                        active
                          ? "border-accent/50 bg-accent/15 text-accent"
                          : "border-white/10 bg-white/[0.03] text-inkMuted hover:text-ink hover:bg-white/[0.07]"
                      }`}
                    >
                      <Icon className="h-3.5 w-3.5" />
                      {cat.label}
                      <span className="font-mono text-[10px] opacity-80 tabular-nums">{count}</span>
                    </button>
                  );
                })}
              </div>

              {hasFilters && (
                <button
                  type="button"
                  onClick={resetFilters}
                  className="press-tactile inline-flex items-center gap-1 text-xs text-accent hover:underline"
                >
                  <RotateCcw className="h-3 w-3" />
                  Réinitialiser ({filtered.length}/{counts.total})
                </button>
              )}
            </div>

            <div className="flex flex-wrap items-center justify-between gap-2 border-t border-white/[0.06] pt-2.5">
              <div className="relative flex-1 min-w-[200px] max-w-sm">
                <Search className="pointer-events-none absolute left-2.5 top-1/2 h-3.5 w-3.5 -translate-y-1/2 text-inkMuted" />
                <input
                  ref={searchRef}
                  type="text"
                  value={query}
                  maxLength={80}
                  onChange={(e) => setQuery(e.target.value)}
                  placeholder="Filtrer par mot-clé, ID ou fichier... (/)"
                  className="h-8 w-full rounded-[8px] border border-white/15 bg-canvas/90 pl-8 pr-7 text-xs text-ink placeholder:text-inkMuted/60 focus:border-accent focus:outline-none"
                />
                {query && (
                  <button
                    type="button"
                    onClick={() => setQuery("")}
                    aria-label="Effacer la recherche"
                    className="absolute right-2 top-1/2 -translate-y-1/2 rounded p-0.5 text-inkMuted hover:text-ink"
                  >
                    <X className="h-3 w-3" />
                  </button>
                )}
              </div>

              <div className="flex items-center gap-2">
                <select
                  value={sortBy}
                  onChange={(e) => setSortBy(e.target.value as SortKey)}
                  className="h-8 rounded-[8px] border border-white/15 bg-canvas/90 px-2.5 text-xs text-ink focus:border-accent focus:outline-none"
                >
                  <option value="status">Tri : Ouverts d'abord</option>
                  <option value="severity">Tri : Gravité (P0 → P2)</option>
                  <option value="occurrences">Tri : Plus fréquents</option>
                  <option value="last_seen">Tri : Dernière observation</option>
                </select>

                <Button
                  variant="ghost"
                  size="sm"
                  onClick={toggleAllVisible}
                  disabled={filtered.length === 0}
                >
                  {anyExpanded ? "Tout replier" : "Tout déplier"}
                </Button>
              </div>
            </div>
          </Card>

          {/* Compact Expandable Bug List with Interruptible Spring Accordions */}
          <Card className="overflow-hidden divide-y divide-white/[0.06]">
            {filtered.length === 0 ? (
              <div className="p-8 text-center space-y-2">
                <div className="text-xs text-inkMuted">
                  Aucun bug ne correspond aux filtres sélectionnés.
                </div>
                {hasFilters && (
                  <Button variant="ghost" size="sm" onClick={resetFilters}>
                    Afficher tous les bugs
                  </Button>
                )}
              </div>
            ) : (
              filtered.map((b) => {
                const st = STATUS_META[b.status] ?? STATUS_META.open;
                const isOpen = Boolean(expandedIds[b.id]);
                const summaryPayload = `[${b.id}] [${b.severity}] [${st.label}] ${b.title}\nSymptôme: ${b.symptom}\nCorrectif: ${b.fix_summary}\nRef: ${b.tech_ref}`;

                return (
                  <div key={b.id}>
                    <button
                      type="button"
                      aria-expanded={isOpen}
                      onClick={() => toggleExpand(b.id)}
                      className={`flex w-full items-center justify-between gap-3 px-4 py-2.5 text-left transition-colors ${
                        isOpen ? "bg-white/[0.04]" : "hover:bg-white/[0.025]"
                      }`}
                    >
                      <div className="flex min-w-0 items-center gap-2.5">
                        <motion.span
                          animate={{ rotate: isOpen ? 90 : 0 }}
                          transition={SPRING_SNAPPY}
                          className={`inline-flex shrink-0 ${isOpen ? "text-accent" : "text-inkMuted"}`}
                        >
                          <ChevronRight className="h-4 w-4" />
                        </motion.span>
                        <span
                          className={`inline-flex w-[76px] shrink-0 items-center justify-center gap-1.5 rounded-md border px-2 py-0.5 text-[11px] font-medium ${st.pillCls}`}
                        >
                          <span className={`h-1.5 w-1.5 rounded-full ${st.dotCls}`} />
                          {st.label}
                        </span>
                        <span className="truncate text-sm font-medium text-ink">{b.title}</span>
                      </div>

                      <div className="flex shrink-0 items-center gap-2">
                        <span className="hidden md:inline-block rounded-md border border-white/10 bg-white/[0.03] px-2 py-0.5 text-[11px] text-inkMuted">
                          {b.category_label}
                        </span>
                        <span
                          className={`rounded-md border px-1.5 py-0.5 font-mono text-[10px] font-semibold ${severityBadge(
                            b.severity
                          )}`}
                        >
                          {b.severity}
                        </span>
                        <span
                          title={`Observé ${b.occurrences} fois (dernier : ${b.last_seen})`}
                          className="w-10 text-center rounded-md bg-white/[0.04] border border-white/10 py-0.5 font-mono text-[11px] font-semibold text-ink tabular-nums"
                        >
                          {b.occurrences}×
                        </span>
                      </div>
                    </button>

                    <AnimatePresence initial={false}>
                      {isOpen && (
                        <motion.div
                          key={`body-${b.id}`}
                          initial={{ opacity: 0, height: 0 }}
                          animate={{ opacity: 1, height: "auto" }}
                          exit={{ opacity: 0, height: 0 }}
                          transition={SPRING_FLUID}
                          className="overflow-hidden"
                        >
                          <div className="border-t border-white/[0.06] bg-canvas/65 px-4 py-3.5 pl-11 space-y-3">
                            <div className="grid grid-cols-1 gap-3 md:grid-cols-2">
                              <div className="space-y-1">
                                <div className="type-overline text-inkMuted">
                                  Ce qui se passe en partie
                                </div>
                                <p className="text-xs text-ink leading-relaxed">{b.symptom}</p>
                              </div>

                              <div className="space-y-1">
                                <div className="flex items-center gap-1.5 type-overline text-inkMuted">
                                  <Wrench className="h-3 w-3 text-accent" />
                                  Correctif & suivi
                                </div>
                                <p className="text-xs text-ink leading-relaxed">{b.fix_summary}</p>
                              </div>
                            </div>

                            <div className="flex flex-wrap items-center justify-between gap-3 border-t border-white/[0.06] pt-2.5 text-xs">
                              <div className="flex flex-wrap items-center gap-2.5 text-[11px] text-inkMuted">
                                <span className="rounded bg-white/5 px-1.5 py-0.5 font-mono text-ink border border-white/10">
                                  {b.id}
                                </span>
                                <span className="font-mono tabular-nums">
                                  Dernier : {b.last_seen}
                                </span>
                                <button
                                  type="button"
                                  onClick={() =>
                                    handleCopyText(
                                      `ref-${b.id}`,
                                      b.tech_ref,
                                      `Repère copié : ${b.tech_ref}`
                                    )
                                  }
                                  title="Cliquer pour copier le fichier technique"
                                  className="press-tactile inline-flex items-center gap-1 rounded bg-white/5 px-2 py-0.5 font-mono text-accent border border-white/10 hover:border-accent/40"
                                >
                                  {copiedKey === `ref-${b.id}` ? (
                                    <Check className="h-3 w-3 text-statusOk" />
                                  ) : (
                                    <Copy className="h-3 w-3 opacity-70" />
                                  )}
                                  {b.tech_ref}
                                </button>
                                <button
                                  type="button"
                                  onClick={() =>
                                    handleCopyText(
                                      `card-${b.id}`,
                                      summaryPayload,
                                      `Fiche ${b.id} copiée dans le presse-papiers.`
                                    )
                                  }
                                  className="press-tactile inline-flex items-center gap-1 text-inkMuted hover:text-ink"
                                >
                                  {copiedKey === `card-${b.id}` ? (
                                    <Check className="h-3 w-3 text-statusOk" />
                                  ) : (
                                    <Copy className="h-3 w-3" />
                                  )}
                                  Copier fiche
                                </button>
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
                                      className={`press-tactile rounded-md border px-2 py-0.5 text-[11px] font-medium disabled:cursor-default ${
                                        activeSt
                                          ? STATUS_META[target].pillCls
                                          : "border-white/10 bg-white/[0.03] text-inkMuted hover:text-ink hover:bg-white/10"
                                      }`}
                                    >
                                      {STATUS_META[target].label}
                                    </button>
                                  );
                                })}
                              </div>
                            </div>
                          </div>
                        </motion.div>
                      )}
                    </AnimatePresence>
                  </div>
                );
              })
            )}
          </Card>
        </>
      ) : (
        <Card className="overflow-hidden">
          <div className="border-b border-white/[0.06] px-4 py-3 flex items-center justify-between">
            <div>
              <h2 className="type-section text-ink">Historique des sessions de test</h2>
              <p className="type-caption text-inkMuted">
                Chaque session d'audit est ajoutée automatiquement via Auto-Audit
              </p>
            </div>
            <span className="text-xs text-inkMuted tabular-nums">{sessions.length} sessions</span>
          </div>

          {sessions.length === 0 ? (
            <div className="p-8 text-center text-xs text-inkMuted">
              Aucune session d'audit enregistrée pour le moment.
            </div>
          ) : (
            <div className="overflow-x-auto">
              <table className="w-full text-left text-xs">
                <thead className="border-b border-white/[0.06] bg-white/[0.02] type-overline text-inkMuted">
                  <tr>
                    <th className="px-4 py-2.5 font-medium">Date & heure</th>
                    <th className="px-4 py-2.5 font-medium">Session</th>
                    <th className="px-4 py-2.5 font-medium">Résultat</th>
                    <th className="px-4 py-2.5 font-medium">Observations clés</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-white/[0.06]">
                  {sessions.map((s) => (
                    <tr key={`${s.timestamp}-${s.label}`} className="hover:bg-white/[0.03]">
                      <td className="px-4 py-2.5 font-mono text-[11px] text-inkMuted whitespace-nowrap tabular-nums">
                        {s.timestamp}
                      </td>
                      <td className="px-4 py-2.5 font-medium text-ink whitespace-nowrap">
                        {s.label}
                      </td>
                      <td className="px-4 py-2.5 whitespace-nowrap">
                        <span
                          className={`inline-flex rounded-md border px-2 py-0.5 text-[11px] font-medium ${sessionResultStyle(
                            s.result
                          )}`}
                        >
                          {s.result}
                        </span>
                      </td>
                      <td className="px-4 py-2.5 text-inkMuted leading-relaxed">{s.notes}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          )}
        </Card>
      )}
    </div>
  );
}
