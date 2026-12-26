import { useEffect, useMemo, useRef, useState } from "react";
import { Ban, Check, ChevronDown, Crown, Lock, Sparkles } from "lucide-react";
import type { AppLanguage, RulerId } from "../lib/types";
import { RULER_CATALOG, getRulerMeta } from "../lib/rulers";
import {
  WIKI_EQUIPMENT,
  WIKI_MODIFIERS,
  WIKI_MOD_MAP,
  WIKI_RULERS,
  WIKI_RULER_MAP,
  WIKI_SEASONS,
  WIKI_TRAITS,
  WIKI_TROOPS,
  localizedWikiName,
} from "../lib/season12";

export type SeasonFilterValue = "all" | number;

interface SeasonFilterBarProps {
  season: SeasonFilterValue;
  language: AppLanguage;
  onChange: (season: SeasonFilterValue) => void;
}

export function SeasonFilterBar({ season, language, onChange }: SeasonFilterBarProps) {
  return (
    <div className="flex flex-wrap items-center gap-1">
      <button
        type="button"
        onClick={() => onChange(12)}
        className={`press-tactile rounded-md border px-2 py-1 text-[11px] font-semibold transition-colors ${
          season === 12
            ? "border-accent/55 bg-accent/15 text-accent"
            : "border-white/10 bg-canvas text-inkMuted hover:text-ink"
        }`}
      >
        {language === "fr" ? "Saison 12" : "Season 12"}
      </button>
      <button
        type="button"
        onClick={() => onChange("all")}
        className={`press-tactile rounded-md border px-2 py-1 text-[11px] font-medium transition-colors ${
          season === "all"
            ? "border-accent/55 bg-accent/15 text-accent"
            : "border-white/10 bg-canvas text-inkMuted hover:text-ink"
        }`}
      >
        {language === "fr" ? "Toutes" : "All"}
      </button>
      <select
        aria-label={language === "fr" ? "Filtrer par saison" : "Filter by season"}
        value={typeof season === "number" && season !== 12 ? String(season) : ""}
        onChange={(e) => {
          if (e.target.value) onChange(Number(e.target.value));
        }}
        className="h-6 rounded-md border border-white/10 bg-canvas px-1.5 font-mono text-[10px] text-inkMuted hover:text-ink focus:border-accent focus:outline-none"
      >
        <option value="">S1–S11…</option>
        {WIKI_SEASONS.filter((s) => s !== 12).map((s) => (
          <option key={s} value={s} className="bg-surface text-ink">
            {language === "fr" ? `Saison ${s}` : `Season ${s}`}
          </option>
        ))}
      </select>
    </div>
  );
}

interface TroopVisualPickerProps {
  selectedTroopId: string;
  season: SeasonFilterValue;
  language: AppLanguage;
  onSelectTroop: (troopId: string) => void;
}

export function TroopVisualPicker({
  selectedTroopId,
  season,
  language,
  onSelectTroop,
}: TroopVisualPickerProps) {
  const [traitFilter, setTraitFilter] = useState<string>("all");

  const visibleTraits = useMemo(() => {
    if (season === "all") return WIKI_TRAITS;
    return WIKI_TRAITS.filter((tr) => tr.seasons.includes(season));
  }, [season]);

  // Reset trait filter if it disappears under current season
  useEffect(() => {
    if (
      traitFilter !== "all" &&
      !visibleTraits.some((tr) => tr.id === traitFilter && tr.availableInS12)
    ) {
      setTraitFilter("all");
    }
  }, [traitFilter, visibleTraits]);

  const visibleTroops = useMemo(() => {
    let list =
      season === "all"
        ? WIKI_TROOPS
        : WIKI_TROOPS.filter((t) => t.seasons.includes(season));
    if (traitFilter !== "all") {
      list = list.filter((t) => t.traits.includes(traitFilter));
    }
    return list;
  }, [season, traitFilter]);

  const costBadgeColor = (cost: number) => {
    if (cost >= 5) return "bg-amber-400 text-slate-950";
    if (cost === 4) return "bg-purple-500 text-white";
    if (cost === 3) return "bg-sky-500 text-white";
    if (cost === 2) return "bg-emerald-500 text-slate-950";
    return "bg-slate-600 text-white";
  };

  return (
    <div className="space-y-2.5">
      {/* Visual Trait Filter Icons (S12 active clickable, non-S12 greyed & locked) */}
      <div className="space-y-1">
        <div className="flex items-center justify-between text-[10px] text-inkMuted">
          <span>
            {language === "fr"
              ? "Filtrer les cartes par synergie"
              : "Filter cards by trait"}
          </span>
          {traitFilter !== "all" && (
            <button
              type="button"
              onClick={() => setTraitFilter("all")}
              className="text-accent hover:underline"
            >
              {language === "fr" ? "Réinitialiser" : "Reset"}
            </button>
          )}
        </div>
        <div className="flex flex-wrap items-center gap-1">
          <button
            type="button"
            onClick={() => setTraitFilter("all")}
            className={`press-tactile h-7 rounded-lg border px-2 text-[10px] font-semibold ${
              traitFilter === "all"
                ? "border-accent/60 bg-accent/15 text-accent"
                : "border-white/10 bg-canvas text-inkMuted hover:text-ink"
            }`}
          >
            {language === "fr" ? "Tout" : "All"}
          </button>
          {visibleTraits.map((tr) => {
            const label = localizedWikiName(tr, language, tr.id);
            const locked = !tr.simulatable;
            const active = traitFilter === tr.id;
            return (
              <button
                key={tr.id}
                type="button"
                disabled={locked}
                onClick={() => !locked && setTraitFilter(active ? "all" : tr.id)}
                title={
                  locked
                    ? `${label} — ${
                        language === "fr"
                          ? "Indisponible en Saison 12"
                          : "Unavailable in Season 12"
                      }`
                    : label
                }
                className={`relative flex h-7 w-7 items-center justify-center rounded-lg border p-1 transition-all ${
                  locked
                    ? "cursor-not-allowed border-white/5 bg-canvas/40 opacity-40 grayscale"
                    : active
                    ? "border-accent bg-accent/20 ring-1 ring-accent/60 scale-105"
                    : "press-tactile border-white/10 bg-canvas hover:border-accent/40 hover:bg-white/5"
                }`}
              >
                <img
                  src={tr.image}
                  alt=""
                  decoding="sync"
                  className="h-full w-full object-contain"
                />
                {locked && (
                  <Lock className="absolute -bottom-0.5 -right-0.5 h-2.5 w-2.5 rounded-full bg-canvas p-[1px] text-inkMuted" />
                )}
              </button>
            );
          })}
        </div>
      </div>

      {/* Visual Troop Card Grid */}
      <div className="grid max-h-[192px] grid-cols-7 gap-1.5 overflow-y-auto pr-0.5 sm:grid-cols-8">
        {visibleTroops.map((t) => {
          const label = localizedWikiName(t, language, t.id);
          const locked = !t.simulatable;
          const isSel = selectedTroopId === t.id;
          return (
            <button
              key={t.id}
              type="button"
              disabled={locked}
              draggable={!locked}
              onDragStart={(e) => {
                if (locked) return;
                e.dataTransfer.setData("application/x-mt-troop", t.id);
                e.dataTransfer.effectAllowed = "copy";
              }}
              onClick={() => !locked && onSelectTroop(t.id)}
              aria-label={label}
              title={
                locked
                  ? `${label} — ${
                      language === "fr"
                        ? "Non disponible cette saison (Saison 12)"
                        : "Unavailable this season (Season 12)"
                    }`
                  : `${label}${t.cost > 0 ? ` (${t.cost}⚡)` : ""}`
              }
              className={`group relative aspect-square overflow-hidden rounded-lg border transition-all ${
                locked
                  ? "cursor-not-allowed border-white/10 bg-canvas/50 opacity-45 grayscale"
                  : isSel
                  ? "border-accent ring-2 ring-accent/65 scale-[1.03] z-10"
                  : "press-tactile border-white/15 bg-canvas hover:border-accent/50"
              }`}
            >
              <img
                src={t.image}
                alt=""
                decoding="sync"
                className="h-full w-full object-cover"
              />
              {t.cost > 0 && (
                <span
                  className={`absolute left-0.5 top-0.5 flex h-4 min-w-[14px] items-center justify-center rounded px-1 font-mono text-[9px] font-bold leading-none ${
                    locked ? "bg-slate-700 text-slate-300" : costBadgeColor(t.cost)
                  }`}
                >
                  {t.cost}
                </span>
              )}
              {locked && (
                <span className="absolute inset-0 flex items-center justify-center bg-black/35">
                  <Lock className="h-3.5 w-3.5 text-white/85 drop-shadow" />
                </span>
              )}
            </button>
          );
        })}
      </div>
    </div>
  );
}

interface EquipmentVisualPickerProps {
  selectedItemId: string;
  season: SeasonFilterValue;
  language: AppLanguage;
  disabled?: boolean;
  onSelectItem: (itemId: string) => void;
}

export function EquipmentVisualPicker({
  selectedItemId,
  season,
  language,
  disabled = false,
  onSelectItem,
}: EquipmentVisualPickerProps) {
  const visibleItems = useMemo(() => {
    const base =
      season === "all"
        ? WIKI_EQUIPMENT
        : WIKI_EQUIPMENT.filter((e) => e.seasons.includes(season));
    // Active simulatable combat equipment first, locked emblems/retired items after
    return [...base].sort((a, b) => Number(b.simulatable) - Number(a.simulatable));
  }, [season]);

  return (
    <div className="grid max-h-[192px] grid-cols-7 gap-1.5 overflow-y-auto pr-0.5 sm:grid-cols-8">
      {/* None / Unequip button */}
      <button
        type="button"
        disabled={disabled}
        onClick={() => onSelectItem("")}
        aria-label={language === "fr" ? "Aucun équipement" : "No equipment"}
        title={language === "fr" ? "Aucun équipement" : "No equipment"}
        className={`press-tactile flex aspect-square flex-col items-center justify-center rounded-lg border text-inkMuted transition-colors disabled:opacity-40 ${
          selectedItemId === ""
            ? "border-accent bg-accent/15 text-accent"
            : "border-white/10 bg-canvas hover:border-white/25 hover:text-ink"
        }`}
      >
        <Ban className="h-4 w-4" />
      </button>

      {visibleItems.map((eq) => {
        const label = localizedWikiName(eq, language, eq.id);
        const locked = !eq.simulatable;
        const isSel = selectedItemId === eq.id;
        return (
          <button
            key={eq.id}
            type="button"
            disabled={disabled || locked}
            draggable={!locked}
            onDragStart={(e) => {
              if (locked) return;
              e.dataTransfer.setData("application/x-mt-equip", eq.id);
              e.dataTransfer.effectAllowed = "copy";
            }}
            onClick={() => !locked && !disabled && onSelectItem(eq.id)}
            aria-label={label}
            title={
              locked
                ? `${label} — ${
                    eq.availableInS12
                      ? language === "fr"
                        ? "Emblème non simulable directement en 1v1"
                        : "Emblem not directly simulated in 1v1"
                      : language === "fr"
                      ? "Indisponible en Saison 12"
                      : "Unavailable in Season 12"
                  }`
                : `[${eq.tier}] ${label}`
            }
            className={`relative aspect-square overflow-hidden rounded-lg border p-1 transition-all ${
              locked
                ? "cursor-not-allowed border-white/10 bg-canvas/40 opacity-40 grayscale"
                : isSel
                ? "border-gold bg-gold/20 ring-2 ring-gold/60 scale-[1.03] z-10"
                : eq.tier === "T3"
                ? "press-tactile border-gold/40 bg-gold/5 hover:border-gold/70"
                : "press-tactile border-white/15 bg-canvas hover:border-accent/50"
            }`}
          >
            <img
              src={eq.image}
              alt=""
              decoding="sync"
              className="h-full w-full object-contain"
            />
            {locked && (
              <span className="absolute inset-0 flex items-center justify-center bg-black/35">
                <Lock className="h-3.5 w-3.5 text-white/85" />
              </span>
            )}
          </button>
        );
      })}
    </div>
  );
}

interface ModifierVisualPickerProps {
  selectedModId: string;
  season: SeasonFilterValue;
  language: AppLanguage;
  onSelectMod: (modId: string) => void;
}

export function ModifierVisualPicker({
  selectedModId,
  season,
  language,
  onSelectMod,
}: ModifierVisualPickerProps) {
  const [open, setOpen] = useState(false);
  const wrapRef = useRef<HTMLDivElement | null>(null);

  useEffect(() => {
    if (!open) return;
    const onDown = (e: MouseEvent) => {
      if (wrapRef.current && !wrapRef.current.contains(e.target as Node)) {
        setOpen(false);
      }
    };
    window.addEventListener("mousedown", onDown);
    return () => window.removeEventListener("mousedown", onDown);
  }, [open]);

  const currentMod = WIKI_MOD_MAP[selectedModId] ?? WIKI_MODIFIERS[0];
  const currentName = localizedWikiName(currentMod, language, selectedModId);

  const visibleMods = useMemo(() => {
    const base =
      season === "all"
        ? WIKI_MODIFIERS
        : WIKI_MODIFIERS.filter((m) => m.id === "none" || m.seasons.includes(season));
    return [...base].sort((a, b) => {
      if (a.id === "none") return -1;
      if (b.id === "none") return 1;
      return Number(b.simulatable) - Number(a.simulatable);
    });
  }, [season]);

  return (
    <div ref={wrapRef} className="relative">
      <button
        type="button"
        onClick={() => setOpen((v) => !v)}
        aria-label={currentName}
        title={currentName}
        className={`press-tactile inline-flex h-8 items-center gap-1.5 rounded-inner border px-2 text-xs font-medium transition-colors ${
          selectedModId !== "none"
            ? "border-accent/45 bg-accent/10 text-ink hover:border-accent/70"
            : "border-white/10 bg-canvas text-inkMuted hover:border-accent/40 hover:text-ink"
        }`}
      >
        {currentMod?.image ? (
          <img
            src={currentMod.image}
            alt=""
            decoding="sync"
            className="h-5 w-5 rounded object-contain"
          />
        ) : (
          <Sparkles className="h-3.5 w-3.5 text-inkMuted" />
        )}
        <ChevronDown className="h-3.5 w-3.5 text-inkMuted" />
      </button>

      {open && (
        <div className="material-popover absolute left-0 top-10 z-50 w-[340px] sm:w-[400px] rounded-xl p-3 space-y-2.5 shadow-xl">
          <div className="flex items-center justify-between gap-2">
            <span className="text-xs font-semibold text-ink">
              {language === "fr" ? "Modificateur de combat" : "Combat Modifier"}
            </span>
            <span className="text-[10px] text-inkMuted truncate max-w-[200px]">
              {currentName}
            </span>
          </div>

          <div className="grid max-h-[250px] grid-cols-6 gap-1.5 overflow-y-auto pr-0.5">
            {visibleMods.map((mod) => {
              const label = localizedWikiName(mod, language, mod.id);
              const locked = !mod.simulatable;
              const isSel = selectedModId === mod.id;
              return (
                <button
                  key={mod.id}
                  type="button"
                  disabled={locked}
                  onClick={() => {
                    if (!locked) {
                      onSelectMod(mod.id);
                      setOpen(false);
                    }
                  }}
                  aria-label={label}
                  title={
                    locked
                      ? `${label} — ${mod.reason_locked || "Indisponible en Saison 12"}`
                      : label
                  }
                  className={`relative flex aspect-square items-center justify-center overflow-hidden rounded-lg border p-1 transition-all ${
                    locked
                      ? "cursor-not-allowed border-white/10 bg-canvas/40 opacity-40 grayscale"
                      : isSel
                      ? "border-accent bg-accent/20 ring-2 ring-accent/60"
                      : "press-tactile border-white/15 bg-canvas hover:border-accent/50"
                  }`}
                >
                  {mod.image ? (
                    <img
                      src={mod.image}
                      alt=""
                      decoding="sync"
                      className="h-full w-full object-contain"
                    />
                  ) : (
                    <Ban className="h-4 w-4 text-inkMuted" />
                  )}
                  {locked && (
                    <span className="absolute inset-0 flex items-center justify-center bg-black/35">
                      <Lock className="h-3.5 w-3.5 text-white/85" />
                    </span>
                  )}
                </button>
              );
            })}
          </div>
        </div>
      )}
    </div>
  );
}

interface RulerVisualPickerProps {
  selectedRulerId: string;
  language?: AppLanguage;
  variant?: "avatar" | "pill";
  tone?: "accent" | "enemy";
  placement?: "bottom" | "top";
  includeGeneric?: boolean;
  disabled?: boolean;
  onSelectRuler: (rulerId: RulerId) => void;
}

export function RulerVisualPicker({
  selectedRulerId,
  language = "fr",
  variant = "avatar",
  tone = "accent",
  placement = "bottom",
  includeGeneric = false,
  disabled = false,
  onSelectRuler,
}: RulerVisualPickerProps) {
  const [open, setOpen] = useState(false);
  const wrapRef = useRef<HTMLDivElement | null>(null);

  useEffect(() => {
    if (!open) return;
    const onDown = (e: MouseEvent) => {
      if (wrapRef.current && !wrapRef.current.contains(e.target as Node)) {
        setOpen(false);
      }
    };
    window.addEventListener("mousedown", onDown);
    return () => window.removeEventListener("mousedown", onDown);
  }, [open]);

  const activeWiki = WIKI_RULER_MAP[selectedRulerId];
  const activeMeta = getRulerMeta(selectedRulerId);
  const activeLabel = activeWiki
    ? localizedWikiName(activeWiki, language, activeMeta.name)
    : activeMeta.name;

  const choices = useMemo(() => {
    const base = WIKI_RULERS.map((wr) => {
      const meta = RULER_CATALOG.find((r) => r.id === wr.id);
      return {
        id: wr.id as RulerId,
        name: localizedWikiName(wr, language, meta?.name ?? wr.name_en),
        image: wr.image,
        badge: meta?.badge ?? null,
        maturity: meta?.maturity ?? "beta",
        summary: meta?.summary ?? "",
      };
    });
    if (includeGeneric) {
      const std = RULER_CATALOG.find((r) => r.id === "standard");
      if (std) {
        base.push({
          id: "standard",
          name: std.name,
          image: "",
          badge: std.badge,
          maturity: std.maturity,
          summary: std.summary,
        });
      }
    }
    return base;
  }, [includeGeneric, language]);

  const popoverPos =
    placement === "top" ? "bottom-full mb-2 left-0" : "top-full mt-2 left-0";

  const ringAccent =
    tone === "enemy"
      ? "border-statusErr/65 hover:border-statusErr"
      : "border-accent/65 hover:border-accent";

  return (
    <div ref={wrapRef} className="relative">
      {variant === "avatar" ? (
        <button
          type="button"
          disabled={disabled}
          onClick={() => !disabled && setOpen((v) => !v)}
          aria-label={activeLabel}
          title={`${activeLabel} — ${
            language === "fr" ? "Cliquer pour changer de leader" : "Click to change leader"
          }`}
          className={`press-tactile group relative flex h-10 w-10 shrink-0 items-center justify-center overflow-hidden rounded-xl border-2 bg-canvas transition-all disabled:opacity-50 ${ringAccent}`}
        >
          {activeWiki?.image ? (
            <img
              src={activeWiki.image}
              alt=""
              decoding="sync"
              className="h-full w-full object-cover transition-transform duration-150 group-hover:scale-105"
            />
          ) : (
            <Crown className="h-4 w-4 text-gold" />
          )}
          <span className="pointer-events-none absolute bottom-0 right-0 flex h-3.5 w-3.5 items-center justify-center rounded-tl-md bg-black/75 text-white/90">
            <ChevronDown className="h-2.5 w-2.5" />
          </span>
        </button>
      ) : (
        <button
          type="button"
          disabled={disabled}
          onClick={() => !disabled && setOpen((v) => !v)}
          aria-label={activeLabel}
          title={`${activeLabel} (${activeMeta.badge}) — ${activeMeta.summary}`}
          className="press-tactile inline-flex h-8 items-center gap-2 rounded-inner border border-white/10 bg-canvas/90 pl-1 pr-2 text-xs font-medium text-ink hover:border-accent/45 disabled:opacity-50"
        >
          <span className="flex h-6 w-6 shrink-0 items-center justify-center overflow-hidden rounded-md border border-gold/45 bg-surface">
            {activeWiki?.image ? (
              <img
                src={activeWiki.image}
                alt=""
                decoding="sync"
                className="h-full w-full object-cover"
              />
            ) : (
              <Crown className="h-3.5 w-3.5 text-gold" />
            )}
          </span>
          <span
            className={`rounded px-1.5 py-0.5 text-[10px] font-semibold ${
              activeMeta.maturity === "calibrated"
                ? "bg-statusOk/15 text-statusOk"
                : activeMeta.maturity === "beta"
                ? "bg-accent/15 text-accent"
                : "bg-white/10 text-inkMuted"
            }`}
          >
            {activeMeta.badge}
          </span>
          <ChevronDown className="h-3.5 w-3.5 text-inkMuted" />
        </button>
      )}

      {open && (
        <div
          className={`material-popover absolute ${popoverPos} z-50 w-[232px] rounded-xl p-2.5 space-y-2 shadow-xl`}
        >
          <div className="flex items-center justify-between gap-2 px-0.5">
            <span className="text-[11px] font-semibold text-ink">
              {language === "fr" ? "Choisir un Leader" : "Select Leader"}
            </span>
            <span className="text-[10px] text-inkMuted truncate max-w-[110px]">
              {activeLabel}
            </span>
          </div>

          <div className="grid grid-cols-3 gap-2">
            {choices
              .filter((r) => r.id !== "standard")
              .map((r) => {
                const isSel = selectedRulerId === r.id;
                return (
                  <button
                    key={r.id}
                    type="button"
                    onClick={() => {
                      onSelectRuler(r.id);
                      setOpen(false);
                    }}
                    aria-label={r.name}
                    title={`${r.name}${r.badge ? ` (${r.badge})` : ""}${
                      r.summary ? ` — ${r.summary}` : ""
                    }`}
                    className={`group relative aspect-square overflow-hidden rounded-xl border-2 bg-canvas transition-all ${
                      isSel
                        ? tone === "enemy"
                          ? "border-statusErr ring-2 ring-statusErr/55 scale-[1.03]"
                          : "border-gold ring-2 ring-gold/55 scale-[1.03]"
                        : "press-tactile border-white/15 hover:border-accent/60"
                    }`}
                  >
                    <img
                      src={r.image}
                      alt=""
                      decoding="sync"
                      className="h-full w-full object-cover transition-transform duration-150 group-hover:scale-105"
                    />
                    {isSel && (
                      <span className="absolute right-1 top-1 flex h-4 w-4 items-center justify-center rounded-full bg-gold text-slate-950 shadow">
                        <Check className="h-2.5 w-2.5 stroke-[3]" />
                      </span>
                    )}
                    {includeGeneric && r.maturity === "calibrated" && (
                      <span
                        title={r.badge ?? undefined}
                        className="absolute bottom-1 left-1 h-2 w-2 rounded-full bg-statusOk ring-1 ring-black/70"
                      />
                    )}
                  </button>
                );
              })}
          </div>

          {includeGeneric &&
            (() => {
              const std = choices.find((c) => c.id === "standard");
              if (!std) return null;
              const isSel = selectedRulerId === "standard";
              return (
                <button
                  type="button"
                  onClick={() => {
                    onSelectRuler("standard");
                    setOpen(false);
                  }}
                  title={std.summary}
                  className={`press-tactile flex w-full items-center justify-center gap-1.5 rounded-lg border py-1.5 text-[11px] font-medium transition-colors ${
                    isSel
                      ? "border-gold bg-gold/15 text-gold"
                      : "border-white/10 bg-canvas text-inkMuted hover:border-white/25 hover:text-ink"
                  }`}
                >
                  <Crown className="h-3.5 w-3.5 text-gold" />
                  <span>{std.name}</span>
                </button>
              );
            })()}
        </div>
      )}
    </div>
  );
}
