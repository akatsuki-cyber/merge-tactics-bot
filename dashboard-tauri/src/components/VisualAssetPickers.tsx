import { useEffect, useMemo, useRef, useState } from "react";
import { Ban, ChevronDown, Lock, Sparkles } from "lucide-react";
import type { AppLanguage } from "../lib/types";
import {
  WIKI_EQUIPMENT,
  WIKI_MODIFIERS,
  WIKI_MOD_MAP,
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
                  alt={label}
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
              onClick={() => !locked && onSelectTroop(t.id)}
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
                alt={label}
                loading="lazy"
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
    if (season === "all") return WIKI_EQUIPMENT;
    return WIKI_EQUIPMENT.filter((e) => e.seasons.includes(season));
  }, [season]);

  return (
    <div className="grid max-h-[192px] grid-cols-7 gap-1.5 overflow-y-auto pr-0.5 sm:grid-cols-8">
      {/* None / Unequip button */}
      <button
        type="button"
        disabled={disabled}
        onClick={() => onSelectItem("")}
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
            onClick={() => !locked && !disabled && onSelectItem(eq.id)}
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
              alt={label}
              loading="lazy"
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
    if (season === "all") return WIKI_MODIFIERS;
    return WIKI_MODIFIERS.filter((m) => m.id === "none" || m.seasons.includes(season));
  }, [season]);

  return (
    <div ref={wrapRef} className="relative">
      <button
        type="button"
        onClick={() => setOpen((v) => !v)}
        className="press-tactile inline-flex h-8 items-center gap-2 rounded-inner border border-white/10 bg-canvas px-2.5 text-xs font-medium text-ink hover:border-accent/40"
      >
        {currentMod?.image ? (
          <img
            src={currentMod.image}
            alt={currentName}
            className="h-4 w-4 rounded object-contain"
          />
        ) : (
          <Sparkles className="h-3.5 w-3.5 text-inkMuted" />
        )}
        <span className="max-w-[140px] truncate">{currentName}</span>
        <ChevronDown className="h-3.5 w-3.5 text-inkMuted" />
      </button>

      {open && (
        <div className="material-popover absolute left-0 top-10 z-50 w-[340px] sm:w-[400px] rounded-xl p-3 space-y-2.5 shadow-xl">
          <div className="flex items-center justify-between">
            <span className="text-xs font-semibold text-ink">
              {language === "fr" ? "Modificateur de combat" : "Combat Modifier"}
            </span>
            <span className="text-[10px] text-inkMuted">
              {language === "fr"
                ? "Seuls les modificateurs combat S12 sont actifs"
                : "Only S12 combat modifiers are selectable"}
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
                      alt={label}
                      loading="lazy"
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
