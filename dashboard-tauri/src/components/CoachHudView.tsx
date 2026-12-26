import {
  Eye,
  Square,
  Maximize2,
  Heart,
  Zap,
  Sparkles,
  AlertTriangle,
  TrendingUp,
} from "lucide-react";
import type { BotStatusPayload, BusyAction, ObservePayload } from "../lib/types";
import { MOCK_OBSERVE_PAYLOAD } from "../lib/tauri";

interface CoachHudViewProps {
  status: BotStatusPayload;
  observe: ObservePayload | null;
  busyAction: BusyAction;
  onStop: () => void;
  onExpand: () => void;
}

export function CoachHudView({
  status,
  observe,
  busyAction,
  onStop,
  onExpand,
}: CoachHudViewProps) {
  const data = observe ?? MOCK_OBSERVE_PAYLOAD;
  const isLive = status.state === "running";
  const isBuy = data.rec_action === "buy";

  return (
    <div className="app-canvas-bg flex h-screen w-screen flex-col justify-between border border-accent/35 p-3 select-none">
      {/* Draggable Top Bar */}
      <div
        data-tauri-drag-region
        className="flex items-center justify-between gap-2 border-b border-white/[0.08] pb-2"
      >
        <div data-tauri-drag-region className="flex items-center gap-2 min-w-0">
          <div className="flex h-7 w-7 shrink-0 items-center justify-center rounded-lg border border-accent/35 bg-accent/15 text-accent">
            <Eye className="h-3.5 w-3.5" />
          </div>
          <div data-tauri-drag-region className="min-w-0">
            <div className="text-xs font-semibold text-ink truncate">
              AI Live Coach · 0 clic
            </div>
            <div className="flex items-center gap-1.5 text-[10px] text-inkMuted">
              <span
                className={`h-1.5 w-1.5 rounded-full ${
                  isLive ? "bg-statusOk animate-pulse" : "bg-accent"
                }`}
              />
              {isLive ? "Lecture directe (résolution native)" : "Aperçu HUD · prêt"}
            </div>
          </div>
        </div>

        <div className="flex items-center gap-1 shrink-0">
          {isLive && (
            <button
              type="button"
              disabled={busyAction !== null}
              onClick={onStop}
              title="Arrêter le Coach Live"
              className="press-tactile flex h-7 w-7 items-center justify-center rounded-lg border border-statusErr/35 bg-statusErr/15 text-statusErr disabled:opacity-40"
            >
              <Square className="h-3 w-3 fill-current" />
            </button>
          )}
          <button
            type="button"
            onClick={onExpand}
            title="Revenir à la fenêtre complète"
            className="press-tactile flex h-7 w-7 items-center justify-center rounded-lg border border-white/10 bg-surfaceElevated text-ink hover:bg-surfaceHover"
          >
            <Maximize2 className="h-3.5 w-3.5" />
          </button>
        </div>
      </div>

      {/* Live Round Telemetry */}
      <div className="grid grid-cols-4 gap-1.5 py-2 text-center font-mono text-xs tabular-nums">
        <div className="rounded-lg border border-white/10 bg-surface/85 py-1.5">
          <div className="text-[9px] text-inkMuted">ROUND</div>
          <div className="font-bold text-ink">R{data.round}</div>
        </div>
        <div className="rounded-lg border border-white/10 bg-surface/85 py-1.5">
          <div className="text-[9px] text-inkMuted">PV</div>
          <div className="inline-flex items-center justify-center gap-0.5 font-bold text-ink">
            <Heart className="h-3 w-3 text-statusErr" />
            {data.hp ?? "?"}
          </div>
        </div>
        <div className="rounded-lg border border-white/10 bg-surface/85 py-1.5">
          <div className="text-[9px] text-inkMuted">ÉLIXIR</div>
          <div className="inline-flex items-center justify-center gap-0.5 font-bold text-gold">
            <Zap className="h-3 w-3" />
            {data.elixir ?? "?"}
          </div>
        </div>
        <div className="rounded-lg border border-white/10 bg-surface/85 py-1.5">
          <div className="text-[9px] text-inkMuted">V_φ E[🏆]</div>
          <div className="inline-flex items-center justify-center gap-0.5 font-bold text-statusOk">
            <TrendingUp className="h-3 w-3" />
            {data.expected_trophies != null
              ? `${data.expected_trophies >= 0 ? "+" : ""}${data.expected_trophies.toFixed(1)}`
              : "—"}
          </div>
        </div>
      </div>

      {/* Hero Recommendation Card */}
      <div
        className={`rounded-xl border p-3 space-y-1.5 ${
          isBuy
            ? "border-statusOk/45 bg-statusOk/10"
            : "border-accent/35 bg-accent/10"
        }`}
      >
        <div className="flex items-center justify-between text-[10px] font-semibold uppercase tracking-wider">
          <span className={isBuy ? "text-statusOk" : "text-accent"}>
            <Sparkles className="inline h-3 w-3 mr-1" />
            Conseil Expectimax + PolicyNet
          </span>
          <span className="font-mono text-inkMuted">{data.rec_tag}</span>
        </div>
        <div className="text-base font-bold text-ink">
          {data.rec_unit
            ? `Achète ${data.rec_unit.replace(/_/g, " ")}`
            : data.recommendation}
        </div>
      </div>

      {/* 3-Card Shop Strip */}
      <div className="space-y-1.5 py-2">
        <div className="text-[10px] font-semibold uppercase tracking-wider text-inkMuted">
          Boutique lue ({data.shop.length})
        </div>
        <div className="grid grid-cols-3 gap-1.5">
          {data.shop.map((card, i) => (
            <div
              key={`${card.name}-${i}`}
              className={`rounded-lg border p-2 text-center ${
                card.recommended
                  ? "border-statusOk/60 bg-statusOk/15 ring-1 ring-statusOk/40"
                  : card.is_merge
                  ? "border-gold/45 bg-gold/10"
                  : "border-white/10 bg-surface/80"
              }`}
            >
              <div className="truncate text-[11px] font-semibold text-ink">
                {card.name.replace(/_/g, " ")}
              </div>
              <div className="mt-0.5 flex items-center justify-center gap-1 font-mono text-[10px]">
                <span className="text-gold">{card.cost}⚡</span>
                {card.is_merge && (
                  <span className="rounded bg-gold/20 px-1 text-[9px] font-bold text-gold">
                    FUSION
                  </span>
                )}
              </div>
            </div>
          ))}
          {data.shop.length === 0 && (
            <div className="col-span-3 rounded-lg border border-dashed border-white/10 py-3 text-center text-[11px] text-inkMuted">
              En attente de la phase de déploiement...
            </div>
          )}
        </div>
      </div>

      {/* Placement Alert */}
      {data.placement_tip ? (
        <div className="flex items-start gap-2 rounded-lg border border-statusWarn/40 bg-statusWarn/15 px-2.5 py-2 text-[11px] text-statusWarn">
          <AlertTriangle className="mt-0.5 h-3.5 w-3.5 shrink-0" />
          <span>{data.placement_tip}</span>
        </div>
      ) : (
        <div className="rounded-lg border border-white/10 bg-surface/70 px-2.5 py-1.5 text-[11px] text-inkMuted">
          Plateau détecté : {data.board_count} unités · Banc : {data.bench_count}
        </div>
      )}

      <div className="pt-2 text-center text-[10px] text-inkMuted">
        Mode 100 % passif · Zéro tap, zéro swipe · Épinglé au premier plan
      </div>
    </div>
  );
}
