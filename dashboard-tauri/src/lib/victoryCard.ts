import type { MatchRecord } from "./types";

export interface VictoryCardInput {
  place: number;
  modifier: string;
  round: string;
  duration_s: number;
  stars_3: number;
  stars_2plus: number;
  synergies: string[];
  rulerLabel?: string;
  timestamp?: string;
}

function fmtDur(sec: number): string {
  const m = Math.floor(sec / 60);
  const s = sec % 60;
  return m > 0 ? `${m}m ${String(s).padStart(2, "0")}s` : `${s}s`;
}

function roundRect(
  ctx: CanvasRenderingContext2D,
  x: number,
  y: number,
  w: number,
  h: number,
  r: number
) {
  ctx.beginPath();
  ctx.moveTo(x + r, y);
  ctx.lineTo(x + w - r, y);
  ctx.quadraticCurveTo(x + w, y, x + w, y + r);
  ctx.lineTo(x + w, y + h - r);
  ctx.quadraticCurveTo(x + w, y + h, x + w - r, y + h);
  ctx.lineTo(x + r, y + h);
  ctx.quadraticCurveTo(x, y + h, x, y + h - r);
  ctx.lineTo(x, y + r);
  ctx.quadraticCurveTo(x, y, x + r, y);
  ctx.closePath();
}

export function renderVictoryCardDataUrl(input: VictoryCardInput): string {
  const W = 1200;
  const H = 630;
  const canvas = document.createElement("canvas");
  canvas.width = W;
  canvas.height = H;
  const ctx = canvas.getContext("2d");
  if (!ctx) return "";

  const accent =
    input.place === 1
      ? "#F5C249"
      : input.place === 2
      ? "#32ADE6"
      : input.place === 3
      ? "#FF9F0A"
      : "#FF453A";

  const placeText =
    input.place === 1
      ? "#1 VICTOIRE"
      : input.place === 2
      ? "#2 TOP 2"
      : input.place === 3
      ? "#3 TOP 3"
      : input.place === 4
      ? "#4 DÉFAITE"
      : "SESSION";

  const trophyDelta =
    input.place === 1 ? "+30" : input.place === 2 ? "+15" : input.place === 3 ? "-10" : input.place === 4 ? "-25" : "—";

  // Obsidian Apple background + radial glow
  ctx.fillStyle = "#090B0E";
  ctx.fillRect(0, 0, W, H);

  const rad = ctx.createRadialGradient(210, 120, 30, 210, 120, 680);
  rad.addColorStop(0, `${accent}33`);
  rad.addColorStop(1, "rgba(9,11,14,0)");
  ctx.fillStyle = rad;
  ctx.fillRect(0, 0, W, H);

  const rad2 = ctx.createRadialGradient(1040, 560, 20, 1040, 560, 460);
  rad2.addColorStop(0, "rgba(50,173,230,0.16)");
  rad2.addColorStop(1, "rgba(9,11,14,0)");
  ctx.fillStyle = rad2;
  ctx.fillRect(0, 0, W, H);

  // Outer glass card frame
  roundRect(ctx, 44, 44, W - 88, H - 88, 28);
  ctx.fillStyle = "rgba(21, 25, 31, 0.88)";
  ctx.fill();
  ctx.lineWidth = 2;
  ctx.strokeStyle = "rgba(255,255,255,0.10)";
  ctx.stroke();

  // Top badge bar
  roundRect(ctx, 84, 84, 240, 44, 22);
  ctx.fillStyle = `${accent}24`;
  ctx.fill();
  ctx.strokeStyle = `${accent}88`;
  ctx.lineWidth = 1.5;
  ctx.stroke();

  ctx.fillStyle = accent;
  ctx.font = "700 18px 'Segoe UI', system-ui, sans-serif";
  ctx.fillText(placeText, 110, 113);

  ctx.fillStyle = "#8D96A3";
  ctx.font = "600 16px 'Segoe UI', system-ui, sans-serif";
  ctx.fillText("MERGE TACTICS · SAISON 12", 842, 112);

  // Hero Headline
  ctx.fillStyle = "#F5F7FA";
  ctx.font = "700 58px 'Segoe UI', system-ui, sans-serif";
  ctx.fillText(
    input.place === 1 ? "Victoire Royale" : input.place === 2 ? "Podium Top 2" : `Match ${input.round}`,
    84,
    210
  );

  ctx.fillStyle = "#8D96A3";
  ctx.font = "500 22px 'Segoe UI', system-ui, sans-serif";
  const modClean = (input.modifier || "standard").replace(/_/g, " ");
  ctx.fillText(
    `${input.rulerLabel || "Royale King"}  ·  Modificateur : ${modClean}`,
    84,
    252
  );

  // 4 Stat Tiles
  const stats = [
    { label: "TROPHÉES", val: `${trophyDelta} 🏆`, color: accent },
    { label: "ROUND FINAL", val: input.round || "R?", color: "#F5F7FA" },
    { label: "UNITÉS 3★", val: `${input.stars_3}× 3★`, color: "#F5C249" },
    { label: "DURÉE", val: fmtDur(input.duration_s), color: "#32ADE6" },
  ];

  stats.forEach((st, idx) => {
    const x = 84 + idx * 262;
    const y = 294;
    roundRect(ctx, x, y, 244, 118, 18);
    ctx.fillStyle = "rgba(12, 15, 19, 0.9)";
    ctx.fill();
    ctx.strokeStyle = "rgba(255,255,255,0.08)";
    ctx.lineWidth = 1.5;
    ctx.stroke();

    ctx.fillStyle = "#8D96A3";
    ctx.font = "600 13px 'Segoe UI', system-ui, sans-serif";
    ctx.fillText(st.label, x + 22, y + 36);

    ctx.fillStyle = st.color;
    ctx.font = "700 34px 'Segoe UI', system-ui, sans-serif";
    ctx.fillText(st.val, x + 22, y + 88);
  });

  // Synergies Pills
  ctx.fillStyle = "#8D96A3";
  ctx.font = "600 14px 'Segoe UI', system-ui, sans-serif";
  ctx.fillText("SYNERGIES ACTIVES", 84, 456);

  const syns = input.synergies.length > 0 ? input.synergies.slice(0, 7) : ["Équipe Saison 12"];
  let px = 84;
  ctx.font = "600 17px 'Segoe UI', system-ui, sans-serif";
  for (const s of syns) {
    const tw = ctx.measureText(s).width + 32;
    if (px + tw > W - 84) break;
    roundRect(ctx, px, 472, tw, 38, 10);
    ctx.fillStyle = "rgba(50, 173, 230, 0.14)";
    ctx.fill();
    ctx.strokeStyle = "rgba(50, 173, 230, 0.35)";
    ctx.lineWidth = 1.2;
    ctx.stroke();
    ctx.fillStyle = "#E8F6FD";
    ctx.fillText(s, px + 16, 497);
    px += tw + 12;
  }

  // Footer
  ctx.fillStyle = "#6C7685";
  ctx.font = "500 15px 'Segoe UI', system-ui, sans-serif";
  ctx.fillText(
    `Généré par Merge Tactics Control v2.0  ·  Stockfish 2D Hex Engine${input.timestamp ? `  ·  ${input.timestamp}` : ""}`,
    84,
    558
  );

  return canvas.toDataURL("image/png");
}

export function matchRecordToCardInput(m: MatchRecord, rulerLabel?: string): VictoryCardInput {
  return {
    place: m.place,
    modifier: m.modifier,
    round: m.round,
    duration_s: m.duration_s,
    stars_3: m.stars_3,
    stars_2plus: m.stars_2plus,
    synergies: m.synergies,
    rulerLabel,
    timestamp: m.timestamp,
  };
}

export function downloadDataUrlPng(dataUrl: string, filename: string) {
  const a = document.createElement("a");
  a.href = dataUrl;
  a.download = filename;
  document.body.appendChild(a);
  a.click();
  document.body.removeChild(a);
}
