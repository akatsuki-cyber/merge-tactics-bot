/// <reference types="vite/client" />

// Eagerly bundle all 171 Season 12 wiki WebP sprites (<= 6.3 KB each, ~477 KB total)
// as inline `data:image/webp;base64,...` URIs via Vite `?inline`.
// This guarantees instant, flicker-free rendering with ZERO network fetches,
// ZERO Tauri WebView2 custom-protocol/MIME issues, and ZERO broken images.

const INLINE_WIKI_MODULES = import.meta.glob("../assets/wiki/**/*.webp", {
  eager: true,
  query: "?inline",
  import: "default",
}) as Record<string, string>;

const WIKI_IMAGE_MAP: Record<string, string> = {};

for (const [relPath, dataUri] of Object.entries(INLINE_WIKI_MODULES)) {
  // "../assets/wiki/cards/archer.webp" -> "/wiki/cards/archer.webp"
  const normalized = relPath.replace(/^\.\.\/assets/, "");
  WIKI_IMAGE_MAP[normalized] = dataUri;
}

export function resolveWikiImage(path: string | null | undefined): string | null {
  if (!path) return null;
  return WIKI_IMAGE_MAP[path] ?? path;
}

export function resolveWikiImageReq(path: string): string {
  return WIKI_IMAGE_MAP[path] ?? path;
}
