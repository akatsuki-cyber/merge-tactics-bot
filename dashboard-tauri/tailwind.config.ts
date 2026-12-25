import type { Config } from "tailwindcss";

export default {
  content: ["./index.html", "./src/**/*.{ts,tsx}"],
  theme: {
    extend: {
      colors: {
        // Apple macOS Sequoia calibrated neutral obsidian-charcoal dark palette
        canvas: "#0B0C0F",
        surface: "#15171D",
        surfaceElevated: "#1E2129",
        surfaceHover: "#262A34",
        borderSubtle: "#262A34",
        borderStrong: "#383E4D",
        ink: "#F5F5F7",
        inkMuted: "#989EA9",
        // Apple System Dark calibrated vibrant semantic colors
        accent: "#32ADE6",
        gold: "#FFD60A",
        statusOk: "#30D158",
        statusWarn: "#FF9F0A",
        statusErr: "#FF453A",
      },
      fontFamily: {
        sans: [
          "Segoe UI Variable Text",
          "Segoe UI Variable Display",
          "Segoe UI",
          "-apple-system",
          "BlinkMacSystemFont",
          "system-ui",
          "sans-serif",
        ],
        mono: ["Cascadia Code", "JetBrains Mono", "SF Mono", "Consolas", "monospace"],
      },
      borderRadius: {
        // Concentric geometry helpers: outer 16px (2xl) -> pad 6px -> inner 10px
        inner: "10px",
      },
      boxShadow: {
        card: "0 1px 2px rgba(0, 0, 0, 0.38), inset 0 1px 0 0 rgba(255, 255, 255, 0.055)",
        cardHover: "0 10px 28px -12px rgba(0, 0, 0, 0.65), inset 0 1px 0 0 rgba(255, 255, 255, 0.08)",
        popover: "0 24px 60px -14px rgba(0, 0, 0, 0.78), inset 0 1px 0 0 rgba(255, 255, 255, 0.08)",
        glowAccent: "0 4px 20px -4px rgba(50, 173, 230, 0.42)",
      },
      keyframes: {
        shimmer: {
          "0%": { transform: "translateX(-100%)" },
          "100%": { transform: "translateX(200%)" },
        },
      },
      animation: {
        shimmer: "shimmer 2.4s infinite ease-in-out",
      },
    },
  },
  plugins: [],
} satisfies Config;
