import type { Config } from "tailwindcss";

export default {
  content: ["./index.html", "./src/**/*.{ts,tsx}"],
  theme: {
    extend: {
      colors: {
        // Dynamic RGB custom properties — supports Apple Dark, Apple Light & System Auto
        canvas: "rgb(var(--c-canvas) / <alpha-value>)",
        surface: "rgb(var(--c-surface) / <alpha-value>)",
        surfaceElevated: "rgb(var(--c-surface-elevated) / <alpha-value>)",
        surfaceHover: "rgb(var(--c-surface-hover) / <alpha-value>)",
        borderSubtle: "rgb(var(--c-border-subtle) / <alpha-value>)",
        borderStrong: "rgb(var(--c-border-strong) / <alpha-value>)",
        ink: "rgb(var(--c-ink) / <alpha-value>)",
        inkMuted: "rgb(var(--c-ink-muted) / <alpha-value>)",
        accent: "rgb(var(--c-accent) / <alpha-value>)",
        gold: "rgb(var(--c-gold) / <alpha-value>)",
        statusOk: "rgb(var(--c-ok) / <alpha-value>)",
        statusWarn: "rgb(var(--c-warn) / <alpha-value>)",
        statusErr: "rgb(var(--c-err) / <alpha-value>)",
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
        inner: "10px",
      },
      boxShadow: {
        card: "var(--shadow-card)",
        cardHover: "var(--shadow-card-hover)",
        popover: "var(--shadow-popover)",
        glowAccent: "var(--shadow-glow-accent)",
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
