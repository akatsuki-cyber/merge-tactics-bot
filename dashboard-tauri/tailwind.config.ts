import type { Config } from "tailwindcss";

export default {
  content: ["./index.html", "./src/**/*.{ts,tsx}"],
  theme: {
    extend: {
      colors: {
        canvas: "#0E1116",
        surface: "#151A22",
        surfaceHover: "#1C2330",
        borderSubtle: "#262F3F",
        ink: "#E6EDF3",
        inkMuted: "#8B949E",
        accent: "#38BDF8",
        statusOk: "#22C55E",
        statusWarn: "#F59E0B",
        statusErr: "#EF4444",
      },
      fontFamily: {
        sans: ["Inter", "Segoe UI", "system-ui", "sans-serif"],
        mono: ["JetBrains Mono", "Consolas", "monospace"],
      },
    },
  },
  plugins: [],
} satisfies Config;
