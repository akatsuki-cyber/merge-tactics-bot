"""
Merge Tactics Bot — Decoupled Desktop Dashboard & Launcher.

Launches `run_tablet.py` / `bot.py` and `utils/auto_audit.py` strictly as
subprocess calls (shell=False, allowlisted arguments) without coupling to or
modifying the bot core. Runs with `customtkinter` when installed.

Note: PyInstaller packaging makes distribution easier for Windows users, not
reverse-engineering-proof (the project itself is open source). Security here
focuses on zero hardcoded secrets, strict subprocess argument validation, local
execution only, and clean device resolution restoration on exit.
"""

from dataclasses import dataclass
import os
import queue
import re
import shutil
import signal
import subprocess
import sys
import threading
import time

PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))

ALLOWED_PLANNERS = ("expectimax", "search", "greedy")
ALLOWED_TRANSPORTS = ("auto", "scrcpy", "adb")
ALLOWED_RULERS = ("royale_king",)
MATCH_CHOICES = ("1", "3", "5", "10", "Infini")

MATCHES_LOG_PATH = os.path.join(PROJECT_ROOT, "logs", "matches.log")
FLIGHT_DIR_PATH = os.path.join(PROJECT_ROOT, "logs", "flight_recorder")

_SUMMARY_PLACE_RE = re.compile(r"place=([1-4])")
_SUMMARY_MOD_RE = re.compile(r"mod=([a-z0-9_]+)")
_SUMMARY_DUR_RE = re.compile(r"dur=(\d+s)")
_SUMMARY_ROUND_RE = re.compile(r"\|\s*(R\d+)\s*\|")
_SUMMARY_STARS_RE = re.compile(r"2\*\+=(\d+)\s+3\*=(\d+)")
_SUMMARY_TS_RE = re.compile(r"^(\d{4}-\d{2}-\d{2}\s+\d{2}:\d{2}:\d{2})")


@dataclass(frozen=True)
class PrereqStatus:
    label: str
    ok: bool
    detail: str
    optional: bool = False


def resolve_python_exe(root=PROJECT_ROOT):
    """Prefer the project's `.venv` Python interpreter when present."""
    candidates = [
        os.path.join(root, ".venv", "Scripts", "python.exe"),
        os.path.join(root, "venv", "Scripts", "python.exe"),
        os.path.join(root, ".venv", "bin", "python"),
    ]
    for path in candidates:
        if os.path.isfile(path):
            return path
    return sys.executable


def _run_quick_cmd(args, timeout=4.0):
    try:
        kwargs = {
            "stdout": subprocess.PIPE,
            "stderr": subprocess.PIPE,
            "text": True,
            "timeout": timeout,
            "shell": False,
        }
        if os.name == "nt":
            kwargs["creationflags"] = getattr(subprocess, "CREATE_NO_WINDOW", 0)
        return subprocess.run(args, **kwargs)
    except Exception:
        return None


def check_prerequisites(root=PROJECT_ROOT):
    """Return live prerequisite checks for launching Merge Tactics Bot safely."""
    checks = []

    py_exe = resolve_python_exe(root)
    is_venv = ".venv" in py_exe or "venv" in py_exe
    checks.append(
        PrereqStatus(
            "Python (.venv)",
            os.path.isfile(py_exe),
            os.path.basename(py_exe) + (" (venv)" if is_venv else " (système)"),
        )
    )

    adb_path = shutil.which("adb")
    if adb_path:
        res = _run_quick_cmd([adb_path, "devices"], timeout=4.0)
        devices = []
        if res and res.returncode == 0:
            for line in (res.stdout or "").splitlines()[1:]:
                parts = line.strip().split()
                if len(parts) >= 2 and parts[1] == "device":
                    devices.append(parts[0])
        if devices:
            checks.append(PrereqStatus("ADB / Appareil USB", True, f"Connecté : {', '.join(devices)}"))
        else:
            checks.append(
                PrereqStatus("ADB / Appareil USB", False, "Aucun appareil en mode débogage USB")
            )
    else:
        checks.append(PrereqStatus("ADB / Appareil USB", False, "adb introuvable dans le PATH"))

    scrcpy_ok = shutil.which("scrcpy") is not None
    checks.append(
        PrereqStatus(
            "scrcpy (flux rapide)",
            scrcpy_ok,
            "Disponible" if scrcpy_ok else "Absent (fallback ADB plus lent)",
            optional=True,
        )
    )

    surr_path = os.path.join(root, "models", "combat_surrogate.npz")
    checks.append(
        PrereqStatus(
            "Surrogate neuronal",
            os.path.isfile(surr_path),
            "combat_surrogate.npz OK" if os.path.isfile(surr_path) else "Manquant (mode sans surrogate)",
            optional=True,
        )
    )

    crop_path = os.path.join(root, "models", "unit_crop_clf.onnx")
    yolo_path = os.path.join(root, "models", "board_yolo.onnx")
    onnx_ok = os.path.isfile(crop_path) or os.path.isfile(yolo_path)
    onnx_parts = []
    if os.path.isfile(crop_path):
        onnx_parts.append("crop")
    if os.path.isfile(yolo_path):
        onnx_parts.append("yolo")
    checks.append(
        PrereqStatus(
            "Modèles ONNX (0-tap)",
            onnx_ok,
            f"Présents ({', '.join(onnx_parts)})" if onnx_ok else "Absents (fallback SIFT)",
            optional=True,
        )
    )

    tpl_dir = os.path.join(root, "templates")
    checks.append(
        PrereqStatus(
            "Templates OpenCV",
            os.path.isdir(tpl_dir),
            "templates/ OK" if os.path.isdir(tpl_dir) else "Dossier templates/ manquant",
        )
    )
    return checks


def build_bot_command(
    planner="expectimax",
    transport="auto",
    ruler="royale_king",
    matches_choice="5",
    record_flight=True,
    collect_dataset=False,
    auto_search=True,
    root=PROJECT_ROOT,
):
    """Build a validated argv list (`shell=False`) for `run_tablet.py`."""
    if planner not in ALLOWED_PLANNERS:
        raise ValueError(f"Unsupported planner: {planner}")
    if transport not in ALLOWED_TRANSPORTS:
        raise ValueError(f"Unsupported transport: {transport}")
    if ruler not in ALLOWED_RULERS:
        raise ValueError(f"Unsupported ruler: {ruler}")

    py_exe = resolve_python_exe(root)
    script = os.path.join(root, "run_tablet.py")
    cmd = [
        py_exe,
        "-u",
        script,
        "--planner",
        planner,
        "--transport",
        transport,
        "--ruler",
        ruler,
    ]
    if str(matches_choice).strip().lower() not in ("infini", "infinite", ""):
        n_matches = int(matches_choice)
        if not (1 <= n_matches <= 100):
            raise ValueError(f"Matches count out of range (1..100): {n_matches}")
        cmd.extend(["--matches", str(n_matches)])
    if not auto_search:
        cmd.append("--no-search")
    if not record_flight:
        cmd.append("--no-record")
    if collect_dataset:
        cmd.append("--collect-dataset")
    return cmd


def build_audit_command(last_matches=5, root=PROJECT_ROOT):
    """Build a validated argv list (`shell=False`) for `utils/auto_audit.py`."""
    n = int(last_matches)
    if not (1 <= n <= 50):
        raise ValueError(f"last_matches out of range (1..50): {n}")
    return [resolve_python_exe(root), "-u", os.path.join(root, "utils", "auto_audit.py"), "--last", str(n)]


def parse_matches_log(path=MATCHES_LOG_PATH, limit=15):
    """Parse recent match summaries from `logs/matches.log` and compute KPIs."""
    if not path or not os.path.isfile(path):
        return {
            "rows": [],
            "total": 0,
            "top1": 0,
            "top2": 0,
            "top1_rate": 0.0,
            "top2_rate": 0.0,
            "avg_place": None,
        }
    rows = []
    with open(path, encoding="utf-8", errors="replace") as f:
        for line in f:
            line = line.strip()
            if not line or "ruler=" not in line:
                continue
            m_place = _SUMMARY_PLACE_RE.search(line)
            m_mod = _SUMMARY_MOD_RE.search(line)
            m_dur = _SUMMARY_DUR_RE.search(line)
            m_rnd = _SUMMARY_ROUND_RE.search(line)
            m_st = _SUMMARY_STARS_RE.search(line)
            m_ts = _SUMMARY_TS_RE.search(line)
            rows.append({
                "ts": m_ts.group(1)[5:16] if m_ts else "",
                "place": int(m_place.group(1)) if m_place else None,
                "mod": m_mod.group(1) if m_mod else "none",
                "round": m_rnd.group(1) if m_rnd else "?",
                "dur": m_dur.group(1) if m_dur else "?",
                "stars": f"{m_st.group(1)}/{m_st.group(2)}" if m_st else "?",
            })
    recent = rows[-limit:] if limit and limit > 0 else rows
    placed = [r["place"] for r in recent if r["place"] in (1, 2, 3, 4)]
    n_placed = len(placed)
    return {
        "rows": list(reversed(recent)),
        "total": len(recent),
        "top1": sum(1 for p in placed if p == 1),
        "top2": sum(1 for p in placed if p <= 2),
        "top1_rate": (sum(1 for p in placed if p == 1) / n_placed) if n_placed else 0.0,
        "top2_rate": (sum(1 for p in placed if p <= 2) / n_placed) if n_placed else 0.0,
        "avg_place": (sum(placed) / n_placed) if n_placed else None,
    }


def _line_matches_filter(line, filt):
    if filt == "Tout":
        return True
    if filt == "Alertes":
        return any(tok in line for tok in ("WARNING", "ERROR", "FAILED", "[NET]", "[WATCHDOG]"))
    if filt == "Résumé/Achats":
        return any(tok in line for tok in ("[SUMMARY]", "[BUY]", "[ITEM]", "[SELL]", "[QUEST]", "[END]", "[AUTO-AUDIT]", "AUTO-AUDIT"))
    return True


def launch_gui():
    try:
        import customtkinter as ctk
    except ImportError:
        print(
            "[ERREUR] customtkinter n'est pas installé.\n"
            "Installe-le avec : pip install -r requirements-dashboard.txt"
        )
        sys.exit(1)

    ctk.set_appearance_mode("dark")
    ctk.set_default_color_theme("blue")

    class DashboardApp(ctk.CTk):
        def __init__(self):
            super().__init__()
            self.title("Merge Tactics Bot — Dashboard (Prototype)")
            self.geometry("1080x700")
            self.minsize(920, 600)

            self._proc = None
            self._log_queue = queue.Queue()
            self._all_logs = []
            self._filter_mode = ctk.StringVar(value="Tout")

            self._build_ui()
            self._refresh_prereqs()
            self._refresh_results()
            self.after(120, self._drain_logs)
            self.protocol("WM_DELETE_WINDOW", self._on_close)

        def _build_ui(self):
            self.grid_columnconfigure(0, weight=0, minsize=350)
            self.grid_columnconfigure(1, weight=1)
            self.grid_rowconfigure(1, weight=1)

            # Header
            header = ctk.CTkFrame(self, corner_radius=10)
            header.grid(row=0, column=0, columnspan=2, sticky="ew", padx=12, pady=(12, 6))
            header.grid_columnconfigure(0, weight=1)

            title_lbl = ctk.CTkLabel(
                header,
                text="Merge Tactics Bot — Launcher & Dashboard",
                font=ctk.CTkFont(size=18, weight="bold"),
            )
            title_lbl.grid(row=0, column=0, sticky="w", padx=14, pady=(10, 2))
            sub_lbl = ctk.CTkLabel(
                header,
                text="Prototype expérimental S12 (UI espagnole, 900×1600 USB) • Pilotage subprocess découplé",
                font=ctk.CTkFont(size=12),
                text_color="#9CA3AF",
            )
            sub_lbl.grid(row=1, column=0, sticky="w", padx=14, pady=(0, 10))

            self.status_badge = ctk.CTkLabel(
                header,
                text="● PRÊT",
                font=ctk.CTkFont(size=13, weight="bold"),
                text_color="#34D399",
            )
            self.status_badge.grid(row=0, column=1, rowspan=2, padx=16, pady=10)

            # Left panel: prereqs + launch config
            left = ctk.CTkFrame(self, corner_radius=10)
            left.grid(row=1, column=0, sticky="nsew", padx=(12, 6), pady=(6, 12))
            left.grid_columnconfigure(0, weight=1)

            prereq_hdr = ctk.CTkFrame(left, fg_color="transparent")
            prereq_hdr.grid(row=0, column=0, sticky="ew", padx=12, pady=(12, 4))
            prereq_hdr.grid_columnconfigure(0, weight=1)
            ctk.CTkLabel(
                prereq_hdr, text="Prérequis", font=ctk.CTkFont(size=14, weight="bold")
            ).grid(row=0, column=0, sticky="w")
            ctk.CTkButton(
                prereq_hdr, text="Vérifier", width=80, height=26, command=self._refresh_prereqs
            ).grid(row=0, column=1, sticky="e")

            self.prereq_box = ctk.CTkFrame(left, corner_radius=8)
            self.prereq_box.grid(row=1, column=0, sticky="ew", padx=12, pady=4)

            ctk.CTkLabel(
                left,
                text="Jeu ouvert en espagnol sur l'écran « Batalla ».",
                font=ctk.CTkFont(size=11),
                text_color="#FBBF24",
            ).grid(row=2, column=0, sticky="w", padx=14, pady=(2, 8))

            # Config section
            ctk.CTkLabel(
                left, text="Configuration du run", font=ctk.CTkFont(size=14, weight="bold")
            ).grid(row=3, column=0, sticky="w", padx=12, pady=(8, 4))

            cfg = ctk.CTkFrame(left, corner_radius=8)
            cfg.grid(row=4, column=0, sticky="ew", padx=12, pady=4)
            cfg.grid_columnconfigure(1, weight=1)

            self.planner_var = ctk.StringVar(value="expectimax")
            self.transport_var = ctk.StringVar(value="auto")
            self.matches_var = ctk.StringVar(value="5")
            self.record_var = ctk.BooleanVar(value=True)
            self.collect_var = ctk.BooleanVar(value=False)
            self.autosearch_var = ctk.BooleanVar(value=True)

            ctk.CTkLabel(cfg, text="Planner").grid(row=0, column=0, sticky="w", padx=10, pady=6)
            ctk.CTkOptionMenu(cfg, values=list(ALLOWED_PLANNERS), variable=self.planner_var).grid(
                row=0, column=1, sticky="ew", padx=10, pady=6
            )
            ctk.CTkLabel(cfg, text="Transport").grid(row=1, column=0, sticky="w", padx=10, pady=6)
            ctk.CTkOptionMenu(cfg, values=list(ALLOWED_TRANSPORTS), variable=self.transport_var).grid(
                row=1, column=1, sticky="ew", padx=10, pady=6
            )
            ctk.CTkLabel(cfg, text="Matchs").grid(row=2, column=0, sticky="w", padx=10, pady=6)
            ctk.CTkOptionMenu(cfg, values=list(MATCH_CHOICES), variable=self.matches_var).grid(
                row=2, column=1, sticky="ew", padx=10, pady=6
            )
            ctk.CTkCheckBox(cfg, text="FlightRecorder (boîte noire)", variable=self.record_var).grid(
                row=3, column=0, columnspan=2, sticky="w", padx=10, pady=(6, 3)
            )
            ctk.CTkCheckBox(cfg, text="Auto-recherche « Batalla »", variable=self.autosearch_var).grid(
                row=4, column=0, columnspan=2, sticky="w", padx=10, pady=3
            )
            ctk.CTkCheckBox(cfg, text="Collecter dataset ONNX", variable=self.collect_var).grid(
                row=5, column=0, columnspan=2, sticky="w", padx=10, pady=(3, 8)
            )

            # Action buttons
            self.start_btn = ctk.CTkButton(
                left,
                text="▶  Démarrer le bot",
                height=38,
                fg_color="#059669",
                hover_color="#047857",
                font=ctk.CTkFont(size=13, weight="bold"),
                command=self._start_bot,
            )
            self.start_btn.grid(row=5, column=0, sticky="ew", padx=12, pady=(12, 5))

            self.stop_btn = ctk.CTkButton(
                left,
                text="■  Arrêter proprement",
                height=34,
                fg_color="#DC2626",
                hover_color="#B91C1C",
                state="disabled",
                command=self._stop_bot,
            )
            self.stop_btn.grid(row=6, column=0, sticky="ew", padx=12, pady=4)

            util_row = ctk.CTkFrame(left, fg_color="transparent")
            util_row.grid(row=7, column=0, sticky="ew", padx=12, pady=(8, 12))
            util_row.grid_columnconfigure((0, 1), weight=1)
            ctk.CTkButton(
                util_row, text="Auto-Audit (5)", height=30, command=self._run_audit
            ).grid(row=0, column=0, sticky="ew", padx=(0, 4))
            ctk.CTkButton(
                util_row, text="Dossier logs", height=30, command=self._open_logs_dir
            ).grid(row=0, column=1, sticky="ew", padx=(4, 0))

            # Right panel: Tabs (Logs | Résultats)
            tabs = ctk.CTkTabview(self, corner_radius=10)
            tabs.grid(row=1, column=1, sticky="nsew", padx=(6, 12), pady=(6, 12))
            tab_logs = tabs.add("Logs live")
            tab_res = tabs.add("Résultats récents")

            # Logs tab
            tab_logs.grid_columnconfigure(0, weight=1)
            tab_logs.grid_rowconfigure(1, weight=1)
            log_bar = ctk.CTkFrame(tab_logs, fg_color="transparent")
            log_bar.grid(row=0, column=0, sticky="ew", pady=(0, 6))
            log_bar.grid_columnconfigure(0, weight=1)
            seg = ctk.CTkSegmentedButton(
                log_bar,
                values=["Tout", "Résumé/Achats", "Alertes"],
                variable=self._filter_mode,
                command=lambda _v: self._rerender_logs(),
            )
            seg.grid(row=0, column=0, sticky="w")
            ctk.CTkButton(log_bar, text="Effacer", width=72, height=28, command=self._clear_logs).grid(
                row=0, column=1, sticky="e"
            )

            self.log_text = ctk.CTkTextbox(
                tab_logs, font=ctk.CTkFont(family="Consolas", size=12), wrap="word"
            )
            self.log_text.grid(row=1, column=0, sticky="nsew")
            self.log_text.configure(state="disabled")

            # Results tab
            tab_res.grid_columnconfigure(0, weight=1)
            tab_res.grid_rowconfigure(2, weight=1)
            res_hdr = ctk.CTkFrame(tab_res, fg_color="transparent")
            res_hdr.grid(row=0, column=0, sticky="ew", pady=(0, 6))
            res_hdr.grid_columnconfigure(0, weight=1)
            ctk.CTkLabel(
                res_hdr,
                text="Derniers 15 matchs (logs/matches.log)",
                font=ctk.CTkFont(size=13, weight="bold"),
            ).grid(row=0, column=0, sticky="w")
            ctk.CTkButton(
                res_hdr, text="Actualiser", width=86, height=28, command=self._refresh_results
            ).grid(row=0, column=1, sticky="e")

            self.kpi_lbl = ctk.CTkLabel(
                tab_res,
                text="Matchs: 0 | Top 1: 0% | Top 2: 0% | Place moy.: -",
                font=ctk.CTkFont(size=13, weight="bold"),
                text_color="#60A5FA",
            )
            self.kpi_lbl.grid(row=1, column=0, sticky="w", pady=(0, 6))

            self.results_text = ctk.CTkTextbox(
                tab_res, font=ctk.CTkFont(family="Consolas", size=12), wrap="none"
            )
            self.results_text.grid(row=2, column=0, sticky="nsew")
            self.results_text.configure(state="disabled")

        def _refresh_prereqs(self):
            for w in self.prereq_box.winfo_children():
                w.destroy()
            checks = check_prerequisites()
            for idx, ch in enumerate(checks):
                icon = "✓" if ch.ok else ("!" if ch.optional else "✗")
                color = "#34D399" if ch.ok else ("#FBBF24" if ch.optional else "#F87171")
                row = ctk.CTkFrame(self.prereq_box, fg_color="transparent")
                row.grid(row=idx, column=0, sticky="ew", padx=8, pady=2)
                ctk.CTkLabel(
                    row,
                    text=f"{icon}  {ch.label}",
                    text_color=color,
                    font=ctk.CTkFont(size=12, weight="bold"),
                    width=165,
                    anchor="w",
                ).pack(side="left")
                ctk.CTkLabel(
                    row,
                    text=ch.detail,
                    text_color="#D1D5DB",
                    font=ctk.CTkFont(size=11),
                    anchor="w",
                ).pack(side="left", padx=(4, 0))

        def _append_log(self, line):
            self._log_queue.put(line)

        def _drain_logs(self):
            flushed = []
            try:
                while len(flushed) < 80:
                    flushed.append(self._log_queue.get_nowait())
            except queue.Empty:
                pass
            if flushed:
                self._all_logs.extend(flushed)
                if len(self._all_logs) > 2500:
                    self._all_logs = self._all_logs[-2000:]
                filt = self._filter_mode.get()
                visible = [ln for ln in flushed if _line_matches_filter(ln, filt)]
                if visible:
                    self.log_text.configure(state="normal")
                    self.log_text.insert("end", "\n".join(visible) + "\n")
                    self.log_text.see("end")
                    self.log_text.configure(state="disabled")
            self.after(120, self._drain_logs)

        def _rerender_logs(self):
            filt = self._filter_mode.get()
            visible = [ln for ln in self._all_logs if _line_matches_filter(ln, filt)]
            self.log_text.configure(state="normal")
            self.log_text.delete("1.0", "end")
            if visible:
                self.log_text.insert("end", "\n".join(visible) + "\n")
                self.log_text.see("end")
            self.log_text.configure(state="disabled")

        def _clear_logs(self):
            self._all_logs.clear()
            self.log_text.configure(state="normal")
            self.log_text.delete("1.0", "end")
            self.log_text.configure(state="disabled")

        def _set_running_ui(self, running):
            if running:
                self.status_badge.configure(text="● EN COURS", text_color="#60A5FA")
                self.start_btn.configure(state="disabled")
                self.stop_btn.configure(state="normal")
            else:
                self.status_badge.configure(text="● PRÊT", text_color="#34D399")
                self.start_btn.configure(state="normal")
                self.stop_btn.configure(state="disabled")

        def _spawn_reader(self, proc, label, on_done=None):
            def _worker():
                try:
                    for raw in iter(proc.stdout.readline, ""):
                        if raw:
                            self._append_log(raw.rstrip("\r\n"))
                except Exception as exc:
                    self._append_log(f"[DASHBOARD] Erreur lecture {label}: {exc}")
                finally:
                    rc = proc.wait()
                    self._append_log(f"[DASHBOARD] {label} terminé (exit={rc}).")
                    if on_done:
                        self.after(0, on_done)

            threading.Thread(target=_worker, daemon=True).start()

        def _start_bot(self):
            if self._proc is not None and self._proc.poll() is None:
                return
            try:
                cmd = build_bot_command(
                    planner=self.planner_var.get(),
                    transport=self.transport_var.get(),
                    ruler="royale_king",
                    matches_choice=self.matches_var.get(),
                    record_flight=self.record_var.get(),
                    collect_dataset=self.collect_var.get(),
                    auto_search=self.autosearch_var.get(),
                )
            except Exception as exc:
                self._append_log(f"[DASHBOARD] Configuration invalide : {exc}")
                return

            self._append_log(f"[DASHBOARD] Lancement : {' '.join(cmd)}")
            kwargs = {
                "cwd": PROJECT_ROOT,
                "stdout": subprocess.PIPE,
                "stderr": subprocess.STDOUT,
                "text": True,
                "bufsize": 1,
                "shell": False,
            }
            if os.name == "nt":
                kwargs["creationflags"] = getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0)
            try:
                self._proc = subprocess.Popen(cmd, **kwargs)
            except Exception as exc:
                self._append_log(f"[DASHBOARD] Impossible de lancer le bot : {exc}")
                self._proc = None
                return

            self._set_running_ui(True)

            def _done():
                self._proc = None
                self._set_running_ui(False)
                self._refresh_results()

            self._spawn_reader(self._proc, "Bot", on_done=_done)

        def _stop_bot(self):
            proc = self._proc
            if proc is None or proc.poll() is not None:
                return
            self._append_log("[DASHBOARD] Arrêt propre demandé (restauration résolution tablette)...")
            try:
                if os.name == "nt" and hasattr(signal, "CTRL_BREAK_EVENT"):
                    proc.send_signal(signal.CTRL_BREAK_EVENT)
                else:
                    proc.terminate()
            except Exception:
                proc.terminate()

            def _kill_if_stuck():
                if proc.poll() is None:
                    self._append_log("[DASHBOARD] Process encore actif après 8s -> kill forcé.")
                    proc.kill()

            self.after(8000, _kill_if_stuck)

        def _run_audit(self):
            try:
                cmd = build_audit_command(last_matches=5)
            except Exception as exc:
                self._append_log(f"[DASHBOARD] Erreur commande auto_audit : {exc}")
                return
            self._append_log("[AUTO-AUDIT] Analyse des 5 derniers matchs...")
            kwargs = {
                "cwd": PROJECT_ROOT,
                "stdout": subprocess.PIPE,
                "stderr": subprocess.STDOUT,
                "text": True,
                "bufsize": 1,
                "shell": False,
            }
            if os.name == "nt":
                kwargs["creationflags"] = getattr(subprocess, "CREATE_NO_WINDOW", 0)
            try:
                audit_proc = subprocess.Popen(cmd, **kwargs)
            except Exception as exc:
                self._append_log(f"[AUTO-AUDIT] Échec lancement : {exc}")
                return
            self._spawn_reader(audit_proc, "Auto-Audit")

        def _refresh_results(self):
            data = parse_matches_log(MATCHES_LOG_PATH, limit=15)
            avg_s = f"{data['avg_place']:.2f}" if data["avg_place"] is not None else "-"
            self.kpi_lbl.configure(
                text=(
                    f"Matchs: {data['total']}  |  Top 1: {data['top1']} ({data['top1_rate']*100:.0f}%)  |  "
                    f"Top 2: {data['top2']} ({data['top2_rate']*100:.0f}%)  |  Place moy.: {avg_s}"
                )
            )
            lines = [f"{'Date':<12} {'Place':<7} {'Round':<6} {'Durée':<7} {'2*/3*':<7} {'Modificateur'}"]
            lines.append("-" * 68)
            for r in data["rows"]:
                pl_s = f"#{r['place']}/4" if r["place"] in (1, 2, 3, 4) else "?"
                lines.append(
                    f"{r['ts']:<12} {pl_s:<7} {r['round']:<6} {r['dur']:<7} {r['stars']:<7} {r['mod']}"
                )
            if not data["rows"]:
                lines.append("Aucun match enregistré dans logs/matches.log.")
            self.results_text.configure(state="normal")
            self.results_text.delete("1.0", "end")
            self.results_text.insert("end", "\n".join(lines) + "\n")
            self.results_text.configure(state="disabled")

        def _open_logs_dir(self):
            target = FLIGHT_DIR_PATH if os.path.isdir(FLIGHT_DIR_PATH) else os.path.join(PROJECT_ROOT, "logs")
            os.makedirs(target, exist_ok=True)
            if os.name == "nt":
                os.startfile(target)  # type: ignore[attr-defined]
            elif sys.platform == "darwin":
                subprocess.Popen(["open", target], shell=False)
            else:
                subprocess.Popen(["xdg-open", target], shell=False)

        def _on_close(self):
            if self._proc is not None and self._proc.poll() is None:
                self._stop_bot()
                time.sleep(0.4)
            self.destroy()

    app = DashboardApp()
    app.mainloop()


if __name__ == "__main__":
    launch_gui()
