import { lazy, Suspense, useCallback, useEffect, useRef, useState } from "react";
import { motion, MotionConfig } from "motion/react";
import { getCurrentWindow } from "@tauri-apps/api/window";
import { LogicalSize } from "@tauri-apps/api/dpi";
import {
  isPermissionGranted,
  requestPermission,
  sendNotification,
} from "@tauri-apps/plugin-notification";
import {
  DEFAULT_CONFIG,
  MOCK_LOGS,
  apiAdbWifiConnect,
  apiAdbWifiPair,
  apiAddBugEntry,
  apiCaptureTestFrame,
  apiChangeDevPassword,
  apiCheckPrereqs,
  apiDismissDirtySession,
  apiExportLogs,
  apiExportSupportBundle,
  apiGetBotProgress,
  apiGetBotStatus,
  apiGetBugRegistry,
  apiGetDevAuthStatus,
  apiGetDirtySession,
  apiGetMatchHistory,
  apiLaunchClashRoyale,
  apiListDevices,
  apiLockDevMode,
  apiOpenLogsFolder,
  apiPauseBot,
  apiPickFolderDialog,
  apiReadConfig,
  apiRecoverDirtySession,
  apiResetTabletScreen,
  apiResumeBot,
  apiRunAutoAudit,
  apiSaveConfig,
  apiStartBot,
  apiStartCoachMode,
  apiStopBot,
  apiUpdateBugStatus,
  apiVerifyDevPassword,
  isTauriRuntime,
  subscribeBotEvents,
} from "./lib/tauri";
import { SPRING_SHEET } from "./lib/motion";
import { playCue } from "./lib/sound";
import { getStrings } from "./lib/i18n";
import { getRulerMeta } from "./lib/rulers";
import { matchRecordToCardInput, type VictoryCardInput } from "./lib/victoryCard";
import type {
  AppLanguage,
  AuditReport,
  BotConfig,
  BotProgressPayload,
  BotStatusPayload,
  BugRegistryPayload,
  BugStatus,
  BusyAction,
  DevAuthStatus,
  DeviceInfo,
  DirtySession,
  LogEntry,
  MatchRecord,
  NavTab,
  NewBugInput,
  ObservePayload,
  PlayerTab,
  PrereqItem,
  RulerId,
  ThemeMode,
} from "./lib/types";
import { Titlebar } from "./components/Titlebar";
import { Sidebar } from "./components/Sidebar";
import { DevAuthModal } from "./components/DevAuthModal";
import { OnboardingModal } from "./components/OnboardingModal";
import { FocusPillView } from "./components/FocusPillView";
import { CoachHudView } from "./components/CoachHudView";
import {
  SessionDigestModal,
  type SessionDigestSummary,
} from "./components/SessionDigestModal";
import { ToastBar, type ToastNotice } from "./components/ToastBar";
import { PlayerView } from "./views/PlayerView";
import { CombatLabView, type CombatLabSeed } from "./views/CombatLabView";
import { AutopsyView } from "./views/AutopsyView";
import { OverviewView } from "./views/OverviewView";
import { ConsoleView } from "./views/ConsoleView";
import { BugsView } from "./views/BugsView";
import { SettingsView } from "./views/SettingsView";

const HistoryView = lazy(() =>
  import("./views/HistoryView").then((m) => ({ default: m.HistoryView }))
);

const TAB_BY_KEY: Record<string, NavTab> = {
  "1": "overview",
  "2": "console",
  "3": "history",
  "4": "bugs",
  "5": "settings",
};

const THEME_ORDER: ThemeMode[] = ["dark", "light", "system"];
const LANG_ORDER: AppLanguage[] = ["fr", "en", "es"];

export function App() {
  const [tab, setTab] = useState<NavTab>("overview");
  const [playerTab, setPlayerTab] = useState<PlayerTab>("pilot");
  const [devMode, setDevMode] = useState<boolean>(false);
  const [authModalOpen, setAuthModalOpen] = useState<boolean>(false);
  const [onboardingOpen, setOnboardingOpen] = useState<boolean>(false);
  const [windowMode, setWindowMode] = useState<"normal" | "pill" | "coach">("normal");
  const [observeData, setObserveData] = useState<ObservePayload | null>(null);
  const [labSeed, setLabSeed] = useState<CombatLabSeed | null>(null);
  const [digestModal, setDigestModal] = useState<SessionDigestSummary | null>(null);
  const sessionMatchesRef = useRef<MatchRecord[]>([]);
  const [authStatus, setAuthStatus] = useState<DevAuthStatus | null>(null);
  const [status, setStatus] = useState<BotStatusPayload>({
    state: "stopped",
    pid: null,
    started_at_ms: null,
    message: "Initialisation...",
  });
  const [progress, setProgress] = useState<BotProgressPayload | null>(null);
  const [config, setConfig] = useState<BotConfig>(DEFAULT_CONFIG);
  const [prereqs, setPrereqs] = useState<PrereqItem[]>([]);
  const [devices, setDevices] = useState<DeviceInfo[]>([]);
  const [dirtySession, setDirtySession] = useState<DirtySession | null>(null);
  const [history, setHistory] = useState<MatchRecord[]>([]);
  const [bugRegistry, setBugRegistry] = useState<BugRegistryPayload>({
    updated_at: "",
    bugs: [],
    sessions: [],
  });
  const [logs, setLogs] = useState<LogEntry[]>(() => (isTauriRuntime() ? [] : MOCK_LOGS));
  const [auditReport, setAuditReport] = useState<AuditReport | null>(null);
  const [busyAction, setBusyAction] = useState<BusyAction>(null);
  const [errorBanner, setErrorBanner] = useState<string | null>(null);
  const [toasts, setToasts] = useState<ToastNotice[]>([]);

  const t = getStrings(config.language);

  // Apply Dark / Light / System Windows theme live
  useEffect(() => {
    const root = document.documentElement;
    const mq = window.matchMedia("(prefers-color-scheme: dark)");
    const apply = () => {
      const effectiveDark =
        config.theme === "dark" || (config.theme === "system" && mq.matches);
      root.classList.toggle("dark", effectiveDark);
      root.classList.toggle("light", !effectiveDark);
    };
    apply();
    mq.addEventListener("change", apply);
    return () => mq.removeEventListener("change", apply);
  }, [config.theme]);

  useEffect(() => {
    document.documentElement.lang = config.language;
  }, [config.language]);

  const showToast = useCallback(
    (kind: ToastNotice["kind"], text: string, action?: ToastNotice["action"]) => {
      const id = Date.now() + Math.floor(Math.random() * 1000);
      setToasts((prev) => [...prev.slice(-2), { id, kind, text, action }]);
      window.setTimeout(() => {
        setToasts((cur) => cur.filter((item) => item.id !== id));
      }, action ? 5500 : 4200);
    },
    []
  );

  const dismissToast = useCallback((id: number) => {
    setToasts((cur) => cur.filter((item) => item.id !== id));
  }, []);

  const notifyWindows = useCallback(async (title: string, body: string) => {
    if (!isTauriRuntime()) return;
    try {
      let granted = await isPermissionGranted();
      if (!granted) {
        const perm = await requestPermission();
        granted = perm === "granted";
      }
      if (granted) {
        sendNotification({ title, body });
      }
    } catch {
      // Ignore notification errors in headless/restricted environments
    }
  }, []);

  const refreshPrereqs = useCallback(async () => {
    try {
      const [pr, devs] = await Promise.all([apiCheckPrereqs(), apiListDevices()]);
      setPrereqs(pr);
      setDevices(devs);
    } catch (e) {
      setErrorBanner(String(e));
    }
  }, []);

  const refreshHistory = useCallback(async () => {
    try {
      setHistory(await apiGetMatchHistory(200));
    } catch {
      // Keep current history
    }
  }, []);

  const refreshBugRegistry = useCallback(async () => {
    try {
      setBugRegistry(await apiGetBugRegistry());
    } catch {
      // Keep current registry
    }
  }, []);

  const refreshAuthStatus = useCallback(async () => {
    try {
      setAuthStatus(await apiGetDevAuthStatus());
    } catch {
      // Ignore
    }
  }, []);

  useEffect(() => {
    let active = true;
    (async () => {
      const [st, prog, cfg, pr, devs, hist, bugs, auth, dirty] = await Promise.all([
        apiGetBotStatus(),
        apiGetBotProgress(),
        apiReadConfig(),
        apiCheckPrereqs(),
        apiListDevices(),
        apiGetMatchHistory(200),
        apiGetBugRegistry(),
        apiGetDevAuthStatus(),
        apiGetDirtySession(),
      ]);
      if (!active) return;
      setStatus(st);
      if (prog && (st.state === "running" || st.state === "paused")) {
        setProgress(prog);
      }
      setConfig(cfg);
      setPrereqs(pr);
      setDevices(devs);
      setHistory(hist);
      setBugRegistry(bugs);
      setAuthStatus(auth);
      setDirtySession(dirty);
      setDevMode(Boolean(auth.unlocked));
    })();
    return () => {
      active = false;
    };
  }, []);

  const persistPatch = useCallback(
    (patch: Partial<BotConfig>) => {
      setConfig((prev) => {
        const next = { ...prev, ...patch, dev_mode: false };
        apiSaveConfig(next).catch(() => {});
        return next;
      });
    },
    []
  );

  const handleToggleDevMode = useCallback(() => {
    if (devMode) {
      setDevMode(false);
      apiLockDevMode()
        .then(refreshAuthStatus)
        .catch(() => {});
      showToast("info", "Mode Développeur verrouillé.");
    } else {
      setAuthModalOpen(true);
    }
  }, [devMode, refreshAuthStatus, showToast]);

  // Global keyboard shortcuts inside window: Ctrl+Shift+D + Ctrl+1..5
  useEffect(() => {
    const onKeyDown = (e: KeyboardEvent) => {
      if (e.ctrlKey && e.shiftKey && e.key.toLowerCase() === "d") {
        e.preventDefault();
        handleToggleDevMode();
        return;
      }
      if (devMode && e.ctrlKey && !e.shiftKey && !e.altKey && TAB_BY_KEY[e.key]) {
        e.preventDefault();
        setTab(TAB_BY_KEY[e.key]);
      }
    };
    window.addEventListener("keydown", onKeyDown);
    return () => window.removeEventListener("keydown", onKeyDown);
  }, [devMode, handleToggleDevMode]);

  useEffect(() => {
    let cleanup: (() => void) | undefined;
    subscribeBotEvents({
      onStatus: (s) => {
        setStatus(s);
        if (s.state === "stopped") {
          setProgress(null);
          refreshHistory();
          if (s.message.includes("terminée proprement")) {
            playCue("complete");
            const sess = sessionMatchesRef.current;
            if (sess.length > 0) {
              const completed = sess.filter((m) => m.place >= 1 && m.place <= 4);
              const tMap: Record<number, number> = { 1: 30, 2: 15, 3: -10, 4: -25 };
              const trophiesDelta = completed.reduce((acc, m) => acc + (tMap[m.place] ?? 0), 0);
              const top2Count = completed.filter((m) => m.place <= 2).length;
              const best =
                completed.slice().sort((a, b) => a.place - b.place)[0] ?? sess[0];
              setDigestModal({
                title: "Session terminée proprement",
                subtitle: `${completed.length} partie(s) complétée(s) · meilleur résultat #${best.place}`,
                matchesPlayed: completed.length,
                top2Count,
                trophiesDelta,
                screenRestored: true,
                card: matchRecordToCardInput(best, getRulerMeta(config.ruler).name),
              });
              sessionMatchesRef.current = [];
            } else {
              showToast("ok", "Session terminée proprement — résolution restaurée.");
            }
          }
        }
      },
      onProgress: (p) => {
        setProgress(p);
      },
      onObserve: (obs) => {
        setObserveData(obs);
      },
      onLog: (entry) => {
        setLogs((prev) => {
          const next = [...prev, entry];
          return next.length > 3000 ? next.slice(-2400) : next;
        });
      },
      onMatch: (rec) => {
        sessionMatchesRef.current = [rec, ...sessionMatchesRef.current];
        setHistory((prev) => [rec, ...prev].slice(0, 200));
      },
      onError: (msg) => {
        setErrorBanner(msg);
        playCue("error");
        if (config.notify_on_error) {
          notifyWindows("Merge Tactics Control — Erreur", msg);
        }
      },
      onBugsUpdated: (reg) => {
        setBugRegistry(reg);
      },
      onPrereqsUpdated: (items) => {
        setPrereqs(items);
      },
      onDevicesUpdated: (devs) => {
        setDevices(devs);
      },
    }).then((un) => {
      cleanup = un;
    });
    return () => {
      if (cleanup) cleanup();
    };
  }, [config.notify_on_error, notifyWindows, refreshHistory, showToast]);

  // Window mode switching: Normal (1180x740) <-> Focus Pill (430x62) <-> Coach HUD (360x470)
  const handleEnterFocusPill = async () => {
    setWindowMode("pill");
    if (!isTauriRuntime()) return;
    try {
      const win = getCurrentWindow();
      await win.setMinSize(new LogicalSize(360, 56));
      await win.setSize(new LogicalSize(430, 62));
      await win.setResizable(false);
      await win.setAlwaysOnTop(true);
    } catch {
      // Non-fatal in preview/restricted WM
    }
  };

  const handleEnterCoachHud = async () => {
    setWindowMode("coach");
    if (!isTauriRuntime()) return;
    try {
      const win = getCurrentWindow();
      await win.setMinSize(new LogicalSize(320, 420));
      await win.setSize(new LogicalSize(360, 470));
      await win.setResizable(true);
      await win.setAlwaysOnTop(true);
    } catch {
      // Non-fatal
    }
  };

  const handleExitCompactMode = async () => {
    setWindowMode("normal");
    if (!isTauriRuntime()) return;
    try {
      const win = getCurrentWindow();
      await win.setAlwaysOnTop(false);
      await win.setResizable(true);
      await win.setMinSize(new LogicalSize(960, 620));
      await win.setSize(new LogicalSize(1180, 740));
    } catch {
      // Non-fatal
    }
  };

  const handleStart = async () => {
    setBusyAction("start");
    setErrorBanner(null);
    sessionMatchesRef.current = [];
    try {
      const st = await apiStartBot(config);
      setStatus(st);
      setProgress({
        match_current: 1,
        match_total: config.overnight_mode ? 0 : config.default_matches,
        round: 0,
        phase: "starting",
        hp: null,
      });
    } catch (e) {
      setErrorBanner(String(e));
      playCue("error");
    } finally {
      setBusyAction(null);
    }
  };

  const handleStartCoach = async () => {
    setBusyAction("start");
    setErrorBanner(null);
    try {
      const st = await apiStartCoachMode(config);
      setStatus(st);
      await handleEnterCoachHud();
      showToast("ok", "AI Live Coach 0-clic démarré (résolution native préservée).");
    } catch (e) {
      setErrorBanner(String(e));
      playCue("error");
    } finally {
      setBusyAction(null);
    }
  };

  const handleShareVictoryCard = useCallback((card: VictoryCardInput) => {
    setDigestModal({
      title: "Carte Victoire PNG HD",
      subtitle: "Format 1200×630 prêt pour Discord, X ou TikTok (généré 100 % localement)",
      matchesPlayed: 0,
      top2Count: 0,
      trophiesDelta: 0,
      screenRestored: false,
      card,
    });
  }, []);

  const handleSendToLab = useCallback(
    (seed: CombatLabSeed) => {
      setLabSeed(seed);
      setDevMode(false);
      setPlayerTab("lab");
      if (seed.label) {
        showToast("ok", `Scénario importé : ${seed.label}`);
      }
    },
    [showToast]
  );

  const handleStop = async () => {
    setBusyAction("stop");
    try {
      const st = await apiStopBot();
      setStatus(st);
      setProgress(null);
      await refreshHistory();
      showToast("info", st.message);
    } catch (e) {
      setErrorBanner(String(e));
    } finally {
      setBusyAction(null);
    }
  };

  const handlePause = async () => {
    setBusyAction("pause");
    try {
      setStatus(await apiPauseBot());
      showToast("info", "Bot mis en pause.");
    } finally {
      setBusyAction(null);
    }
  };

  const handleResume = async () => {
    setBusyAction("resume");
    try {
      setStatus(await apiResumeBot());
      showToast("ok", "Bot relancé.");
    } finally {
      setBusyAction(null);
    }
  };

  const handleResetScreen = async () => {
    setBusyAction("reset");
    try {
      const msg = await apiResetTabletScreen();
      setDirtySession(null);
      playCue("commit");
      showToast("ok", msg);
    } catch (e) {
      showToast("error", String(e));
    } finally {
      setBusyAction(null);
    }
  };

  const handleRecoverDirty = async () => {
    setBusyAction("reset");
    try {
      const msg = await apiRecoverDirtySession();
      setDirtySession(null);
      playCue("commit");
      showToast("ok", msg);
    } catch (e) {
      setDirtySession(null);
      showToast("error", String(e));
    } finally {
      setBusyAction(null);
    }
  };

  const handleDismissDirty = async () => {
    setDirtySession(null);
    await apiDismissDirtySession().catch(() => {});
  };

  const handleSelectDevice = async (serial: string | null) => {
    const next = { ...config, adb_serial: serial };
    setConfig(next);
    try {
      await apiSaveConfig(next);
      await refreshPrereqs();
      showToast(
        "info",
        serial ? `Appareil sélectionné : ${serial}` : "Sélection d'appareil automatique."
      );
    } catch (e) {
      showToast("error", String(e));
    }
  };

  const handlePickFolder = async (currentPath?: string): Promise<string | null> => {
    try {
      return await apiPickFolderDialog(currentPath ?? config.bot_root);
    } catch (e) {
      showToast("error", `Sélecteur de dossier indisponible : ${String(e)}`);
      return null;
    }
  };

  const handleExportSupport = async () => {
    setBusyAction("support");
    try {
      const res = await apiExportSupportBundle();
      try {
        await navigator.clipboard.writeText(res.summary_text);
      } catch {
        // Clipboard optional
      }
      playCue("commit");
      showToast("ok", "Diagnostic anonymisé exporté et résumé copié dans le presse-papiers.");
    } catch (e) {
      showToast("error", String(e));
    } finally {
      setBusyAction(null);
    }
  };

  const handleRunAudit = async () => {
    setBusyAction("audit");
    setErrorBanner(null);
    try {
      const rep = await apiRunAutoAudit(5);
      setAuditReport(rep);
      await refreshBugRegistry();
      playCue("complete");
      showToast("ok", "Auto-Audit terminé et synchronisé avec Historique Bugs.");
    } catch (e) {
      setErrorBanner(String(e));
      playCue("error");
    } finally {
      setBusyAction(null);
    }
  };

  const handleSaveConfig = async (next: BotConfig) => {
    const sanitized = { ...next, dev_mode: false };
    const path = await apiSaveConfig(sanitized);
    setConfig(sanitized);
    await refreshPrereqs();
    return path;
  };

  const handleUpdateBotRoot = async (nextRoot: string) => {
    try {
      await handleSaveConfig({ ...config, bot_root: nextRoot });
      await refreshBugRegistry();
      await refreshHistory();
      showToast("ok", "Dossier du bot mis à jour.");
    } catch (e) {
      showToast("error", String(e));
    }
  };

  const handlePlayerMatchesChange = (n: number) => {
    const clamped = Math.max(0, Math.min(999, Math.trunc(n)));
    persistPatch({ default_matches: clamped, overnight_mode: false });
  };

  const handleRulerChange = async (ruler: RulerId) => {
    persistPatch({ ruler });
  };

  const handleCycleTheme = () => {
    const next = THEME_ORDER[(THEME_ORDER.indexOf(config.theme) + 1) % THEME_ORDER.length];
    persistPatch({ theme: next });
  };

  const handleCycleLanguage = () => {
    const next = LANG_ORDER[(LANG_ORDER.indexOf(config.language) + 1) % LANG_ORDER.length];
    persistPatch({ language: next });
  };

  const handleChangeDevPassword = async (curPw: string, newPw: string) => {
    const msg = await apiChangeDevPassword(curPw, newPw);
    await refreshAuthStatus();
    showToast("ok", "Mot de passe Mode Développeur mis à jour.");
    return msg;
  };

  const handleUpdateBugStatus = async (bugId: string, nextStatus: BugStatus) => {
    const updated = await apiUpdateBugStatus(bugId, nextStatus);
    setBugRegistry(updated);
  };

  const handleAddBug = async (input: NewBugInput) => {
    const updated = await apiAddBugEntry(input);
    setBugRegistry(updated);
  };

  const errorCount = logs.filter((l) => l.level === "ERROR").length;
  const openBugCount = bugRegistry.bugs.filter((b) => b.status === "open").length;
  const toTestBugCount = bugRegistry.bugs.filter((b) => b.status === "to_test").length;
  const deviceReady = Boolean(prereqs.find((p) => p.id === "adb")?.ok);
  const modalActive = authModalOpen || onboardingOpen || digestModal !== null;

  if (windowMode === "pill") {
    return (
      <MotionConfig reducedMotion="user">
        <FocusPillView
          status={status}
          progress={progress}
          busyAction={busyAction}
          t={t}
          onStart={handleStart}
          onPause={handlePause}
          onResume={handleResume}
          onStop={handleStop}
          onExpand={handleExitCompactMode}
        />
      </MotionConfig>
    );
  }

  if (windowMode === "coach") {
    return (
      <MotionConfig reducedMotion="user">
        <CoachHudView
          status={status}
          observe={observeData}
          busyAction={busyAction}
          onStop={handleStop}
          onExpand={handleExitCompactMode}
        />
      </MotionConfig>
    );
  }

  return (
    <MotionConfig reducedMotion="user">
      <div
        className={`app-canvas-bg relative flex h-screen flex-col overflow-hidden text-ink ${
          config.high_contrast ? "high-contrast" : ""
        }`}
      >
        <motion.div
          animate={{
            scale: modalActive ? 0.985 : 1,
            opacity: modalActive ? 0.72 : 1,
          }}
          transition={SPRING_SHEET}
          className="flex h-full flex-col overflow-hidden origin-center"
        >
          <Titlebar
            devMode={devMode}
            playerTab={playerTab}
            botState={status.state}
            startedAtMs={status.started_at_ms}
            progress={progress}
            theme={config.theme}
            language={config.language}
            t={t}
            onSelectPlayerTab={setPlayerTab}
            onToggleDevMode={handleToggleDevMode}
            onCycleTheme={handleCycleTheme}
            onCycleLanguage={handleCycleLanguage}
            onEnterFocusPill={handleEnterFocusPill}
            onEnterCoachHud={handleEnterCoachHud}
          />

          {!devMode ? (
            <main className="scroll-edge-top flex-1 overflow-y-auto px-6 py-3.5">
              {playerTab === "pilot" && (
                <PlayerView
                  status={status}
                  progress={progress}
                  config={config}
                  prereqs={prereqs}
                  devices={devices}
                  dirtySession={dirtySession}
                  history={history}
                  busyAction={busyAction}
                  errorBanner={errorBanner}
                  t={t}
                  onMatchesChange={handlePlayerMatchesChange}
                  onRulerChange={handleRulerChange}
                  onToggleOvernight={(v) => persistPatch({ overnight_mode: v })}
                  onUpdateBotRoot={handleUpdateBotRoot}
                  onPickFolder={handlePickFolder}
                  onSelectDevice={handleSelectDevice}
                  onRecoverDirty={handleRecoverDirty}
                  onDismissDirty={handleDismissDirty}
                  onOpenOnboarding={() => setOnboardingOpen(true)}
                  onExportSupport={handleExportSupport}
                  onStart={handleStart}
                  onStartCoach={handleStartCoach}
                  onShareMatch={(m) =>
                    handleShareVictoryCard(
                      matchRecordToCardInput(m, getRulerMeta(config.ruler).name)
                    )
                  }
                  onPause={handlePause}
                  onResume={handleResume}
                  onStop={handleStop}
                  onRefreshPrereqs={refreshPrereqs}
                  onResetScreen={handleResetScreen}
                  onOpenDevMode={handleToggleDevMode}
                />
              )}
              {playerTab === "lab" && (
                <CombatLabView
                  language={config.language}
                  externalSeed={labSeed}
                  onConsumeExternalSeed={() => setLabSeed(null)}
                  onNotify={showToast}
                />
              )}
              {playerTab === "autopsy" && (
                <AutopsyView
                  language={config.language}
                  onSendToLab={handleSendToLab}
                  onShareCard={handleShareVictoryCard}
                  onNotify={showToast}
                />
              )}
            </main>
          ) : (
            <div className="flex flex-1 overflow-hidden">
              <Sidebar
                active={tab}
                onSelect={setTab}
                botState={status.state}
                progress={progress}
                busyAction={busyAction}
                errorCount={errorCount}
                openBugCount={openBugCount}
                toTestBugCount={toTestBugCount}
                deviceReady={deviceReady}
                t={t}
                onPause={handlePause}
                onResume={handleResume}
                onStop={handleStop}
                onResetScreen={handleResetScreen}
                onOpenLogs={() => apiOpenLogsFolder().catch(() => {})}
              />
              <main className="scroll-edge-top flex-1 overflow-y-auto p-5">
                {tab === "overview" && (
                  <OverviewView
                    status={status}
                    progress={progress}
                    config={config}
                    prereqs={prereqs}
                    history={history}
                    logs={logs}
                    busyAction={busyAction}
                    errorBanner={errorBanner}
                    auditReport={auditReport}
                    onMatchesChange={handlePlayerMatchesChange}
                    onStart={handleStart}
                    onPause={handlePause}
                    onResume={handleResume}
                    onStop={handleStop}
                    onRefreshPrereqs={refreshPrereqs}
                    onResetScreen={handleResetScreen}
                    onRunAudit={handleRunAudit}
                    onNavigate={setTab}
                  />
                )}
                {tab === "console" && (
                  <ConsoleView
                    logs={logs}
                    onClear={() => setLogs([])}
                    onRestoreLogs={(snap) => setLogs(snap)}
                    onExport={apiExportLogs}
                    onNotify={showToast}
                  />
                )}
                {tab === "history" && (
                  <Suspense
                    fallback={
                      <div className="p-8 text-center text-xs text-inkMuted">
                        Chargement des graphiques...
                      </div>
                    }
                  >
                    <HistoryView history={history} onRefresh={refreshHistory} />
                  </Suspense>
                )}
                {tab === "bugs" && (
                  <BugsView
                    registry={bugRegistry}
                    onRefresh={refreshBugRegistry}
                    onUpdateStatus={handleUpdateBugStatus}
                    onAddBug={handleAddBug}
                    onNotify={showToast}
                  />
                )}
                {tab === "settings" && (
                  <SettingsView
                    config={config}
                    devices={devices}
                    authStatus={authStatus}
                    onPickFolder={handlePickFolder}
                    onSave={handleSaveConfig}
                    onChangePassword={handleChangeDevPassword}
                    onNotify={showToast}
                  />
                )}
              </main>
            </div>
          )}
        </motion.div>

        <OnboardingModal
          open={onboardingOpen}
          config={config}
          devices={devices}
          onClose={() => setOnboardingOpen(false)}
          onRefreshDevices={refreshPrereqs}
          onSelectDevice={handleSelectDevice}
          onWifiConnect={apiAdbWifiConnect}
          onWifiPair={apiAdbWifiPair}
          onLaunchGame={apiLaunchClashRoyale}
          onCaptureFrame={apiCaptureTestFrame}
          onSelectRuler={handleRulerChange}
          onFinishOnboarding={() => {
            persistPatch({ onboarding_done: true });
            setOnboardingOpen(false);
            showToast("ok", "Configuration appareil enregistrée.");
          }}
        />

        <DevAuthModal
          open={authModalOpen}
          onClose={() => setAuthModalOpen(false)}
          onVerify={apiVerifyDevPassword}
          onSuccess={() => {
            setAuthModalOpen(false);
            setDevMode(true);
            refreshAuthStatus();
            playCue("commit");
            showToast("ok", "Mode Développeur déverrouillé.");
          }}
        />

        <SessionDigestModal
          digest={digestModal}
          onClose={() => setDigestModal(null)}
          onRelaunch={
            digestModal && digestModal.matchesPlayed > 0 ? handleStart : undefined
          }
        />

        <ToastBar toasts={toasts} onDismiss={dismissToast} />
      </div>
    </MotionConfig>
  );
}

export default App;
