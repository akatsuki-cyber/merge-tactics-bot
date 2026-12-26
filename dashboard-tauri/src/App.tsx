import { lazy, Suspense, useCallback, useEffect, useState } from "react";
import { motion, MotionConfig } from "motion/react";
import {
  isPermissionGranted,
  requestPermission,
  sendNotification,
} from "@tauri-apps/plugin-notification";
import {
  DEFAULT_CONFIG,
  MOCK_LOGS,
  apiAddBugEntry,
  apiChangeDevPassword,
  apiCheckPrereqs,
  apiExportLogs,
  apiGetBotProgress,
  apiGetBotStatus,
  apiGetBugRegistry,
  apiGetDevAuthStatus,
  apiGetMatchHistory,
  apiLockDevMode,
  apiOpenLogsFolder,
  apiPauseBot,
  apiReadConfig,
  apiResetTabletScreen,
  apiResumeBot,
  apiRunAutoAudit,
  apiSaveConfig,
  apiStartBot,
  apiStopBot,
  apiUpdateBugStatus,
  apiVerifyDevPassword,
  isTauriRuntime,
  subscribeBotEvents,
} from "./lib/tauri";
import { SPRING_SHEET } from "./lib/motion";
import { playCue } from "./lib/sound";
import type {
  AuditReport,
  BotConfig,
  BotProgressPayload,
  BotStatusPayload,
  BugRegistryPayload,
  BugStatus,
  BusyAction,
  DevAuthStatus,
  LogEntry,
  MatchRecord,
  NavTab,
  NewBugInput,
  PrereqItem,
} from "./lib/types";
import { Titlebar } from "./components/Titlebar";
import { Sidebar } from "./components/Sidebar";
import { DevAuthModal } from "./components/DevAuthModal";
import { ToastBar, type ToastNotice } from "./components/ToastBar";
import { PlayerView } from "./views/PlayerView";
import { OverviewView } from "./views/OverviewView";
import { ConsoleView } from "./views/ConsoleView";
import { LabView } from "./views/LabView";
import { BugsView } from "./views/BugsView";
import { SettingsView } from "./views/SettingsView";

const HistoryView = lazy(() =>
  import("./views/HistoryView").then((m) => ({ default: m.HistoryView }))
);

const TAB_BY_KEY: Record<string, NavTab> = {
  "1": "overview",
  "2": "console",
  "3": "history",
  "4": "lab",
  "5": "bugs",
  "6": "settings",
};

export function App() {
  const [tab, setTab] = useState<NavTab>("overview");
  const [playerLabOpen, setPlayerLabOpen] = useState<boolean>(false);
  // Always start in public Player Mode; Developer Mode requires password unlock per session
  const [devMode, setDevMode] = useState<boolean>(false);
  const [authModalOpen, setAuthModalOpen] = useState<boolean>(false);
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

  const showToast = useCallback(
    (kind: ToastNotice["kind"], text: string, action?: ToastNotice["action"]) => {
      const id = Date.now() + Math.floor(Math.random() * 1000);
      setToasts((prev) => [...prev.slice(-2), { id, kind, text, action }]);
      window.setTimeout(() => {
        setToasts((cur) => cur.filter((t) => t.id !== id));
      }, action ? 5500 : 4200);
    },
    []
  );

  const dismissToast = useCallback((id: number) => {
    setToasts((cur) => cur.filter((t) => t.id !== id));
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
      setPrereqs(await apiCheckPrereqs());
    } catch (e) {
      setErrorBanner(String(e));
    }
  }, []);

  const refreshHistory = useCallback(async () => {
    try {
      setHistory(await apiGetMatchHistory(30));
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
      const [st, prog, cfg, pr, hist, bugs, auth] = await Promise.all([
        apiGetBotStatus(),
        apiGetBotProgress(),
        apiReadConfig(),
        apiCheckPrereqs(),
        apiGetMatchHistory(30),
        apiGetBugRegistry(),
        apiGetDevAuthStatus(),
      ]);
      if (!active) return;
      setStatus(st);
      if (prog && (st.state === "running" || st.state === "paused")) {
        setProgress(prog);
      }
      setConfig(cfg);
      setPrereqs(pr);
      setHistory(hist);
      setBugRegistry(bugs);
      setAuthStatus(auth);
      setDevMode(Boolean(auth.unlocked));
    })();
    return () => {
      active = false;
    };
  }, []);

  // Silent background USB/ADB auto-detection every 5s while idle in the desktop app
  useEffect(() => {
    if (!isTauriRuntime()) return;
    if (status.state === "running" || status.state === "paused") return;
    const id = window.setInterval(() => {
      apiCheckPrereqs()
        .then(setPrereqs)
        .catch(() => {});
    }, 5000);
    return () => window.clearInterval(id);
  }, [status.state]);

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

  // Global keyboard shortcuts: Ctrl+Shift+D (Dev Mode) + Ctrl+1..5 (Dev tabs)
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
            showToast("ok", "Session terminée proprement — résolution restaurée.");
          }
        }
      },
      onProgress: (p) => {
        setProgress(p);
      },
      onLog: (entry) => {
        setLogs((prev) => {
          const next = [...prev, entry];
          return next.length > 3000 ? next.slice(-2400) : next;
        });
      },
      onMatch: (rec) => {
        setHistory((prev) => [rec, ...prev].slice(0, 50));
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
    }).then((un) => {
      cleanup = un;
    });
    return () => {
      if (cleanup) cleanup();
    };
  }, [config.notify_on_error, notifyWindows, refreshHistory, showToast]);

  const handleStart = async () => {
    setBusyAction("start");
    setErrorBanner(null);
    try {
      const st = await apiStartBot(config);
      setStatus(st);
      setProgress({
        match_current: 1,
        match_total: config.default_matches,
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
      playCue("commit");
      showToast("ok", msg);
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
    const next = { ...config, default_matches: clamped };
    setConfig(next);
    apiSaveConfig(next).catch(() => {});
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

  return (
    <MotionConfig reducedMotion="user">
      <div
        className={`app-canvas-bg relative flex h-screen flex-col overflow-hidden text-ink ${
          config.high_contrast ? "high-contrast" : ""
        }`}
      >
        {/* Background depth layer: subtly pushes back when modal opens (§12 Apple Design) */}
        <motion.div
          animate={{
            scale: authModalOpen ? 0.985 : 1,
            opacity: authModalOpen ? 0.72 : 1,
          }}
          transition={SPRING_SHEET}
          className="flex h-full flex-col overflow-hidden origin-center"
        >
          <Titlebar
            devMode={devMode}
            botState={status.state}
            startedAtMs={status.started_at_ms}
            progress={progress}
            onToggleDevMode={handleToggleDevMode}
          />

          {!devMode ? (
            <main className="scroll-edge-top flex-1 overflow-y-auto px-6 py-3.5">
              {playerLabOpen ? (
                <LabView onBack={() => setPlayerLabOpen(false)} />
              ) : (
                <PlayerView
                  status={status}
                  progress={progress}
                  config={config}
                  prereqs={prereqs}
                  history={history}
                  busyAction={busyAction}
                  errorBanner={errorBanner}
                  onMatchesChange={handlePlayerMatchesChange}
                  onUpdateBotRoot={handleUpdateBotRoot}
                  onStart={handleStart}
                  onPause={handlePause}
                  onResume={handleResume}
                  onStop={handleStop}
                  onRefreshPrereqs={refreshPrereqs}
                  onResetScreen={handleResetScreen}
                  onOpenDevMode={handleToggleDevMode}
                  onOpenLab={() => setPlayerLabOpen(true)}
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
                {tab === "lab" && <LabView />}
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
                    authStatus={authStatus}
                    onSave={handleSaveConfig}
                    onChangePassword={handleChangeDevPassword}
                    onNotify={showToast}
                  />
                )}
              </main>
            </div>
          )}
        </motion.div>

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

        <ToastBar toasts={toasts} onDismiss={dismissToast} />
      </div>
    </MotionConfig>
  );
}

export default App;
