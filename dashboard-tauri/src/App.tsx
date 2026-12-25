import { lazy, Suspense, useCallback, useEffect, useState } from "react";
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
import type {
  AuditReport,
  BotConfig,
  BotProgressPayload,
  BotStatusPayload,
  BugRegistryPayload,
  BugStatus,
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
import { BugsView } from "./views/BugsView";
import { SettingsView } from "./views/SettingsView";

const HistoryView = lazy(() =>
  import("./views/HistoryView").then((m) => ({ default: m.HistoryView }))
);

export function App() {
  const [tab, setTab] = useState<NavTab>("overview");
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
  const [busy, setBusy] = useState(false);
  const [errorBanner, setErrorBanner] = useState<string | null>(null);
  const [toast, setToast] = useState<ToastNotice | null>(null);

  const showToast = useCallback((kind: ToastNotice["kind"], text: string) => {
    const id = Date.now();
    setToast({ id, kind, text });
    window.setTimeout(() => {
      setToast((cur) => (cur?.id === id ? null : cur));
    }, 4200);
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
      const [st, cfg, pr, hist, bugs, auth] = await Promise.all([
        apiGetBotStatus(),
        apiReadConfig(),
        apiCheckPrereqs(),
        apiGetMatchHistory(30),
        apiGetBugRegistry(),
        apiGetDevAuthStatus(),
      ]);
      if (!active) return;
      setStatus(st);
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
    } else {
      setAuthModalOpen(true);
    }
  }, [devMode, refreshAuthStatus]);

  // Global keyboard command: Ctrl+Shift+D opens Dev Auth modal or locks Dev Mode
  useEffect(() => {
    const onKeyDown = (e: KeyboardEvent) => {
      if (e.ctrlKey && e.shiftKey && e.key.toLowerCase() === "d") {
        e.preventDefault();
        handleToggleDevMode();
      }
    };
    window.addEventListener("keydown", onKeyDown);
    return () => window.removeEventListener("keydown", onKeyDown);
  }, [handleToggleDevMode]);

  useEffect(() => {
    let cleanup: (() => void) | undefined;
    subscribeBotEvents({
      onStatus: (s) => {
        setStatus(s);
        if (s.state === "stopped") {
          setProgress(null);
          refreshHistory();
          if (s.message.includes("terminée proprement")) {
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
    setBusy(true);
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
    } finally {
      setBusy(false);
    }
  };

  const handleStop = async () => {
    setBusy(true);
    try {
      const st = await apiStopBot();
      setStatus(st);
      setProgress(null);
      await refreshHistory();
      showToast("info", st.message);
    } catch (e) {
      setErrorBanner(String(e));
    } finally {
      setBusy(false);
    }
  };

  const handlePause = async () => {
    setBusy(true);
    try {
      setStatus(await apiPauseBot());
      showToast("info", "Bot mis en pause.");
    } finally {
      setBusy(false);
    }
  };

  const handleResume = async () => {
    setBusy(true);
    try {
      setStatus(await apiResumeBot());
      showToast("ok", "Bot relancé.");
    } finally {
      setBusy(false);
    }
  };

  const handleResetScreen = async () => {
    setBusy(true);
    try {
      const msg = await apiResetTabletScreen();
      showToast("ok", msg);
    } catch (e) {
      showToast("error", String(e));
    } finally {
      setBusy(false);
    }
  };

  const handleRunAudit = async () => {
    setBusy(true);
    setErrorBanner(null);
    try {
      const rep = await apiRunAutoAudit(5);
      setAuditReport(rep);
      await refreshBugRegistry();
      showToast("ok", "Auto-Audit terminé et synchronisé avec Historique Bugs.");
    } catch (e) {
      setErrorBanner(String(e));
    } finally {
      setBusy(false);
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

  return (
    <div className={`flex h-screen flex-col bg-canvas text-ink ${config.high_contrast ? "high-contrast" : ""}`}>
      <Titlebar devMode={devMode} onToggleDevMode={handleToggleDevMode} />

      <DevAuthModal
        open={authModalOpen}
        onClose={() => setAuthModalOpen(false)}
        onVerify={apiVerifyDevPassword}
        onSuccess={() => {
          setAuthModalOpen(false);
          setDevMode(true);
          refreshAuthStatus();
          showToast("ok", "Mode Développeur déverrouillé.");
        }}
      />

      <ToastBar toast={toast} onDismiss={() => setToast(null)} />

      {!devMode ? (
        <main className="flex-1 overflow-y-auto p-6">
          <PlayerView
            status={status}
            progress={progress}
            config={config}
            prereqs={prereqs}
            history={history}
            busy={busy}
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
          />
        </main>
      ) : (
        <div className="flex flex-1 overflow-hidden">
          <Sidebar
            active={tab}
            onSelect={setTab}
            botState={status.state}
            errorCount={errorCount}
            openBugCount={openBugCount}
            toTestBugCount={toTestBugCount}
            onOpenLogs={() => apiOpenLogsFolder().catch(() => {})}
          />
          <main className="flex-1 overflow-y-auto p-5">
            {tab === "overview" && (
              <OverviewView
                status={status}
                config={config}
                prereqs={prereqs}
                history={history}
                logs={logs}
                busy={busy}
                errorBanner={errorBanner}
                auditReport={auditReport}
                onStart={handleStart}
                onPause={handlePause}
                onResume={handleResume}
                onStop={handleStop}
                onRefreshPrereqs={refreshPrereqs}
                onRunAudit={handleRunAudit}
              />
            )}
            {tab === "console" && (
              <ConsoleView logs={logs} onClear={() => setLogs([])} onExport={apiExportLogs} />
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
              />
            )}
            {tab === "settings" && (
              <SettingsView
                config={config}
                authStatus={authStatus}
                onSave={handleSaveConfig}
                onChangePassword={handleChangeDevPassword}
              />
            )}
          </main>
        </div>
      )}
    </div>
  );
}

export default App;
