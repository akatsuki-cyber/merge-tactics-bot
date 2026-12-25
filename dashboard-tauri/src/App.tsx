import { useCallback, useEffect, useState } from "react";
import {
  isPermissionGranted,
  requestPermission,
  sendNotification,
} from "@tauri-apps/plugin-notification";
import {
  DEFAULT_CONFIG,
  MOCK_LOGS,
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
  apiResumeBot,
  apiRunAutoAudit,
  apiSaveConfig,
  apiStartBot,
  apiStopBot,
  apiVerifyDevPassword,
  isTauriRuntime,
  subscribeBotEvents,
} from "./lib/tauri";
import type {
  AuditReport,
  BotConfig,
  BotStatusPayload,
  BugRegistryPayload,
  DevAuthStatus,
  LogEntry,
  MatchRecord,
  NavTab,
  PrereqItem,
} from "./lib/types";
import { Titlebar } from "./components/Titlebar";
import { Sidebar } from "./components/Sidebar";
import { DevAuthModal } from "./components/DevAuthModal";
import { PlayerView } from "./views/PlayerView";
import { OverviewView } from "./views/OverviewView";
import { ConsoleView } from "./views/ConsoleView";
import { HistoryView } from "./views/HistoryView";
import { BugsView } from "./views/BugsView";
import { SettingsView } from "./views/SettingsView";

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
        if (s.state === "stopped") refreshHistory();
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
          notifyWindows("Merge Tactics Bot — Erreur", msg);
        }
      },
    }).then((un) => {
      cleanup = un;
    });
    return () => {
      if (cleanup) cleanup();
    };
  }, [config.notify_on_error, notifyWindows, refreshHistory]);

  const handleStart = async () => {
    setBusy(true);
    setErrorBanner(null);
    try {
      const st = await apiStartBot(config);
      setStatus(st);
    } catch (e) {
      setErrorBanner(String(e));
    } finally {
      setBusy(false);
    }
  };

  const handleStop = async () => {
    setBusy(true);
    try {
      setStatus(await apiStopBot());
      await refreshHistory();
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
    } finally {
      setBusy(false);
    }
  };

  const handleResume = async () => {
    setBusy(true);
    try {
      setStatus(await apiResumeBot());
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

  const handlePlayerMatchesChange = (n: number) => {
    const clamped = Math.max(0, Math.min(999, Math.trunc(n)));
    const next = { ...config, default_matches: clamped };
    setConfig(next);
    apiSaveConfig(next).catch(() => {});
  };

  const handleChangeDevPassword = async (curPw: string, newPw: string) => {
    const msg = await apiChangeDevPassword(curPw, newPw);
    await refreshAuthStatus();
    return msg;
  };

  const errorCount = logs.filter((l) => l.level === "ERROR").length;
  const pendingBugCount = bugRegistry.bugs.filter((b) => b.status !== "fixed").length;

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
        }}
      />

      {!devMode ? (
        <main className="flex-1 overflow-y-auto p-6">
          <PlayerView
            status={status}
            config={config}
            prereqs={prereqs}
            history={history}
            busy={busy}
            errorBanner={errorBanner}
            onMatchesChange={handlePlayerMatchesChange}
            onStart={handleStart}
            onPause={handlePause}
            onResume={handleResume}
            onStop={handleStop}
            onRefreshPrereqs={refreshPrereqs}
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
            pendingBugCount={pendingBugCount}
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
            {tab === "history" && <HistoryView history={history} onRefresh={refreshHistory} />}
            {tab === "bugs" && <BugsView registry={bugRegistry} onRefresh={refreshBugRegistry} />}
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
