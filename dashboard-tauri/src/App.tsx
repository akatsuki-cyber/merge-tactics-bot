import { useCallback, useEffect, useState } from "react";
import {
  isPermissionGranted,
  requestPermission,
  sendNotification,
} from "@tauri-apps/plugin-notification";
import {
  DEFAULT_CONFIG,
  MOCK_LOGS,
  apiCheckPrereqs,
  apiExportLogs,
  apiGetBotStatus,
  apiGetMatchHistory,
  apiOpenLogsFolder,
  apiPauseBot,
  apiReadConfig,
  apiResumeBot,
  apiRunAutoAudit,
  apiSaveConfig,
  apiStartBot,
  apiStopBot,
  isTauriRuntime,
  subscribeBotEvents,
} from "./lib/tauri";
import type {
  AuditReport,
  BotConfig,
  BotStatusPayload,
  LogEntry,
  MatchRecord,
  NavTab,
  PrereqItem,
} from "./lib/types";
import { Titlebar } from "./components/Titlebar";
import { Sidebar } from "./components/Sidebar";
import { PlayerView } from "./views/PlayerView";
import { OverviewView } from "./views/OverviewView";
import { ConsoleView } from "./views/ConsoleView";
import { HistoryView } from "./views/HistoryView";
import { SettingsView } from "./views/SettingsView";

export function App() {
  const [tab, setTab] = useState<NavTab>("overview");
  const [devMode, setDevMode] = useState<boolean>(false);
  const [status, setStatus] = useState<BotStatusPayload>({
    state: "stopped",
    pid: null,
    started_at_ms: null,
    message: "Initialisation...",
  });
  const [config, setConfig] = useState<BotConfig>(DEFAULT_CONFIG);
  const [prereqs, setPrereqs] = useState<PrereqItem[]>([]);
  const [history, setHistory] = useState<MatchRecord[]>([]);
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

  useEffect(() => {
    let active = true;
    (async () => {
      const [st, cfg, pr, hist] = await Promise.all([
        apiGetBotStatus(),
        apiReadConfig(),
        apiCheckPrereqs(),
        apiGetMatchHistory(30),
      ]);
      if (!active) return;
      setStatus(st);
      setConfig(cfg);
      setDevMode(Boolean(cfg.dev_mode));
      setPrereqs(pr);
      setHistory(hist);
    })();
    return () => {
      active = false;
    };
  }, []);

  const toggleDevMode = useCallback(() => {
    setDevMode((prev) => {
      const next = !prev;
      setConfig((cur) => {
        const updated = { ...cur, dev_mode: next };
        apiSaveConfig(updated).catch(() => {});
        return updated;
      });
      return next;
    });
  }, []);

  // Global keyboard command: Ctrl+Shift+D toggles Developer Mode from anywhere
  useEffect(() => {
    const onKeyDown = (e: KeyboardEvent) => {
      if (e.ctrlKey && e.shiftKey && e.key.toLowerCase() === "d") {
        e.preventDefault();
        toggleDevMode();
      }
    };
    window.addEventListener("keydown", onKeyDown);
    return () => window.removeEventListener("keydown", onKeyDown);
  }, [toggleDevMode]);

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
    const path = await apiSaveConfig(next);
    setConfig(next);
    setDevMode(Boolean(next.dev_mode));
    await refreshPrereqs();
    return path;
  };

  const handlePlayerMatchesChange = (n: number) => {
    const next = { ...config, default_matches: n };
    setConfig(next);
    apiSaveConfig(next).catch(() => {});
  };

  const errorCount = logs.filter((l) => l.level === "ERROR").length;

  return (
    <div className={`flex h-screen flex-col bg-canvas text-ink ${config.high_contrast ? "high-contrast" : ""}`}>
      <Titlebar devMode={devMode} onToggleDevMode={toggleDevMode} />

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
            onOpenDevMode={toggleDevMode}
          />
        </main>
      ) : (
        <div className="flex flex-1 overflow-hidden">
          <Sidebar
            active={tab}
            onSelect={setTab}
            botState={status.state}
            errorCount={errorCount}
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
            {tab === "settings" && <SettingsView config={config} onSave={handleSaveConfig} />}
          </main>
        </div>
      )}
    </div>
  );
}

export default App;
