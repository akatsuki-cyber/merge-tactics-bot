export type AppLang = "fr" | "en" | "es";

export interface UIStrings {
  seasonTag: string;
  devTag: string;
  devModeBtn: string;
  playerModeBtn: string;
  focusPillBtn: string;
  expandBtn: string;
  statusReady: string;
  statusWaiting: string;
  statusRunning: string;
  statusPaused: string;
  statusError: string;
  readyHeadline: string;
  runningHeadline: string;
  pausedHeadline: string;
  errorHeadline: string;
  setupFolderHeadline: string;
  connectDeviceHeadline: string;
  heroSubReady: string;
  heroSubRunning: string;
  heroSubPaused: string;
  usbRequiredBadge: string;
  launchBtn: string;
  launchingBtn: string;
  launchNightBtn: string;
  pauseBtn: string;
  resumeBtn: string;
  resumingBtn: string;
  stopBtn: string;
  stoppingBtn: string;
  matchCountLabel: string;
  matchSummaryContinuous: string;
  matchSummaryOne: string;
  matchSummaryManySuffix: string;
  nightModeLabel: string;
  rulerLabel: string;
  prepHeader: string;
  prepDeviceTitle: string;
  prepDeviceReadyFallback: string;
  prepDeviceUnauthBadge: string;
  prepDeviceUnauthHint: string;
  prepDeviceAbsentBadge: string;
  prepDeviceAbsentHint: string;
  prepGameTitle: string;
  prepGameBadge: string;
  prepGameHintPre: string;
  prepGameHintLang: string;
  prepGameHintPost: string;
  prepSpeedTitle: string;
  prepSpeedFastBadge: string;
  prepSpeedStdBadge: string;
  prepSpeedFastDesc: string;
  prepSpeedStdDesc: string;
  restoreScreenBtn: string;
  recheckBtn: string;
  devicesGuideBtn: string;
  supportBtn: string;
  recentMatchesTitle: string;
  recentMatchesSub: string;
  noMatchesYet: string;
  playedLabel: string;
  playedUnit: string;
  top2Label: string;
  streakLabel: string;
  streakPlural: string;
  streakOne: string;
  streakIdle: string;
  placeWin: string;
  placeTop2: string;
  placeInterrupted: string;
  footerLocal: string;
  devModeFooter: string;
  sessionActive: string;
  sessionPaused: string;
  nonStop: string;
  navOverview: string;
  navConsole: string;
  navHistory: string;
  navBugs: string;
  navSettings: string;
  tabPilot: string;
  tabLab: string;
  tabAutopsy: string;
  coachBtn: string;
}

const FR: UIStrings = {
  seasonTag: "Saison 12",
  devTag: "Développeur",
  devModeBtn: "Mode Dev",
  playerModeBtn: "Mode Joueur",
  focusPillBtn: "Mini-HUD",
  expandBtn: "Agrandir",
  statusReady: "Prêt",
  statusWaiting: "En attente",
  statusRunning: "En cours",
  statusPaused: "En pause",
  statusError: "Erreur",
  readyHeadline: "Tout est prêt pour jouer",
  runningHeadline: "Le bot joue en ce moment",
  pausedHeadline: "Session mise en pause",
  errorHeadline: "Un problème est survenu",
  setupFolderHeadline: "Indique le dossier du bot",
  connectDeviceHeadline: "Branche ta tablette ou ton téléphone",
  heroSubReady:
    "Choisis le nombre de parties ci-dessous puis lance la session. La résolution d'origine est restaurée automatiquement à la fin.",
  heroSubRunning:
    "Tu peux laisser l'appareil posé : achats, fusions, placements et restauration d'écran sont gérés automatiquement.",
  heroSubPaused:
    "Les actions sont suspendues. Clique sur Reprendre pour continuer ou Arrêter pour restaurer l'écran.",
  usbRequiredBadge: "Appareil USB requis",
  launchBtn: "Lancer",
  launchingBtn: "Lancement...",
  launchNightBtn: "Lancer · Mode Nuit",
  pauseBtn: "Pause",
  resumeBtn: "Reprendre",
  resumingBtn: "Reprise...",
  stopBtn: "Arrêter",
  stoppingBtn: "Arrêt...",
  matchCountLabel: "Session",
  matchSummaryContinuous: "En continu jusqu'à arrêt manuel",
  matchSummaryOne: "1 partie exacte",
  matchSummaryManySuffix: "parties exactes",
  nightModeLabel: "Mode Nuit",
  rulerLabel: "Ruler",
  prepHeader: "Préparation · 3 vérifications",
  prepDeviceTitle: "1. Appareil Android",
  prepDeviceReadyFallback: "Connecté et prêt (détection automatique).",
  prepDeviceUnauthBadge: "À autoriser",
  prepDeviceUnauthHint: "Coche « Toujours autoriser » sur ton écran Android.",
  prepDeviceAbsentBadge: "Absent",
  prepDeviceAbsentHint: "Branche le câble USB et active le Débogage USB.",
  prepGameTitle: "2. Jeu en espagnol",
  prepGameBadge: "Rappel",
  prepGameHintPre: "Clash Royale en",
  prepGameHintLang: "espagnol",
  prepGameHintPost: ", accueil Merge Tactics (",
  prepSpeedTitle: "3. Réactivité",
  prepSpeedFastBadge: "Fluide",
  prepSpeedStdBadge: "Standard",
  prepSpeedFastDesc: "Flux rapide actif : lecture écran et achats instantanés.",
  prepSpeedStdDesc: "Mode standard actif (fonctionnel, un peu moins rapide).",
  restoreScreenBtn: "Restaurer l'écran",
  recheckBtn: "Re-vérifier",
  devicesGuideBtn: "Appareils & Wi-Fi",
  supportBtn: "Diagnostic Support",
  recentMatchesTitle: "Tes dernières parties",
  recentMatchesSub: "5 plus récentes",
  noMatchesYet: "Tes résultats apparaîtront ici automatiquement après la première partie.",
  playedLabel: "Parties jouées",
  playedUnit: "récentes",
  top2Label: "Victoires (Top 2)",
  streakLabel: "Série Top 2 actuelle",
  streakPlural: "d'affilée",
  streakOne: "en cours",
  streakIdle: "à lancer",
  placeWin: "#1 Victoire",
  placeTop2: "#2 Top 2",
  placeInterrupted: "Interrompu",
  footerLocal: "Merge Tactics Control v2.0 · 100 % local",
  devModeFooter: "Mode Développeur",
  sessionActive: "Session active",
  sessionPaused: "En pause",
  nonStop: "Non-stop",
  navOverview: "Vue globale",
  navConsole: "Console live",
  navHistory: "Historique & Stats",
  navBugs: "Historique Bugs",
  navSettings: "Paramètres",
  tabPilot: "Pilote",
  tabLab: "Labo 2D",
  tabAutopsy: "Autopsie",
  coachBtn: "Coach 0-clic",
};

const EN: UIStrings = {
  seasonTag: "Season 12",
  devTag: "Developer",
  devModeBtn: "Dev Mode",
  playerModeBtn: "Player Mode",
  focusPillBtn: "Mini-HUD",
  expandBtn: "Expand",
  statusReady: "Ready",
  statusWaiting: "Waiting",
  statusRunning: "Running",
  statusPaused: "Paused",
  statusError: "Error",
  readyHeadline: "Ready to play",
  runningHeadline: "Bot is playing live",
  pausedHeadline: "Session paused",
  errorHeadline: "Something went wrong",
  setupFolderHeadline: "Select the bot folder",
  connectDeviceHeadline: "Connect your tablet or emulator",
  heroSubReady:
    "Pick your match count below and start the session. Original screen resolution is automatically restored when done.",
  heroSubRunning:
    "Sit back and relax: shop buys, merges, placement, and screen restore are handled automatically.",
  heroSubPaused:
    "Actions are suspended. Click Resume to continue or Stop to restore the device screen.",
  usbRequiredBadge: "USB device required",
  launchBtn: "Start",
  launchingBtn: "Starting...",
  launchNightBtn: "Start · Overnight",
  pauseBtn: "Pause",
  resumeBtn: "Resume",
  resumingBtn: "Resuming...",
  stopBtn: "Stop",
  stoppingBtn: "Stopping...",
  matchCountLabel: "Session",
  matchSummaryContinuous: "Continuous until manually stopped",
  matchSummaryOne: "1 exact match",
  matchSummaryManySuffix: "exact matches",
  nightModeLabel: "Overnight",
  rulerLabel: "Ruler",
  prepHeader: "Pre-flight · 3 quick checks",
  prepDeviceTitle: "1. Android Device",
  prepDeviceReadyFallback: "Connected and ready (auto-detected).",
  prepDeviceUnauthBadge: "Authorize",
  prepDeviceUnauthHint: 'Check "Always allow" on your Android screen.',
  prepDeviceAbsentBadge: "Offline",
  prepDeviceAbsentHint: "Plug in USB cable and enable USB Debugging.",
  prepGameTitle: "2. Spanish Game UI",
  prepGameBadge: "Reminder",
  prepGameHintPre: "Clash Royale set to",
  prepGameHintLang: "Spanish",
  prepGameHintPost: ", Merge Tactics home (",
  prepSpeedTitle: "3. Responsiveness",
  prepSpeedFastBadge: "Fast",
  prepSpeedStdBadge: "Standard",
  prepSpeedFastDesc: "Low-latency stream active: instant vision and buys.",
  prepSpeedStdDesc: "Standard mode active (functional, slightly slower).",
  restoreScreenBtn: "Restore screen",
  recheckBtn: "Re-check",
  devicesGuideBtn: "Devices & Wi-Fi",
  supportBtn: "Support Bundle",
  recentMatchesTitle: "Recent matches",
  recentMatchesSub: "Last 5",
  noMatchesYet: "Your match results will appear here automatically after the first game.",
  playedLabel: "Matches played",
  playedUnit: "recent",
  top2Label: "Top 2 winrate",
  streakLabel: "Current Top 2 streak",
  streakPlural: "in a row",
  streakOne: "active",
  streakIdle: "ready to start",
  placeWin: "#1 Victory",
  placeTop2: "#2 Top 2",
  placeInterrupted: "Stopped",
  footerLocal: "Merge Tactics Control v2.0 · 100% local",
  devModeFooter: "Developer Mode",
  sessionActive: "Live session",
  sessionPaused: "Paused",
  nonStop: "Non-stop",
  navOverview: "Overview",
  navConsole: "Live Console",
  navHistory: "History & Stats",
  navBugs: "Bug Tracker",
  navSettings: "Settings",
  tabPilot: "Pilot",
  tabLab: "2D Lab",
  tabAutopsy: "Autopsy",
  coachBtn: "0-Click Coach",
};

const ES: UIStrings = {
  seasonTag: "Temporada 12",
  devTag: "Desarrollador",
  devModeBtn: "Modo Dev",
  playerModeBtn: "Modo Jugador",
  focusPillBtn: "Mini-HUD",
  expandBtn: "Ampliar",
  statusReady: "Listo",
  statusWaiting: "Esperando",
  statusRunning: "En curso",
  statusPaused: "En pausa",
  statusError: "Error",
  readyHeadline: "Todo listo para jugar",
  runningHeadline: "El bot está jugando",
  pausedHeadline: "Sesión en pausa",
  errorHeadline: "Ha ocurrido un error",
  setupFolderHeadline: "Selecciona la carpeta del bot",
  connectDeviceHeadline: "Conecta tu tablet o emulador",
  heroSubReady:
    "Elige el número de partidas abajo e inicia la sesión. La resolución original se restaura automáticamente al terminar.",
  heroSubRunning:
    "Puedes dejar el dispositivo quieto: compras, fusiones, colocación y restauración de pantalla son automáticas.",
  heroSubPaused:
    "Acciones pausadas. Pulsa Reanudar para continuar o Detener para restaurar la pantalla.",
  usbRequiredBadge: "Dispositivo USB requerido",
  launchBtn: "Iniciar",
  launchingBtn: "Iniciando...",
  launchNightBtn: "Iniciar · Modo Noche",
  pauseBtn: "Pausa",
  resumeBtn: "Reanudar",
  resumingBtn: "Reanudando...",
  stopBtn: "Detener",
  stoppingBtn: "Deteniendo...",
  matchCountLabel: "Sesión",
  matchSummaryContinuous: "Continuo hasta detener manualmente",
  matchSummaryOne: "1 partida exacta",
  matchSummaryManySuffix: "partidas exactas",
  nightModeLabel: "Modo Noche",
  rulerLabel: "Líder",
  prepHeader: "Preparación · 3 comprobaciones",
  prepDeviceTitle: "1. Dispositivo Android",
  prepDeviceReadyFallback: "Conectado y listo (detección automática).",
  prepDeviceUnauthBadge: "Autorizar",
  prepDeviceUnauthHint: "Marca «Permitir siempre» en la pantalla de tu Android.",
  prepDeviceAbsentBadge: "Sin conexión",
  prepDeviceAbsentHint: "Conecta el cable USB y activa la Depuración USB.",
  prepGameTitle: "2. Juego en español",
  prepGameBadge: "Recordatorio",
  prepGameHintPre: "Clash Royale en",
  prepGameHintLang: "español",
  prepGameHintPost: ", pantalla Merge Tactics (",
  prepSpeedTitle: "3. Fluidez",
  prepSpeedFastBadge: "Rápido",
  prepSpeedStdBadge: "Estándar",
  prepSpeedFastDesc: "Flujo rápido activo: lectura de pantalla y compras al instante.",
  prepSpeedStdDesc: "Modo estándar activo (funcional, algo más lento).",
  restoreScreenBtn: "Restaurar pantalla",
  recheckBtn: "Comprobar",
  devicesGuideBtn: "Dispositivos y Wi-Fi",
  supportBtn: "Diagnóstico Soporte",
  recentMatchesTitle: "Últimas partidas",
  recentMatchesSub: "5 más recientes",
  noMatchesYet: "Tus resultados aparecerán aquí automáticamente tras la primera partida.",
  playedLabel: "Partidas jugadas",
  playedUnit: "recientes",
  top2Label: "Victorias (Top 2)",
  streakLabel: "Racha Top 2 actual",
  streakPlural: "seguidas",
  streakOne: "en curso",
  streakIdle: "sin iniciar",
  placeWin: "#1 Victoria",
  placeTop2: "#2 Top 2",
  placeInterrupted: "Detenida",
  footerLocal: "Merge Tactics Control v2.0 · 100 % local",
  devModeFooter: "Modo Desarrollador",
  sessionActive: "Sesión activa",
  sessionPaused: "En pausa",
  nonStop: "Sin parar",
  navOverview: "Vista global",
  navConsole: "Consola en vivo",
  navHistory: "Historial y Stats",
  navBugs: "Registro de Bugs",
  navSettings: "Ajustes",
  tabPilot: "Piloto",
  tabLab: "Lab 2D",
  tabAutopsy: "Autopsia",
  coachBtn: "Coach 0-clic",
};

const DICT: Record<AppLang, UIStrings> = { fr: FR, en: EN, es: ES };

export function getStrings(lang?: string): UIStrings {
  if (lang === "en" || lang === "es" || lang === "fr") {
    return DICT[lang];
  }
  return FR;
}
