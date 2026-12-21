"""
Launcher for merge-tactics-bot on an Android tablet/phone.

Temporarily switches the connected ADB device to 900x1600 (the resolution
expected by merge-tactics-bot), runs bot.py, and always restores the original
resolution when stopping (Ctrl+C or exit).
"""

import atexit
import signal
import subprocess
import sys
import time

from config.paths import ADB_PATH
from core.adb_controller import ADBController
import bot

TARGET_SIZE = "900x1600"


def main():
    adb = ADBController(ADB_PATH)
    if not adb.serial:
        print("[ERREUR] Aucun appareil Android detecte via ADB.")
        print("Verifie que la tablette est branchee en USB et que le debogage USB est active.")
        sys.exit(1)

    restored = False

    def restore_resolution(*_args):
        nonlocal restored
        if restored:
            return
        restored = True
        print("\n[TABLETTE] Restauration de la resolution d'origine...")
        subprocess.run(
            adb._adb_cmd("shell", "wm", "size", "reset"),
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        print("[TABLETTE] Resolution restauree.")

    atexit.register(restore_resolution)
    if hasattr(signal, "SIGBREAK"):
        signal.signal(signal.SIGBREAK, lambda *a: (restore_resolution(), sys.exit(0)))

    print(f"[TABLETTE] Appareil connecte : {adb.serial}")
    print(f"[TABLETTE] Passage en resolution {TARGET_SIZE}...")
    res = subprocess.run(
        adb._adb_cmd("shell", "wm", "size", TARGET_SIZE),
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    if res.returncode != 0:
        print(f"[ERREUR] Impossible de changer la resolution : {res.stderr.strip()}")
        sys.exit(1)

    time.sleep(2.0)

    try:
        shot = adb.screenshot()
        h, w = shot.shape[:2]
        print(f"[TABLETTE] Capture verifiee : {w}x{h}")
        if (w, h) != (900, 1600):
            print(f"[ATTENTION] Resolution capturee ({w}x{h}) differente de 900x1600.")
            print("Verifie que la tablette est bien en mode portrait.")

        print("[BOT] Demarrage... (Appuie sur Ctrl+C pour arreter et restaurer l'ecran)\n")
        bot.main()
    finally:
        restore_resolution()


if __name__ == "__main__":
    main()
