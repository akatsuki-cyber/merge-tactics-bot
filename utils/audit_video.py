"""
Offline MP4 video replay & vision/planner auditor (`audit-video`, Stockfish P1).

Replays any recorded tablet session (`logs/recordings/session_*.mp4`) through the
real `BoardReader`, `ZeroTapPerception`, `ShopCardClassifier`, and
`ExpectimaxPlanner` with ZERO tablet required. Measures:
  - Phase breakdown (`deploy`, `battle`, `other`)
  - Bar-anchored ONNX recognition coverage on `board`, `bench`, and `enemy`
  - Shop card recognition latency (`ms/frame`), cards/frame, and green-arrow rate
  - Star-level distribution (catches 3*/4* misclassification drift)
  - Hypothetical `ExpectimaxPlanner` recommendations & missed green-arrow checks

Usage:
    python utils/audit_video.py logs/recordings/session_20261225_184824.mp4
    python utils/audit_video.py logs/recordings/session_20261225_184824.mp4 --stride 4 --json-out logs/video_audit.json
"""

import argparse
import collections
import json
import os
import sys
import time

import cv2

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from config.board_layout import ELIXIR_RECT
from core.board_state import BoardReader
from core.expectimax_planner import ExpectimaxPlanner
from core.image_processing import ImageProcessor
from core.strategy import RunState


def audit_video(
    video_path,
    stride=4,
    max_frames=None,
    use_shop_onnx=True,
    ruler_id="royale_king",
):
    """Run full offline vision + planner audit over an MP4 recording."""
    if not os.path.isfile(video_path):
        raise FileNotFoundError(f"Video not found: {video_path}")

    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise RuntimeError(f"Unable to open video: {video_path}")

    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    fps = float(cap.get(cv2.CAP_PROP_FPS) or 4.0)
    src_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    src_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    ip = ImageProcessor()
    reader = BoardReader(ip, shop_classifier=(None if use_shop_onnx else False))
    planner = ExpectimaxPlanner(reader, None, ruler_id=ruler_id)
    state = RunState(round_num=1)
    state.ruler_id = ruler_id

    phase_counts = collections.Counter()
    star_counts = collections.Counter()
    action_tags = collections.Counter()

    sampled = 0
    deploy_frames = 0
    board_bars_tot = 0
    board_rec_tot = 0
    bench_bars_tot = 0
    bench_rec_tot = 0
    enemy_bars_tot = 0
    enemy_rec_tot = 0
    shop_cards_tot = 0
    shop_arrows_tot = 0
    shop_ms_tot = 0.0
    perc_ms_tot = 0.0
    low_cov_frames = 0
    missed_green_arrows = 0
    rounds_seen = set()
    last_phase = None
    saw_battle = False

    t_all = time.perf_counter()
    fidx = 0
    step = max(1, int(stride))
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        if fidx % step != 0:
            fidx += 1
            continue
        fidx += 1
        if max_frames is not None and sampled >= max_frames:
            break
        sampled += 1

        if frame.shape[0] != 1600 or frame.shape[1] != 900:
            frame = cv2.resize(frame, (900, 1600), interpolation=cv2.INTER_CUBIC)

        ph = reader.phase(frame) or "other"
        phase_counts[ph] += 1

        if ph == "deploy":
            if saw_battle:
                state.round_num += 1
                state.pivoted = state.round_num >= 2
                saw_battle = False
            rounds_seen.add(state.round_num)
            deploy_frames += 1

            elx = ip.read_elixir(frame, list(ELIXIR_RECT), force=True)
            hp = reader.player_hp(frame)
            if hp is not None:
                state.current_hp = hp

            bu = reader.board_units(frame)
            be = reader.bench_units_detected(frame)
            en = reader.enemy_units_detected(frame)
            for u in bu:
                star_counts[f"board_{u.star}*"] += 1
            for u in be:
                star_counts[f"bench_{u.star}*"] += 1

            board_bars_tot += len(bu)
            bench_bars_tot += len(be)
            enemy_bars_tot += len(en)

            perc = getattr(reader, "perception", None)
            if perc is not None and perc.enabled:
                tp0 = time.perf_counter()
                own = perc.perceive_own(frame, reader)
                en_p = perc.perceive_enemy(frame, reader) if en else []
                perc_ms_tot += (time.perf_counter() - tp0) * 1000.0
                b_rec = len(own.get("board", ()))
                bn_rec = len(own.get("bench", ()))
                board_rec_tot += b_rec
                bench_rec_tot += bn_rec
                enemy_rec_tot += len(en_p)
                if len(bu) >= 3 and (b_rec / float(len(bu))) < 0.50:
                    low_cov_frames += 1
                # Keep lightweight state estimate synced from high-conf perceptions
                for pu in own.get("board", ()):
                    if pu.row is not None and pu.col is not None and pu.confidence >= 0.72:
                        state.board_map[(pu.row, pu.col)] = pu.name
                        min_c = 1 if pu.star == 1 else (2 if pu.star == 2 else (4 if pu.star == 3 else 8))
                        if state.copies.get(pu.name, 0) < min_c:
                            state.copies[pu.name] = min_c

            ts0 = time.perf_counter()
            cards = reader.shop_cards(frame)
            shop_ms_tot += (time.perf_counter() - ts0) * 1000.0
            shop_cards_tot += len(cards)
            arrows = [c for c in cards if c.is_merge]
            shop_arrows_tot += len(arrows)

            if cards and elx is not None:
                choice, tag = planner.choose_action(cards, elx, state)
                action_tags[tag or "none"] += 1
                affordable_arrows = [c for c in arrows if c.cost <= elx]
                if affordable_arrows and (choice is None or not choice.is_merge):
                    missed_green_arrows += 1

        if ph == "battle":
            saw_battle = True
        last_phase = ph

    cap.release()
    elapsed_s = time.perf_counter() - t_all

    report = {
        "video": os.path.abspath(video_path),
        "source_resolution": f"{src_w}x{src_h}",
        "fps": fps,
        "total_frames": total_frames,
        "sampled_frames": sampled,
        "stride": step,
        "elapsed_s": round(elapsed_s, 2),
        "shop_onnx_enabled": bool(
            use_shop_onnx and getattr(reader, "shop_classifier", None) and reader.shop_classifier.ready
        ),
        "phases": dict(phase_counts),
        "deploy_frames": deploy_frames,
        "rounds_detected": sorted(rounds_seen),
        "onnx_coverage": {
            "board_bars": board_bars_tot,
            "board_recognized": board_rec_tot,
            "board_pct": round(100.0 * board_rec_tot / max(1, board_bars_tot), 1),
            "bench_bars": bench_bars_tot,
            "bench_recognized": bench_rec_tot,
            "bench_pct": round(100.0 * bench_rec_tot / max(1, bench_bars_tot), 1),
            "enemy_bars": enemy_bars_tot,
            "enemy_recognized": enemy_rec_tot,
            "enemy_pct": round(100.0 * enemy_rec_tot / max(1, enemy_bars_tot), 1),
            "low_board_cov_frames": low_cov_frames,
            "avg_perception_ms": round(perc_ms_tot / max(1, deploy_frames), 2),
        },
        "shop": {
            "total_cards": shop_cards_tot,
            "avg_cards_per_deploy": round(shop_cards_tot / max(1, deploy_frames), 2),
            "merge_arrows_seen": shop_arrows_tot,
            "avg_shop_ms": round(shop_ms_tot / max(1, deploy_frames), 2),
        },
        "planner": {
            "action_tags": dict(action_tags),
            "missed_affordable_green_arrows": missed_green_arrows,
        },
        "stars": dict(star_counts),
    }
    return report


def print_report(rep):
    oc = rep["onnx_coverage"]
    sh = rep["shop"]
    pl = rep["planner"]
    print("=" * 76)
    print(f"AUDIT-VIDEO REPORT: {os.path.basename(rep['video'])}")
    print("=" * 76)
    print(
        f"  Frames   : {rep['sampled_frames']}/{rep['total_frames']} sampled (stride={rep['stride']}, "
        f"{rep['source_resolution']}@{rep['fps']:.1f}fps) in {rep['elapsed_s']:.2f}s"
    )
    print(f"  Phases   : {rep['phases']} | Rounds: {rep['rounds_detected']}")
    print(
        f"  ONNX Cov : board={oc['board_recognized']}/{oc['board_bars']} ({oc['board_pct']:.1f}%) | "
        f"bench={oc['bench_recognized']}/{oc['bench_bars']} ({oc['bench_pct']:.1f}%) | "
        f"enemy={oc['enemy_recognized']}/{oc['enemy_bars']} ({oc['enemy_pct']:.1f}%)"
    )
    print(
        f"  Latency  : perception={oc['avg_perception_ms']:.2f} ms/frame | "
        f"shop={'ONNX' if rep['shop_onnx_enabled'] else 'SIFT'}={sh['avg_shop_ms']:.2f} ms/frame "
        f"(avg {sh['avg_cards_per_deploy']:.2f} cards, {sh['merge_arrows_seen']} arrows)"
    )
    print(
        f"  Alerts   : low_board_cov_frames={oc['low_board_cov_frames']} | "
        f"missed_affordable_green_arrows={pl['missed_affordable_green_arrows']}"
    )
    print(f"  Planner  : {pl['action_tags']}")
    print(f"  Stars    : {rep['stars']}")
    print("=" * 76)


def main():
    ap = argparse.ArgumentParser(description="Offline MP4 replay auditor (Stockfish P1)")
    ap.add_argument("video", help="Path to recorded .mp4 session file")
    ap.add_argument("--stride", type=int, default=4, help="Sample 1 frame every N frames (default: 4)")
    ap.add_argument("--max-frames", type=int, default=None, help="Optional cap on sampled frames")
    ap.add_argument("--no-shop-onnx", action="store_true", help="Disable ShopCardClassifier ONNX (SIFT baseline)")
    ap.add_argument("--ruler", default="royale_king", help="Ruler profile for planner replay")
    ap.add_argument("--json-out", default=None, help="Optional output JSON report path")
    args = ap.parse_args()

    rep = audit_video(
        args.video,
        stride=args.stride,
        max_frames=args.max_frames,
        use_shop_onnx=not args.no_shop_onnx,
        ruler_id=args.ruler,
    )
    print_report(rep)
    if args.json_out:
        os.makedirs(os.path.dirname(os.path.abspath(args.json_out)), exist_ok=True)
        with open(args.json_out, "w", encoding="utf-8") as f:
            json.dump(rep, f, indent=2)
        print(f"[OK] Saved JSON report to {args.json_out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
