## Summary
<!-- Briefly explain what this PR changes and why. -->

## Area
- [ ] AI / Search / Expectimax (`core/`)
- [ ] Simulator / Rust FastFight (`sim/`, `sim_fastfight/`)
- [ ] Vision / Execution (`core/board_*`, `core/yolo_vision.py`, `ml/`)
- [ ] Desktop Dashboard (`dashboard-tauri/`)
- [ ] Docs / CI / Tooling

## Verification
- [ ] `python -m compileall -q bot.py run_tablet.py config core sim ml tests utils` passes
- [ ] `python -m unittest discover -s tests -p "test_*.py"` passes
- [ ] *(If Rust touched)* `cargo test --release` in `sim_fastfight/` passes
- [ ] *(If AI/strategy touched)* CRN out-of-sample benchmark (`sim/tournament_lab.py`) reported below:

```text
# Optional CRN benchmark / latency summary
```

## Security & Hygiene
- [ ] No `.env`, tokens, passwords, device serials, personal paths, or gameplay logs included
- [ ] Updated `CHANGELOG.md` if notable
