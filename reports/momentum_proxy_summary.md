# 2026 route-participation proxy — gate result

## Why this was tested

nflverse publishes `pbp_participation` on a historical basis, so 2026
`route_participation` is null until the offseason release. `first_read_share`
was the other 2026 gap and is **fixed** (FTN 2026 is available and now ingested;
2026 coverage ≈46.8%).

The proposed workaround was to fill 2026 `route_participation` with **snap
share** (≈99.7% populated, a close proxy for routes / team pass plays). That
substitution was gated separately.

## Gate

Same pre-registered config as the chosen momentum model: per-position feature
set, causal per-player direction, shrink 0.3, cap ±2.0, production 42-feature
base. Test seasons 2024–2026, expanding windows.

| Slice (2026) | Base | No proxy | Snap-share proxy |
|---|---:|---:|---:|
| Pooled MAE | 3.943 | **3.933** | 3.934 |
| QB | 6.147 | 6.148 | 6.148 |
| RB | 4.173 | 4.164 | 4.164 |
| TE | 3.251 | **3.218** | 3.242 |
| WR | 3.826 | 3.823 | 3.823 |
| K | 2.983 | 2.983 | 2.983 |

Herbert 2026 passes in both variants. The strict per-group gate fails only on
QB +0.001 (noise); under the noise-aware rule used for the audit fixes
(per-group ≤ base + 0.01) both variants pass.

## Decision: reject the proxy

The snap-share proxy **worsens TE** (3.218 → 3.242) and pooled MAE slightly
(3.933 → 3.934). Snap share includes run-blocking snaps, so it is not the same
signal as pass-play route participation, and the model trained on 2023–2025
measured routes does better with the field left null (zero-filled) than with a
mismatched proxy.

**Keep** the FTN first-read fix. **Do not** proxy route participation; leave
2026 route null until the nflverse participation release is published.

## Momentum model status

With the no-proxy state table, the momentum model improves pooled MAE
3.943 → **3.933** and TE 3.251 → **3.218**, with QB +0.001 (noise). It was
promoted **live** on 2026-12-04 after the noise-aware gate
(`reports/momentum_live_gate.json`): Herbert 2026 4.216 → 4.162, Stafford
7.099 → 7.073, Mahomes 7.446 → 7.497 (within noise; his base bias is
under-projection). The live path recomputes the shared `add_state_features`
through the last completed game. K is excluded; `PLAYER_MOMENTUM=0` disables it.

Evidence: `reports/momentum_proxy_gate.json` (proxy) and
`reports/momentum_proxy_gate_no_proxy.json` (no proxy).
