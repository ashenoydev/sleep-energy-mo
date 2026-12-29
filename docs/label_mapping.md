# Multi-Granularity Sleep Stage Label Mapping

All DREAMT v2.2.0 native stages are canonicalized in [`src/audit/label_maps.py`](../src/audit/label_maps.py).

## Native Token Policy

| Native Token | Meaning | Handling |
|---|---|---|
| `P` | Pre-sleep Preparation | **Never mapped to Wake.** Contiguous leading `P` epochs are stripped to avoid easy-to-classify pre-sleep wake inflation. |
| `Missing`, `NaN`, empty | Missing / unscored | Stripped when leading; excluded from valid epoch modeling; never silently imputed. |
| `W` | Nocturnal Wake | **Preserved** in all label maps. |
| `N1`, `N2` | Light NREM | Mapped according to granularity below. |
| `N3` | Deep NREM (Slow-Wave) | Mapped according to granularity below. |
| `R` | REM Sleep | Mapped according to granularity below. |

## Granularity Maps

| Native | `primary_4class` | `secondary_3class` | `secondary_5class` |
|---|---|---|---|
| `W` | `0` (`Wake`) | `0` (`Wake`) | `0` (`Wake`) |
| `N1` | `1` (`Light`) | `1` (`NREM`) | `1` (`N1`) |
| `N2` | `1` (`Light`) | `1` (`NREM`) | `2` (`N2`) |
| `N3` | `2` (`Deep`) | `1` (`NREM`) | `3` (`N3`) |
| `R` | `3` (`REM`) | `2` (`REM`) | `4` (`REM`) |
