# Label Mapping

## DREAMT v2.2.0 (64 Hz)
- Leading `P` (preparation/pre-sleep) stage: dropped prior to training/evaluation.
- 5-stage raw: `W`, `N1`, `N2`, `N3`, `R`.
- 4-class mapping: `W -> Wake`, `{N1, N2} -> Light`, `N3 -> Deep`, `R -> REM`.
- 3-class mapping: `W -> Wake`, `{N1, N2, N3} -> NREM`, `R -> REM`.

## MESA
- Exact alignment rules to be finalized during `mesa_audit`.
