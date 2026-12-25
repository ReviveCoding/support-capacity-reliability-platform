# Six-hour staffing shifts under matched contact demand

Technical report · support-capacity-reliability-platform

The support-capacity study compares a legacy schedule with a six-hour shift design on the same synthetic 24-hour workload. A more flexible schedule may reduce cost while leaving some intervals impossible to staff. The comparison therefore reports both the change in feasibility and the unresolved violations.

## Matched replay

Distinguish intended demand, contacts offered to the queue, contacts served and abandoned work. A staffing policy changes the served count. Using only served work as the next demand target can hide the very shortfall a new plan should correct. The frozen queue replay uses offered contacts.

The archived comparison verifies exact equality of agent and interval inputs, split manifests and frozen and fixed-origin predictions. One comparison holds the probabilistic safety policy fixed. The selected-system comparison below allows policy selection and bounded intraday recourse. Its effect includes those choices.

## Selected systems

| Measure | Legacy | Six-hour shifts |
| --- | ---: | ---: |
| Hard violations | 61 | 18 |
| Schedule feasibility | 59.87% | 92.04% |
| Simulated cost | 67,367.01 | 48,729.00 |

The newer system removes 43 violations, raises feasibility by 32.17 percentage points and saves 18,638.01 simulated cost units, or 27.67%. It uses 11 recourse actions. Even after those interventions, 18 hard violations remain. The comparison passes the checks for avoiding deterioration on the tracked measures. The selected system remains at `ITERATE` because absolute feasibility still matters.

## Reproduction

Verify input identities before comparing the two schedules. Use fresh output destinations for the archived configurations and compare the fixed-policy result before the selected-system result. The smaller canonical smoke scenario reaches `PASS_WITH_RECOURSE` under different staffing assumptions. That decision cannot replace the full-scale outcome. The cost contrast is a simulator result and does not estimate a realized payroll saving.

## Source record

- [Project documentation at 85c2fde1f](https://github.com/ReviveCoding/support-capacity-reliability-platform/blob/85c2fde1fffb74dfbf4ca091665818450d4d5047/README.md)
- [docs/validation/microshift_fullscale_20260701/README.md](https://github.com/ReviveCoding/support-capacity-reliability-platform/blob/85c2fde1fffb74dfbf4ca091665818450d4d5047/docs/validation/microshift_fullscale_20260701/README.md)
- [docs/validation/microshift_fullscale_20260701/fullscale/fullscale_microshift_confirmation.json](https://github.com/ReviveCoding/support-capacity-reliability-platform/blob/85c2fde1fffb74dfbf4ca091665818450d4d5047/docs/validation/microshift_fullscale_20260701/fullscale/fullscale_microshift_confirmation.json)
- [docs/methodology.md](https://github.com/ReviveCoding/support-capacity-reliability-platform/blob/85c2fde1fffb74dfbf4ca091665818450d4d5047/docs/methodology.md)
