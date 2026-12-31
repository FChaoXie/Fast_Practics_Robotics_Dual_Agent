# Offline validation of operator control and grasp recovery

## Scope

The test environment contained only a temporary project copy, offline fixtures, synthetic backends and mocked service responses. The paused task was checked separately in a SQLite in-memory backup. No camera, CAN connection, gripper or robot was used. No model API was called. Test values here are retrospective inputs for reproducing software behavior.

## Paused task replay

The source was opened with SQLite `mode=ro&immutable=1` after verifying that no journal or WAL sidecars existed. The replay checked the original workcell profile using an inert backend. Device calls and action submissions were instrumented to fail the replay. Replies used the original job's versioned question protocol on the copy.

| Check | Result |
|---|---|
| Source checkpoint | `9e120082d47843ff85b1cb20f2dd7b2d`, paused at plan version 52, step 0 |
| Reattachment | The original question was recovered without retrying the tool. |
| First proposal | Width tolerance 1.0 to 1.2 mm and co-motion tolerance 3 to 5 mm. Preview left the trial unchanged. |
| Second proposal | Width tolerance 1.2 to 0.9 mm and measured contact torque 0.2 Nm. The 5 mm co-motion setting was retained. |
| Confirmation | One conflict message for `missing_grasp_baseline`, followed by an accepted holding report. Repeating the reply preserved the same decision. |
| Device calls and new actions | Zero of each. All 17 original action records, the pre-lift reference, intent and original criteria compared equal. |
| Terminal state of the copy | `WAITING_INPUT`, with `reported_held` and `physical_proof=false`. No live measurement series was available for promotion. |
| Source integrity | File modification time and SHA-256 were unchanged. No SQLite sidecars were created. |

Source SHA-256 was `0377575a68830e78b7f79ceda4295e5ec42bd9b6b1a1e63af48f47ba0347b8af`.

### Historical measurement checks

The two stored tool observations were evaluated against their original pre-lift reference using the current displacement and jaw interpretation functions. These were separate historical calculations. They were never injected as fresh observations.

| Event | Jaw width (mm) | Effort (Nm) | XY error (mm) | Signed Z error (mm) | Co-motion error (mm) | Observed rise (mm) |
|---|---:|---:|---:|---:|---:|---:|
| 3715 | 1.1 | −0.383 | 3.9013 | +1.4435 | 4.1598 | 13.0370 |
| 3731 | 1.0 | −0.341 | 4.7876 | +1.3925 | 4.9860 | 12.9861 |

Both co-motion errors exceed the original 3 mm tolerance. Both are within the replay's 5 mm tolerance. The closed-jaw boundary is the requested opening plus `width_tol_m`. With a zero requested opening the first sample passes the original 1 mm width test. The second lies exactly on the closed boundary, giving `ambiguous_grasp` despite a measured load. Increasing the width tolerance to 1.2 mm makes **both** readings ambiguous. At 0.9 mm and 0.2 Nm both archived readings pass the contact test. This sensitivity check does not establish the present grasp or the suitability of these numbers for hardware.

## Regression coverage

- Both isolated discovery modes passed all 873 tests without skips. Discovery with the explicit project root took 149.186 seconds. After moving the operator tests out of the standard library name collision, plain discovery took 150.700 seconds. Optional tests used a local urllib3 2.5.0 wheel, a cached idna 3.22 wheel and the installed PiPER forward-kinematics source. The idna test now accepts an available offline 3.x wheel and pins its actual version. Optional fixtures are confined to the temporary copy.
- Parameter coverage included the 118 registered tools across 11 categories. Signature inspection found 583 named or forwarded inputs across those contracts. Static discovery does not establish that every argument combination is meaningful or that every tool is available on a given station.
- Simulated paired visual observations covered automatic three-frame resolution, operator and R confirmation with two frames, nested placement, rejected stale or contradictory samples, and blocked raw releases on replan. Successful continuation preserved the original closure and lift.
- Offline process verification rejected observer-only motion and repeated references to the same exposure. Tests covered interrupted actions and cross-job changes during and after sensor reads.
- New and legacy imports shared all 67 public relocated module identities. A wheel built without network access contained the new subpackages, package worker and web assets. Loading the extracted wheel registered all 118 tools. Dashboard JavaScript passed syntax, static element-ID and confirmation-state checks. These included a stale question, a changed step pair, a budget proposal and an accepted model report.

## Repeating the suite

In an isolated checkout with local dependencies available, run the following command from the project root.

```bash
./run.sh python -B -m unittest discover -s tests -t . -v
```

The optional wheel tests look in `.vendor/wheels` and the SDK comparison uses `.vendor/piper/piper_sdk/kinematics/piper_fk.py`. Without those optional fixtures the corresponding tests report skips. The original task database is unnecessary for the automated suite.
