# stereotaxic-probe-tracking

Camera-guided probe tracking research, for **phantoms and models only**. Design: see
`Camera-guided_probe_tracking_design_notes_current.txt`.

## Status

Roadmap step 1, multi-camera calibration, runs **in simulation only**. No real camera driver
yet. The startup checks, table monitoring, registration and tracking are not built.

## Run

    pip install -r requirements.txt
    python -m pytest
    python -m probetrack.demo     # six simulated cameras, about 3 minutes

## Layout

| File | Purpose |
|---|---|
| `probetrack/cameras.py` | Camera interface and discovery |
| `probetrack/targets.py` | Marker targets and detection |
| `probetrack/intrinsics.py` | Lens calibration per serial number |
| `probetrack/extrinsics.py` | Joint solve of all cameras, per-camera errors |
| `probetrack/simulate.py` | Rendered test images with known truth |
| `probetrack/demo.py` | End-to-end simulated run |

## Assumptions to replace

- 5 MP cameras, 16 mm lenses, halo 1067 mm above the table origin, 600 mm radius.
- Seven table targets (2x2 markers, 20 mm), three table placements at different heights.
- The solve works from one placement; three are used in the demo for better geometry.
- The shared frame is the origin target during the first capture.
