# stereotaxic-probe-tracking

Camera-guided probe tracking research, for **phantoms and models only**. Design: see
`Camera-guided_probe_tracking_design_notes_current.txt`.

## Status

Roadmap steps 1 (multi-camera calibration), 2 (startup check, table monitoring) and 3
(MRI-to-camera registration) run
**in simulation only**. No real camera driver
yet. Probe tracking is not built.

## Run

    pip install -r requirements.txt
    python -m pytest
    python -m probetrack.demo     # six simulated cameras, several minutes
    python -m probetrack.demo_registration   # run after the line above

## Layout

| File | Purpose |
|---|---|
| `probetrack/cameras.py` | Camera interface and discovery |
| `probetrack/targets.py` | Marker targets and detection |
| `probetrack/intrinsics.py` | Lens calibration per serial number |
| `probetrack/extrinsics.py` | Joint solve of all cameras, per-camera errors |
| `probetrack/mri.py` | Marker spheres and head surface direction in the MRI |
| `probetrack/dots.py` | Skull dot detection and triangulation |
| `probetrack/registration.py` | Label-free matching, orientation check, target error |
| `probetrack/simulate_head.py` | Phantom head: MRI volume and camera images |
| `probetrack/simulate.py` | Rendered test images with known truth |
| `probetrack/table.py` | Table pose from all cameras |
| `probetrack/startup.py` | Startup gate: moved camera or target, missing views |
| `probetrack/monitor.py` | Freeze on table movement, surgeon decision, event log |
| `probetrack/demo.py` | End-to-end simulated run |

## Assumptions to replace

- Skull markers: white 3 mm dot on a black 5 mm disc (no ID), 3 mm MRI sphere centered 2 mm
  below the disc face. The simulated MRI has 1 mm voxels and no geometric distortion.
- Head-frame reference markers from the design notes are not yet used.
- Camera: Basler a2A4504-18umBAS (20 MP, 2.74 um pixels, USB3) with a 25 mm C-mount lens such
  as the Kowa LM25FC24M. Not yet bought or tested.
- Halo 1067 mm above the table origin, 600 mm radius (about 1.22 m to the work area).
- Depth of field at f/8 is roughly 0.2 m. The simulation does not model defocus.
- Seven table targets (2x2 markers, 20 mm), three table placements at different heights.
- The solve works from one placement; three are used in the demo for better geometry.
- The shared frame is the origin target during the first capture.
