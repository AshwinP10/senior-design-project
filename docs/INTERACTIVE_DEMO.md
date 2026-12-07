# Interactive demo: setup and controls

This is a live Box2D simulation controlled by the bundled November imitation + PPO policy. Audience members choose a shot before running it. No TACC login, GPU, robot hardware, or retraining is required. Use a local desktop with Python 3.11 and Git.

## Windows setup (PowerShell)

```powershell
git clone https://github.com/AshwinP10/senior-design-project.git
cd senior-design-project
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install torch --index-url https://download.pytorch.org/whl/cpu
.\.venv\Scripts\python.exe -m pip install -r requirements-viewer.in
.\demo_interactive.bat
```

For an existing clone, run `git pull --ff-only` from the repository first. Preserve any local edits if Git reports a conflict. The launcher prefers this repository's `.venv`, then an activated virtual/Conda environment, then Anaconda in your user directory, then Python on PATH.

## Linux / macOS setup

```sh
git clone https://github.com/AshwinP10/senior-design-project.git
cd senior-design-project
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install torch
python -m pip install -r requirements-viewer.in
python -m scripts.demo_interactive
```

Run module commands from the repository root. This viewer needs a graphical desktop; an ordinary headless SSH session cannot display its window. These instructions use the dedicated viewer dependencies; installing the full robot project with `pip install -e .` is unnecessary.

## Present a shot

1. The window opens paused. Select **Puck**, **Paddle**, or **Blocks**, then click inside the green placement region. Up to three blocks are supported. Existing blocks can be dragged; right-click removes a block.
2. Select **Direction**, then click toward where the incoming puck should travel. Use **Slower / Faster** to change speed (0.1 to 2.0 m/s).
3. Click **Play / Pause**, or press Space. The policy now controls the paddle. Goals and failures are shown from the actual simulation.
4. **Replay** (R) repeats the same initial layout and velocity. **Edit setup** (E) returns to those starting positions. **Random setup** (N) creates a fresh editable shot. **Clear blocks** removes all obstacles.
5. Press Q or Esc to exit. Keys 1/2/3/4 select Puck/Paddle/Blocks/Direction.

Placement is restricted to the simulator's supported regions; overlapping pieces are rejected. Arbitrary custom shots can be impossible or outside the training distribution. The on-screen tally is for audience-selected shots, not a benchmark success rate. This is a planar simulation, not a demonstration of physical UR5e operation.

## Model and validation

The default checkpoint is tracked in Git at `models/tacc-2026-11/imitation-hints/Imitation_plus_PPO/`. Keep `policy.zip`, `vecnormalize.pkl`, and `manifest.json` together. The policy uses geometric hint observations and the saved observation normalization. To select another compatible model:

```sh
python -m scripts.demo_interactive --rl-run path/to/model-directory
```

The existing evaluation is in `results/tacc/imitation-hints/report/summary.md`; custom demo attempts do not replace that evaluation. Validation on the development Windows machine passed all 27 tests:

```sh
python -m unittest tests.test_demo_interactive tests.test_precision_striker -v
```

The tests cover exact setup/reset/replay behavior, placement rejection, empty obstacle layouts, rendering dimensions, and existing physics/scoring rules. The GUI was launched on Windows; other operating systems have not been visually verified.

## Troubleshooting

- **Window does not open / OpenCV GUI error:** use `requirements-viewer.in`, not the headless requirements. If both OpenCV variants were installed, uninstall `opencv-python` and `opencv-python-headless`, then reinstall `requirements-viewer.in`.
- **Missing module:** install dependencies with the same Python executable that launches the viewer. On Windows, explicitly running `.\.venv\Scripts\python.exe -m scripts.demo_interactive` avoids interpreter ambiguity.
- **Missing checkpoint:** verify you cloned the latest repository and retained the model directory above.
- **Box2D installation fails:** use Python 3.11 in a fresh environment; other Python versions/platforms may need build tools if no wheel is available.
- **Model-load warnings about `clip_range` / `lr_schedule`:** these were observed with the bundled checkpoint on the development machine, where inference and replay tests passed. They concern saved training functions; a traceback or a missing policy is a different error and should not be ignored.
