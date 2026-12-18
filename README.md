![TissueAlign Pro](banner.jpeg)
# TissueAlign Pro

Interactive full-resolution 2D image registration web application for consecutive tissue sections (`.ome.tiff`, `.tif`/`.tiff`, `.png`, `.jpg`), built with a **FastAPI + `tifffile` + OpenCV** backend and a browser-based UI.

Users inspect side-by-side orientation, rotate and scale the moving ("top") section, zoom and drag to fine-tune X/Y overlap, and export:
- Full-resolution warped `.ome.tiff` (preserving dimensions, channel axes, and OME physical pixel size metadata when available)
- Overlapped preview `.png`
- QuPath-compatible 3×3 affine transformation matrix JSON (including a Groovy snippet)

---

## Repository Structure

```text
tissue_align_pro/
├── app.py              # FastAPI backend (OME-TIFF I/O, full-res warping, matrix export)
├── index.html          # Browser UI (side-by-side view, rotation, scale, zoom/drag, export)
├── requirements.txt    # Python dependencies
├── start_windows.bat   # Optional Windows one-click launcher
└── README.md
```

---

## Local Installation & Running on `localhost`

### 1. Clone and enter the directory
```bash
git clone <your-repo-url>
cd tissue_align_pro
```

### 2. Create an isolated Python environment
Using `conda` / `mamba`:
```bash
conda create -n tissuealign python=3.11 -y
conda activate tissuealign
```

Or using `venv`:
```bash
python3 -m venv .venv
source .venv/bin/activate        # Linux / macOS
# .venv\Scripts\activate         # Windows PowerShell
```

### 3. Install dependencies
```bash
pip install -r requirements.txt
```

### 4. Start the server on `localhost`
```bash
uvicorn app:app --host 127.0.0.1 --port 8000
```
Open **`http://localhost:8000`** in your browser.

*(On Windows, you can also double-click `start_windows.bat` if included.)*

---

## Running on a Headless HPC Node (via SSH Tunnel / MobaXterm)

Because full-resolution `.ome.tiff` processing happens on the server and the UI runs in your local browser, **SSH local port forwarding** is recommended over X11 forwarding.

### 1. Launch `uvicorn` on the HPC node
In your HPC terminal (ideally inside a `tmux`/`screen` session or an interactive compute allocation with enough RAM for your largest section):
```bash
cd /path/to/tissue_align_pro
uvicorn app:app --host 127.0.0.1 --port 8421
```
- If port `8421` (or `8000`) is already in use, pick another free port (e.g., a port derived from your `SLURM_JOB_ID` or UID).
- Keep this terminal running while you work.

### 2. Forward the port from your local machine
Open a **separate** local terminal (PowerShell, Command Prompt, or MobaXterm local tab) outside the SSH session:
```bash
ssh -L 8421:127.0.0.1:8421 <username>@<hpc-login-node>
```
- **MobaXterm GUI alternative:** **Tunneling → New SSH tunnel** → Local port `8421`, Remote server `<hpc-login-node>`, Remote port `8421`.
- **Compute node behind a login node:** Start `uvicorn` with `--host 0.0.0.0 --port <PORT>` on `<compute-node>`, then run:
  ```bash
  ssh -L <PORT>:<compute-node>:<PORT> <username>@<hpc-login-node>
  ```

### 3. Open the UI locally
Navigate to **`http://localhost:8421`** (or your chosen local port) in your desktop browser.

---

## HPC Notes & Caveats

- **Temp storage (`WORKSPACE`):** `app.py` currently writes session files under `tempfile.gettempdir()`. On HPC nodes with small `/tmp` quotas, point `WORKSPACE` to a scratch or project directory with sufficient space.
- **Session state:** Sessions are stored in memory (`SESSIONS`), so run a single `uvicorn` worker (`--workers 1`) unless you add persistent session storage.
- **Data governance:** Keep unpublished, clinical, or restricted tissue sections inside approved institutional/HPC enclaves.
- **Multi-dimensional TIFFs:** 4D stacks currently take the first Z/T slice for 2D registration; verify `axes` and channel ordering (`CYX` vs `YXC`) on your exports.
