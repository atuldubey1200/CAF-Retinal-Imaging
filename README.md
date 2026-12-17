# CAF retinal imaging software

CAF (Common Alignment Factor) processes paired reflectance/SLO and fluorescence TXT frames from a retinal imaging system. It converts frames to PNG, registers images, and calculates live fluorescence, displacement, CAF and AOS summaries. **The imaging system acquires and writes the frames separately; this GUI watches folders and processes files.** Optional Thorlabs control adjusts a lens-positioning stage.

The main program is `caf_live_alignment.py`. Its `APP_TITLE` identifies **v4.6.18**, including R2LP and BLOCK-CAF AutoLP. The introductory docstring also contains older v4.6.6 text; only one CAF main script is present. Execution enters `main()` and then `LiveApp().mainloop()`.

## Citation

If you use this software, the Common Alignment Factor (CAF) framework, or the retinal displacement analysis in your research, please cite the following preprint:

Dubey, A. K., Aguas, R. F. L., & Browne, A. W. (2026). **Dynamic Optical Stability in Two-Photon Ophthalmoscopy for Human In vivo Retinal Imaging using Common Alignment Factor Framework.** *arXiv*, 2612.25766.

📄 **Preprint:** [arXiv:2612.25766](https://arxiv.org/abs/2612.25766)  
📥 **Full-text PDF:** [Download PDF](https://arxiv.org/pdf/2612.25766)

<details>
<summary>BibTeX citation</summary>

```bibtex
@article{dubey2026dynamic,
  title = {Dynamic Optical Stability in Two-Photon Ophthalmoscopy for Human In vivo Retinal Imaging using Common Alignment Factor Framework},
  author = {Dubey, Atul Kumar and Aguas, Raphael Francis L. and Browne, Andrew W.},
  journal = {arXiv preprint arXiv:2612.25766},
  year = {2026},
  url = {https://arxiv.org/abs/2612.25766}
}
```

</details>

## Install and run (Windows)

This release includes the CAF GUI and installation files, but **excludes both Kinesis Python programs**. Image analysis runs without them. Optional lens control requires the original `kinesis_lp_controller.py`, obtained separately from the author: **keep it and `caf_live_alignment.py` in the same folder**. Keep the requirements files in that project folder too. Thorlabs Kinesis software is installed separately in Windows; its installation location is described below.

Install **64-bit Python 3.11**, including Tcl/Tk and the Windows Python launcher. Open PowerShell or Command Prompt **in this downloaded project folder**, then run:

```console
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m tkinter
.\.venv\Scripts\python.exe caf_live_alignment.py
```

Close the Tkinter test window before starting CAF. Activation is optional: these commands use the virtual environment directly. If `py` is unavailable, substitute your installed Python 3.11 executable for `py -3.11` when creating `.venv` (PowerShell requires `&` before a quoted executable path). If the Tkinter test fails, repair the Python installation's Tcl/Tk component; do not install `tkinter` through pip.

For image analysis alone, use this separate environment with only `requirements.txt` installed. Python.NET is intentionally excluded, so the optional controller import fails and the application continues without stage control. **If the controller can load, Start Live can home and move the stage even when all Auto-LP options are unchecked.** Read the hardware section before using a hardware-enabled environment.

| Import | Installable package | Purpose |
| --- | --- | --- |
| `numpy` | `numpy` | Arrays and numerical calculations |
| `cv2` | `opencv-python` | Image processing and registration |
| `PIL` | `pillow` | Image conversion and Tk image display |
| `matplotlib` | `matplotlib` | Embedded Tk plots |
| `tkinter` | Python's Tcl/Tk component | GUI; not a pip requirement |
| `kinesis_lp_controller` | Adjacent source file | Optional stage interface; not a pip package |

Standard-library modules are excluded from the requirements. No original dependency or packaging file was present. Requirements are unpinned because minimum supported versions have not been established. Recorded test versions below describe one smoke-test environment, not minimum requirements or scientific validation.

## Input data and processing workflow

Each `.txt` frame should contain a nonempty, rectangular, whitespace-delimited **2D numeric matrix** readable by `numpy.loadtxt`. Use corresponding SLO and fluorescence frame dimensions and acquisition order. Headers and comma-separated tables are not the intended input. The code also attempts to reshape 1D arrays, but arbitrary flattened dimensions are not reliably supported.

Use a session folder with exactly one matching immediate subfolder per channel:

```text
session/
  SLO/
    frame001.txt
    frame002.txt
  FLUO/
    frame001.txt
    frame002.txt
```

The search is not recursive. A reflectance directory name contains `slo` or `ref`, and a fluorescence name contains `fluo` or `fluor`, ignoring case. Multiple matches select the first filesystem result. Within each channel, filenames are naturally sorted and converted to sequential PNG numbers. Pairing uses those numbers, **not timestamps or matching source filenames**; the channel streams must correspond in order. A file is read once size and modification time are unchanged between polls (default interval: 700 ms).

1. Under **Folders**, use **Browse…** beside **Session Root (auto-discovers SLO/FLUO):** to select the parent session folder shown above.
2. Set **Output Root (creates SLO / FLUO / aligned_*):** to a new, empty folder separate from the session, preferably outside the repository.
3. Before clicking **Start Live**, click **Open Live Mean Window** and **Open Live AOS Window**. **Keep both live windows open throughout processing.** CAF/AOS calculations require the AOS window to remain open; the Mean window displays live signal and displacement plots.
4. In an image-analysis-only environment, leave the motor options off and click **Start Live**. Existing stable files and newly arriving files are processed. A suitable SLO registration reference is selected automatically. Summary images update every 10 accepted frames by default; CAF can initially be unavailable until sufficient data and a valid AOS estimate exist.
5. Click **Stop** to stop processing.

Start Live creates output folders and CSV headers, attempts optional stage initialization, resets processing state, then starts polling and registration. An SLO-derived affine ECC transform, with phase-correlation fallback, is applied to both channels. Accepted frames contribute to summaries and CAF. The current default **Disable blink/NCC/rot/shift/scale gates (register all)** is checked; review this for your experiment. Experimental calculations and defaults have not been changed for release.

### Outputs

Everything is written beneath **Output Root**:

- `SLO/`, `FLUO/`: numbered PNGs and `mapping.csv` files linking input filenames to output numbers.
- `aligned_SLO/`, `aligned_FLUO/`, `aligned_SLO_16bit/`, `aligned_FLUO_16bit/`: registered images, subject to save settings. The 16-bit files are rescaled converted images, not preserved raw acquisition precision.
- `SLO_mean.png`, `SLO_median.png`, `SLO_std.png` and corresponding `FLUO_*.png` summaries.
- `FLUO_blocks/`: block mean and standard-deviation PNGs (30 accepted frames per block by default).
- `live_transforms_and_metrics.csv`, `mean_signal_live.csv`, `lp_mean_signal_live.csv`, `mean_signal_live_normalized.csv`, `displacement_results_live.csv`, `fM_live.csv`, `gM_live.csv`, `alpha_values.csv`, `sigma_values.csv`, `CAF_live.csv`, `AOS_live.csv`, `L2_live.csv`: transforms and quantitative results.
- `R2LP_time_sweep.csv`, `AutoLP_LensMove_Commands.csv`, `AutoLP_LensMove_SamplesUsed.csv`: motor-related logs; these may contain only headers when features are inactive.

Use a fresh output folder per run: CSVs may be appended, existing PNG numbers affect indexing, and summary images are overwritten. Closing the AOS window suspends CAF calculations. **Stop** stops processing and worker threads; it does not issue a vendor emergency-stop or disconnect command.

## Retinal displacement analysis (x − x₀)

`retinal_displacement.py` calculates horizontal peak-position displacement relative to a user-selected reference image.

Each image is converted to 8-bit grayscale, and pixel intensities are summed down each column. The column with the highest summed intensity defines **x**; the corresponding peak in the reference image defines **x₀**. The reported displacement is **x − x₀, in pixels**.

### Run displacement analysis

Uses NumPy, Pillow, Matplotlib, and Tkinter, already covered by the installation instructions above. No additional Python packages are required.

```console
.\.venv\Scripts\python.exe retinal_displacement.py
```

1. In **Select Folder with 120 PNG Images**, choose the folder containing your input PNG frames.
2. In **Select Reference Image**, choose the reference PNG.
3. The program calculates displacement for each frame and displays a plot with a dashed red line showing the mean signed displacement.

### Displacement outputs

Both files are saved in the selected input folder:

- `displacement_results_120.csv` — columns `Frame` and `x_minus_x0`.
- `displacement_plot_with_average.png` — displacement plot with its mean line.

### Input and interpretation notes

- The program processes every file ending in lowercase `.png` in the selected folder. Despite the dialog and CSV names, it does not require exactly 120 frames. Select a nonempty folder containing only input frames.
- Files are sorted alphabetically. Use zero-padded names such as `frame001.png`, `frame002.png`, and `frame010.png` to preserve frame order.
- Use images with consistent dimensions and spatial sampling. Results are in pixels; the program does not convert them to micrometres.
- This measures the position of the intensity-projection peak. Changes in image intensity or structure can shift that peak independently of retinal motion.
- Existing output files are overwritten. **Move the generated plot out of the input folder before rerunning**, because otherwise it will also be processed as an input PNG.

## Optional Thorlabs stage control

The original `kinesis_lp_controller.py`, inspected locally but **not included in this repository**, uses **Python.NET** (`import clr`) to load Thorlabs .NET assemblies and import `System.Decimal`. Obtain that original module separately from the author for automatic lens positioning; installing `requirements-hardware.txt` alone does not provide it. Do not install the unrelated `clr` package. Keep the controller beside `caf_live_alignment.py`. The following hardware details describe that inspected original module.

1. Download Kinesis and the appropriate device drivers from the official [Thorlabs Motion Control software page](https://www.thorlabs.com/software-pages/Motion_Control). Match Kinesis and Python architecture (64-bit for the installation above), and install the runtime prerequisites specified by the vendor installer. The [Thorlabs Kinesis guide](https://media.thorlabs.com/contentassets/5f57e82e38004e2aa5dfd0071bcf0732/kinesis_with_c_quick_start_guide.pdf) explains build selection.
2. The unchanged controller expects these absolute paths:

   ```text
   C:\Program Files\Thorlabs\Kinesis\Thorlabs.MotionControl.DeviceManagerCLI.dll
   C:\Program Files\Thorlabs\Kinesis\Thorlabs.MotionControl.KCube.StepperMotorCLI.dll
   ```

   Install Kinesis there. A custom location requires the hardware user to adjust the two `clr.AddReference(...)` paths in their local controller copy. Keep the complete vendor installation and dependencies; do not publish vendor DLLs with this repository.
3. Install all Python dependencies into the same environment used for CAF:

   ```console
   .\.venv\Scripts\python.exe -m pip install -r requirements-hardware.txt
   ```

4. In your local `caf_live_alignment.py`, set `SERIAL` inside `LiveApp._init_kinesis_lp()` to the actual controller serial number. The distributed experiment setting is `26001381`. There is no serial field or command-line option in the CAF GUI. This release preparation has not changed the setting.
5. Before pressing **Start Live**, verify the stage/controller configuration and travel limits. The code uses `KCubeStepper`, clamps position to **0–10 mm**, and converts GUI LP in cm with **1 cm = 10 mm**. These are experiment-specific settings, not generic motor limits.

The source does **not** explicitly select a .NET version/runtime or check processor architecture. Python.NET normally defaults to .NET Framework on Windows; consult its [runtime documentation](https://pythonnet.github.io/pythonnet/python.html#loading-a-runtime) for prerequisites. No specific .NET/Kinesis version or physical hardware configuration was validated for this release. DLL load errors require checking Kinesis dependencies, runtime and matching architecture; pip alone does not install them.

### Exactly when the stage can move

Opening CAF imports the controller and loads assemblies if available, but does not instantiate, connect to, or home a stage. **Start Live**, after valid folder selections and output setup, calls `_init_kinesis_lp()` regardless of Auto-LP checkboxes, before polling and even before clipping settings finish validation.

If no controller instance is initialized, `connect_and_home()` builds the device list, creates the K-Cube object, connects, loads motor configuration, starts polling at 250 ms, enables the device, and calls `Home(60000)`. Start Live then attempts a move to the LP reference, initially **0.00 cm (0 mm)**. An already initialized instance is reused without that initial homing call, but the reference move is still requested. Failed initialization can be retried by subsequent movement/Auto-LP paths.

When enabled, **Auto LP (Kinesis, min |ΔLP|)**, **Fluorescence Auto-LP (pre-alignment)** and **R2LP Time Sweep Auto-LP (starts on 1st frame)** can request further movement. **Set LP reference** reads an already initialized stage; it does not initialize or home one.

Do not run `kinesis_lp_controller.py` as a setup test: its standalone entry point connects, homes, and moves to **5 mm**. `kinesis_lens_cycle_gui.py` is an independent motor experiment, not a CAF dependency or part of this launch workflow.

## Validation and release contents

Windows validation on 2026-11-27 used 64-bit Python **3.11.18** in an existing Conda environment, with **numpy 2.4.6**, **opencv-python 5.1.0.95**, **pillow 13.0.0** and **matplotlib 3.11.2**. All three source files compiled without running their standalone entry points. The unchanged CAF GUI opened with both plot windows and processed 12 synthetic 64 x 64 frame pairs through Start Live/Stop. Converted and registered PNGs, summary images and CAF CSV rows were verified. Python.NET was absent and the controller unavailable, so no hardware connection or motion was possible. Matplotlib emitted single-point axis-limit warnings during initial plotting; processing completed.

The clean Python.org/`py` virtual-environment installation recipe has not been executed on a fresh computer. Participant data, long acquisitions, scientific accuracy, Python.NET/Thorlabs assembly loading, homing and physical motion remain unverified by these checks. Unpinned requirements are not a frozen reproduction of the test environment.

This GitHub release contains seven files:

```text
caf_live_alignment.py
retinal_displacement.py
LICENSE
README.md
requirements.txt
requirements-hardware.txt
.gitignore
```

`.gitignore` permits only these root files and excludes everything else by default, including both Kinesis Python files, participant/session data, outputs, virtual environments, caches and vendor binaries. No local files are deleted. Add future documentation or approved synthetic examples explicitly to the allowlist. Ignore rules do not remove already tracked files; review the file list before making the repository public.

## Author

**Atul Kumar Dubey, Ph.D.**  
Beckman Postdoctoral Fellow  
University of California, Irvine (UCI)  
UCI: [atulkumd@hs.uci.edu](mailto:atulkumd@hs.uci.edu)  
Gmail: [atuldubey413@gmail.com](mailto:atuldubey413@gmail.com)
