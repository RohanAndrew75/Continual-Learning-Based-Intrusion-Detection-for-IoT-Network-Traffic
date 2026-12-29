"""NIDS LAB control dashboard for the existing Phase 2 pipeline."""
from __future__ import annotations
import json, os, queue, re, shlex, subprocess, sys, threading
from datetime import datetime
from pathlib import Path
import pandas as pd
import streamlit as st
try:
    from streamlit_autorefresh import st_autorefresh
except ImportError:
    st_autorefresh = None

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from inference.checkpoint_utils import (
    CheckpointCompatibilityError,
    DEFAULT_CGAN_DIR,
    DEFAULT_MLP_CHECKPOINT,
    check_cgan_checkpoints_availability,
    discover_mlp_checkpoints,
    inspect_mlp_checkpoint,
    load_experiment_spec,
)

DEFAULT_MANIFEST = "stage_manifest.json"
DEFAULT_FEATURE_FILE = "src/datasets/top_30_features.json"
STAGE_LINE = re.compile(r"\[stage\s+(\d+)\s*/\s*(\d+)\]\s+New attack:\s*(.+)", re.I)
ACTIVITY_LINE = re.compile(r"\[monitor\]\s+activity=(.+)", re.I)
COMPLETE_LINE = re.compile(r"\[monitor\]\s+stage_complete=(\d+)", re.I)
DEMO_PHASE_LINE = re.compile(r"\[demo\]\s+phase=(.+)", re.I)
DEMO_STAGE_LINE = re.compile(r"\[demo\]\s+stage=(\d+)\s*/\s*(\d+)\s*\|\s*(.+)", re.I)
DEMO_REPORT_LINE = re.compile(r"\[demo\]\s+report_path=(.+)", re.I)


def format_classification_report_percentages(report_text: str) -> str:
    """Format sklearn's fractional rate fields for display without changing JSON."""
    def replace_rate(match: re.Match[str]) -> str:
        return f"{float(match.group(0)):.2%}"

    # sklearn formats precision/recall/F1 as values from 0.0000 through 1.0000;
    # support remains an integer and therefore is left intact.
    return re.sub(r"(?<!\d)(?:0|1)\.\d+(?!\d)", replace_rate, report_text)

CLI_OPTIONS = {
    "--seen_cap_total": "Maximum rows in each stage's sliding-window training pool.",
    "--seen_cap_per_class": "Maximum retained rows per class in the stage training pool.",
    "--unseen_cap": "Maximum new-attack rows used to train the CGAN.",
    "--test_cap_per_class": "Maximum rows per class in cumulative evaluation.",
    "--mlp_epochs": "Classifier epochs for each stage.",
    "--gan_epochs": "CGAN epochs for each stage.",
    "--ppo_steps": "PPO adaptation steps allocated to each stage.",
    "--reward_beta": "Sample-efficiency penalty weight used in the PPO reward.",
    "--reward_lambda_mode": "Reward class weighting: uniform, attack_priority, or benign_priority.",
    "--seed": "Random seed for reproducible experiments.",
    "--run_dir": "Existing/new output directory; reuse it to resume a prior run.",
    "--run_cgan_diagnostics": "Run CGAN diagnostics after each stage (flag; no value).",
    "--run_rl_diagnostics": "Write reinforcement-learning diagnostics after each stage (flag; no value).",
    "--no-resume": "Disable automatic resume from a compatible existing run directory (flag; no value).",
}
VALUELESS_FLAGS = {"--run_cgan_diagnostics", "--run_rl_diagnostics", "--no-resume"}


def initialise():
    defaults = {
        "process": None,
        "output": queue.Queue(),
        "logs": [],
        "started_at": None,
        "command": None,
        "total_stages": None,
        "demo_process": None,
        "demo_output": queue.Queue(),
        "demo_logs": [],
        "demo_started_at": None,
        "demo_command": None,
        "demo_report_path": None,
    }
    for key, value in defaults.items():
        st.session_state.setdefault(key, value)


def running():
    return st.session_state.process is not None and st.session_state.process.poll() is None


def demo_running():
    return st.session_state.demo_process is not None and st.session_state.demo_process.poll() is None


def capture(process, sink):
    for line in iter(process.stdout.readline, ""):
        sink.put(line.rstrip())
    process.stdout.close()


def drain():
    while True:
        try:
            st.session_state.logs.append(st.session_state.output.get_nowait())
        except queue.Empty:
            return


def drain_demo():
    while True:
        try:
            st.session_state.demo_logs.append(st.session_state.demo_output.get_nowait())
        except queue.Empty:
            return


def manifest_total(path):
    try:
        return len(json.loads((ROOT / path).read_text(encoding="utf-8")).get("stages", [])) or None
    except (OSError, ValueError, TypeError):
        return None


def launch(args, manifest):
    command = [sys.executable, "-u", *args]
    process = subprocess.Popen(
        command,
        cwd=ROOT,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        bufsize=1,
        creationflags=getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0),
    )
    st.session_state.process = process
    st.session_state.output = queue.Queue()
    st.session_state.logs = []
    st.session_state.started_at = datetime.now()
    st.session_state.command = command
    st.session_state.total_stages = manifest_total(manifest)
    threading.Thread(target=capture, args=(process, st.session_state.output), daemon=True).start()


def launch_demo(args):
    command = [sys.executable, "-u", *args]
    process = subprocess.Popen(
        command,
        cwd=ROOT,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        bufsize=1,
        creationflags=getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0),
    )
    st.session_state.demo_process = process
    st.session_state.demo_output = queue.Queue()
    st.session_state.demo_logs = []
    st.session_state.demo_started_at = datetime.now()
    st.session_state.demo_command = command
    st.session_state.demo_report_path = None
    threading.Thread(target=capture, args=(process, st.session_state.demo_output), daemon=True).start()


def snapshot():
    total = st.session_state.total_stages
    current = None
    attack = "Waiting for a stage event"
    activity = "Starting pipeline"
    completed = 0
    for line in st.session_state.logs:
        if match := STAGE_LINE.search(line):
            current, total, attack = int(match.group(1)), int(match.group(2)), match.group(3).strip()
            completed = max(completed, current - 1)
        elif match := ACTIVITY_LINE.search(line):
            activity = match.group(1).strip()
        elif match := COMPLETE_LINE.search(line):
            completed = max(completed, int(match.group(1)))
    if not running() and st.session_state.process is not None and st.session_state.process.poll() == 0 and total:
        completed, current, activity = total, total, "Run completed"
    return {"total": total, "current": current, "attack": attack, "activity": activity, "completed": completed}


def demo_snapshot():
    phase = "Waiting to start"
    stage_cur = 0
    stage_tot = 19
    stage_detail = "—"
    report_path = st.session_state.demo_report_path
    for line in st.session_state.demo_logs:
        if match := DEMO_PHASE_LINE.search(line):
            phase = match.group(1).strip()
        elif match := DEMO_STAGE_LINE.search(line):
            stage_cur, stage_tot, stage_detail = int(match.group(1)), int(match.group(2)), match.group(3).strip()
        elif match := DEMO_REPORT_LINE.search(line):
            report_path = match.group(1).strip()
            st.session_state.demo_report_path = report_path
    if not demo_running() and st.session_state.demo_process is not None:
        if st.session_state.demo_process.poll() == 0:
            phase = "Synthetic inference completed"
        else:
            phase = f"Exited with error ({st.session_state.demo_process.poll()})"
    return {
        "phase": phase,
        "stage_cur": stage_cur,
        "stage_tot": stage_tot,
        "stage_detail": stage_detail,
        "report_path": report_path,
    }


def elapsed():
    return "—" if not st.session_state.started_at else str(datetime.now() - st.session_state.started_at).split(".")[0]


def demo_elapsed():
    return "—" if not st.session_state.demo_started_at else str(datetime.now() - st.session_state.demo_started_at).split(".")[0]


def status(path):
    return "Available" if (ROOT / path).exists() else "Not found"


def card(col, label, value, tone=""):
    col.markdown(f'<div class="card"><span>{label}</span><strong class="{tone}">{value}</strong></div>', unsafe_allow_html=True)


def theme():
    st.markdown("""<style>.stApp{background:#07111f;color:#dce8f4}.block-container{max-width:1280px;padding-top:2.2rem;padding-bottom:3rem}[data-testid="stSidebar"]{background:#0b1828}.hero,.card{background:#0d1b2b;border:1px solid #193d55;border-radius:12px;padding:1.1rem}.hero{background:linear-gradient(110deg,#0e2439,#0b1727)}.eyebrow{color:#32c7c0;font-weight:700;letter-spacing:.12em;font-size:.75rem;text-transform:uppercase}.card span{display:block;color:#8eacc3;font-size:.82rem;margin-bottom:.35rem}.card strong{color:#eaf6ff;font-size:1.25rem}.ok{color:#32c7c0!important}.warn{color:#ffc66d!important}.stage-title{font-size:2.25rem;font-weight:700;color:#eaf6ff;margin:.25rem 0}.stage-subtitle{color:#9db5c9}.completion-row{display:flex;gap:5px;margin:.75rem 0}.stage-dot{height:10px;flex:1;border-radius:99px;background:#273746}.done{background:#18a957}.active{background:#21c7c0}.stButton>button[kind="primary"]{background:#087e8b;border-color:#20b9c4}textarea{scrollbar-width:thin;scrollbar-color:#32c7c0 #0b1828}textarea::-webkit-scrollbar{width:7px}textarea::-webkit-scrollbar-track{background:#0b1828}textarea::-webkit-scrollbar-thumb{background:#32c7c0;border-radius:8px}</style>""", unsafe_allow_html=True)


def overview():
    st.markdown('<div class="hero"><div class="eyebrow">Research operations console</div><h1>NIDS LAB</h1><p>Continual Learning Network Intrusion Detection · Phase 2</p></div>', unsafe_allow_html=True)
    a, b, c = st.columns(3)
    card(a, "Pipeline entry point", status(Path("src/main2.py")), "ok" if (ROOT / "src/main2.py").exists() else "warn")
    card(b, "Stage manifest", status(Path(DEFAULT_MANIFEST)), "ok" if (ROOT / DEFAULT_MANIFEST).exists() else "warn")
    card(c, "Top30 feature list", status(Path(DEFAULT_FEATURE_FILE)), "ok" if (ROOT / DEFAULT_FEATURE_FILE).exists() else "warn")
    st.subheader("Research pipeline")
    st.markdown("**Data preparation** → **Top30 feature selection** → **CGAN generation** → **PPO-guided replay** → **Cumulative evaluation**")
    st.info("This dashboard starts and observes the existing pipeline only; it does not alter model training behavior.")


def setup():
    st.title("Experiment Setup")
    st.caption("Controls are limited to the confirmed `main2.py` interface.")
    mode = st.selectbox("Feature selection mode", ["baseline", "top30"], format_func=lambda item: "Top30 — Mutual Information-selected features" if item == "top30" else "Default / baseline — all available Phase 2 features")
    manifest = st.text_input("Stage manifest", DEFAULT_MANIFEST)
    uses_feature_file = mode == "top30"
    features = st.text_input("Feature-selection file", DEFAULT_FEATURE_FILE, disabled=not uses_feature_file, help="Not used for the baseline mode, which uses all available Phase 2 features.")
    if not uses_feature_file:
        st.caption("Baseline mode uses all available Phase 2 features; no feature-selection JSON is passed to `main2.py`.")
    st.subheader("Additional verified CLI options")
    selected_options = st.multiselect("Options to include", list(CLI_OPTIONS), format_func=lambda item: f"{item} — {CLI_OPTIONS[item]}")
    option_args = []
    for option in selected_options:
        st.caption(f"`{option}` — {CLI_OPTIONS[option]}")
        if option in VALUELESS_FLAGS:
            option_args.append(option)
        else:
            value = st.text_input(f"Value for {option}", key=f"value_{option}")
            if value.strip():
                option_args.extend([option, value.strip()])
    extra = st.text_area("Other verified CLI arguments (optional)", placeholder="Example: --max_gen 10 --max_rep 10", height=90)
    args = ["src/main2.py", "--stage_manifest", manifest, "--feature_mode", mode]
    if uses_feature_file:
        args.extend(["--feature_selection_file", features])
    args.extend(option_args)
    parse_error = None
    if extra.strip():
        try:
            args.extend(shlex.split(extra, posix=os.name != "nt"))
        except ValueError as error:
            parse_error = str(error)
    st.code(subprocess.list2cmdline([sys.executable, "-u", *args]), language="batch")
    required = ["src/main2.py", manifest] + ([features] if uses_feature_file else [])
    missing = [item for item in required if not (ROOT / item).exists()]
    if parse_error:
        st.error(parse_error)
    elif missing:
        st.warning("Missing required files: " + ", ".join(f"`{item}`" for item in missing))
    else:
        st.success("Required pipeline files are present.")
    if running():
        st.warning("A run is already active. See Live Monitor.")
    elif st.button("Launch existing pipeline", type="primary", disabled=bool(missing or parse_error)):
        launch(args, manifest)
        st.rerun()


def monitor():
    drain()
    if running() and st_autorefresh is not None:
        st_autorefresh(interval=2000, limit=None, key="nids-live-monitor-refresh")
    data = snapshot()
    total, current, completed = data["total"], data["current"], data["completed"]
    process = st.session_state.process
    run_status = "Not started" if process is None else "Running" if running() else f"Exited ({process.poll()})"
    st.title("Live Training Monitor")
    with st.container(border=True):
        a, b = st.columns([3, 1])
        a.markdown("<div class='eyebrow'>Training progress</div>", unsafe_allow_html=True)
        b.markdown(f"<div class='eyebrow'>{run_status}</div>", unsafe_allow_html=True)
        if total:
            progress = min(max((current or completed) / total, 0.0), 1.0)
            st.markdown(f"<div class='stage-title'>Stage {current or 0} / {total}</div>", unsafe_allow_html=True)
            st.progress(progress, text=f"{progress:.1%} of stages reached")
        else:
            st.markdown("<div class='stage-title'>Awaiting stage manifest</div>", unsafe_allow_html=True)
            st.progress(0, text="No stage event received yet")
        c1, c2 = st.columns(2)
        card(c1, "Completed stages", f"{completed} / {total or '—'}")
        card(c2, "Current attack", str(data["attack"]))
        c3, c4 = st.columns(2)
        card(c3, "Current activity", str(data["activity"]))
        card(c4, "Elapsed time", elapsed(), "ok" if running() else "")
        if total:
            dots = []
            for index in range(1, total + 1):
                dots.append(f'<span class="stage-dot {"done" if index <= completed else "active" if index == current and running() else ""}"></span>')
            st.markdown("<div class='stage-subtitle'>Stage completion</div><div class='completion-row'>" + "".join(dots) + "</div>", unsafe_allow_html=True)
    if st.session_state.command:
        with st.expander("Launched command"):
            st.code(subprocess.list2cmdline(st.session_state.command), language="batch")
    st.subheader("Pipeline log")
    st.text_area("Live process output", "\n".join(st.session_state.logs[-400:]) or "No process output captured yet.", height=360, disabled=True, label_visibility="collapsed")
    left, right = st.columns(2)
    if left.button("Refresh now"):
        st.rerun()
    if right.button("Stop pipeline", disabled=not running()):
        process.terminate()
        st.rerun()
    if running() and st_autorefresh is None:
        st.caption("Automatic refresh is unavailable until the dashboard dependencies are installed; use Refresh now.")


PRIMARY_CHART_FILES = {
    "ppo": ("ppo_episode_returns.csv", ["episode", "episodic_return"]),
    "heldout": ("heldout_metrics.csv", ["stage", "accuracy", "macro_f1"]),
    "stage": ("stage_metrics.csv", ["stage", "macro_f1", "fpr"]),
}


def _primary_metric_files(filename: str) -> list[Path]:
    """Find named primary-run metrics while excluding all synthetic demo outputs."""
    output_root = ROOT / "outputs"
    if not output_root.is_dir():
        return []
    return sorted(
        (path for path in output_root.rglob(filename)
         if path.is_file() and "stage19_synthetic_demo" not in {part.lower() for part in path.parts}),
        key=lambda path: path.stat().st_mtime,
        reverse=True,
    )


def _load_metric_csv(key: str) -> tuple[pd.DataFrame | None, str | None]:
    filename, required = PRIMARY_CHART_FILES[key]
    paths = _primary_metric_files(filename)
    if not paths:
        return None, f"Missing primary experiment data: add `{filename}` under the primary run's `outputs/<run>/` folder."
    if len(paths) > 1:
        selected = st.selectbox(
            f"Select primary run file — {filename}",
            options=paths,
            format_func=lambda path: str(path.relative_to(ROOT)),
            key=f"primary_data_{key}",
        )
    else:
        selected = paths[0]
    try:
        frame = pd.read_csv(selected)
    except (OSError, pd.errors.ParserError, UnicodeDecodeError) as exc:
        return None, f"Could not read `{selected.relative_to(ROOT)}`: {exc}"
    missing = [column for column in required if column not in frame.columns]
    if missing:
        return None, f"`{selected.relative_to(ROOT)}` is missing required column(s): {', '.join(missing)}."
    if frame.empty:
        return None, f"`{selected.relative_to(ROOT)}` contains no metric rows yet."
    return frame, None


def results():
    st.title("Results & Evaluation")
    st.caption("Primary 19-stage continual-learning experiment. Stage 19 CGAN synthetic inference reports are excluded from every chart below.")

    ppo, error = _load_metric_csv("ppo")
    st.subheader("A. PPO Episodic Return")
    if error:
        st.info(error)
    else:
        ppo = ppo.copy()
        ppo["episode"] = pd.to_numeric(ppo["episode"], errors="coerce")
        ppo["episodic_return"] = pd.to_numeric(ppo["episodic_return"], errors="coerce")
        ppo = ppo.dropna(subset=["episode", "episodic_return"]).sort_values("episode")
        if ppo.empty:
            st.info("No numeric episode and episodic_return values were found in the primary PPO log.")
        else:
            st.line_chart(ppo, x="episode", y="episodic_return", x_label="Episode", y_label="Episodic return")

    heldout, error = _load_metric_csv("heldout")
    st.subheader("B. Held-out Accuracy and Macro-F1")
    if error:
        st.info(error)
    else:
        heldout = heldout.copy()
        for column in ("stage", "accuracy", "macro_f1"):
            heldout[column] = pd.to_numeric(heldout[column], errors="coerce")
        heldout = heldout.dropna(subset=["stage", "accuracy", "macro_f1"]).sort_values("stage")
        if heldout.empty:
            st.info("No numeric stage, accuracy and macro_f1 values were found in the held-out metrics.")
        else:
            st.line_chart(heldout, x="stage", y=["accuracy", "macro_f1"], x_label="Continual-learning stage", y_label="Score (0–1)")

    stage, error = _load_metric_csv("stage")
    st.subheader("C. Stage-wise Macro-F1 and False Positive Rate")
    if error:
        st.info(error)
    else:
        stage = stage.copy()
        for column in ("stage", "macro_f1", "fpr"):
            stage[column] = pd.to_numeric(stage[column], errors="coerce")
        stage = stage.dropna(subset=["stage", "macro_f1", "fpr"]).sort_values("stage")
        if stage.empty:
            st.info("No numeric stage, macro_f1 and fpr values were found in the stage metrics.")
        else:
            st.line_chart(stage, x="stage", y=["macro_f1", "fpr"], x_label="Continual-learning stage", y_label="Score / rate (0–1)")

    st.caption("Expected CSV formats are documented in the dashboard's missing-data messages and in the setup notes below.")
    with st.expander("Primary experiment chart data format"):
        st.markdown("""
Place these CSVs in the primary run folder, for example `outputs/<run-name>/`. Values for accuracy, F1 and FPR must be fractions from 0 to 1. The dashboard selects among multiple matching runs and validates each file's columns.

- `ppo_episode_returns.csv`: `episode,episodic_return` (one row per PPO episode).
- `heldout_metrics.csv`: `stage,accuracy,macro_f1` (one row per continual-learning stage, evaluated on the held-out real test set).
- `stage_metrics.csv`: `stage,macro_f1,fpr` (one row per stage; FPR is false positives divided by actual negatives).

These names are the dashboard's explicit primary-run input contract. They must be exported from the 19-stage experiment itself; the `outputs/stage19_synthetic_demo/` tree is always ignored.
""")


def _resolve_local_path(raw_path: str) -> Path:
    candidate = Path(raw_path.strip())
    return candidate if candidate.is_absolute() else (ROOT / candidate)


def demo():
    drain_demo()
    if demo_running() and st_autorefresh is not None:
        st_autorefresh(interval=2000, limit=None, key="nids-stage19-demo-refresh")

    st.markdown(
        '<div class="hero"><div class="eyebrow">Synthetic evaluation console</div>'
        '<h1>Stage 19 CGAN Synthetic Inference Demo</h1>'
        '<p>Evaluates the final Stage 19 MLP classifier exclusively on CGAN-generated Top30 attack vectors '
        'conditioned on NF-UQ-NIDS-v2 ground-truth attack distributions.</p></div>',
        unsafe_allow_html=True,
    )

    st.subheader("A. Model & Dataset Configuration")
    discovered_mlps = discover_mlp_checkpoints(ROOT / "outputs")
    default_mlp_rel = str(DEFAULT_MLP_CHECKPOINT)
    mlp_choices = [default_mlp_rel] + [
        str(p.relative_to(ROOT)) for p in discovered_mlps if str(p.relative_to(ROOT)) != default_mlp_rel
    ]

    col_m1, col_m2 = st.columns(2)
    selected_mlp_choice = col_m1.selectbox(
        "Discovered MLP classifier checkpoints",
        options=mlp_choices,
        help="Defaults to the Stage 19 checkpoint path; override below if stored elsewhere.",
    )
    mlp_path_str = col_m1.text_input("MLP classifier checkpoint path", value=selected_mlp_choice)
    cgan_dir_str = col_m2.text_input(
        "Stage CGAN checkpoints directory",
        value=str(DEFAULT_CGAN_DIR),
        help="Directory expected to contain cgan_stage_01.pt through cgan_stage_19.pt.",
    )

    col_d1, col_d2, col_d3 = st.columns([2, 1, 1])
    dataset_csv_str = col_d1.text_input(
        "Local NF-UQ-NIDS-v2 CSV dataset path (target labels only)",
        placeholder=r"C:\path\to\NF-UQ-NIDS-v2.csv",
    )
    target_col = col_d2.text_input("Target label column", value="Attack")
    seed = int(col_d3.number_input("Random seed", min_value=0, max_value=2_147_483_647, value=42, step=1))

    col_s1, col_s2, col_s3 = st.columns(3)
    sampling_mode = col_s1.selectbox(
        "Synthetic sampling mode",
        options=["proportional", "per_class"],
        format_func=lambda m: "Proportional to NF-UQ-NIDS-v2 distribution" if m == "proportional" else "Fixed samples per attack class",
    )
    if sampling_mode == "proportional":
        total_samples = int(col_s2.number_input("Total synthetic samples (19 attacks)", min_value=19, max_value=500_000, value=19_000, step=1_000))
        samples_per_class = 1_000
    else:
        samples_per_class = int(col_s2.number_input("Synthetic samples per attack class", min_value=1, max_value=50_000, value=1_000, step=100))
        total_samples = samples_per_class * 19
    save_synth_npz = col_s3.checkbox("Save synthetic dataset (.npz)", value=True)

    with st.expander("Metadata & batch settings"):
        c_meta1, c_meta2, c_meta3 = st.columns(3)
        manifest_str = c_meta1.text_input("Stage manifest path", value=DEFAULT_MANIFEST)
        feature_file_str = c_meta2.text_input("Top30 feature JSON path", value=DEFAULT_FEATURE_FILE)
        gen_batch_size = int(c_meta3.number_input("Generation batch size", min_value=32, max_value=16384, value=1024, step=128))

    # Pre-flight validation
    mlp_resolved = _resolve_local_path(mlp_path_str)
    cgan_resolved = _resolve_local_path(cgan_dir_str)
    manifest_resolved = _resolve_local_path(manifest_str)
    feature_resolved = _resolve_local_path(feature_file_str)

    spec = None
    mlp_meta = None
    cgan_status = None
    validation_errors: list[str] = []

    try:
        spec = load_experiment_spec(manifest_resolved, feature_resolved)
    except Exception as exc:
        validation_errors.append(f"Metadata error: {exc}")

    try:
        mlp_meta = inspect_mlp_checkpoint(mlp_resolved)
        if spec is not None:
            if mlp_meta["input_dim"] != spec.feature_dim:
                validation_errors.append(
                    f"MLP input_dim ({mlp_meta['input_dim']}) != Top30 features ({spec.feature_dim})."
                )
            if mlp_meta["num_classes"] != spec.num_classes:
                validation_errors.append(
                    f"MLP num_classes ({mlp_meta['num_classes']}) != manifest classes ({spec.num_classes})."
                )
    except Exception as exc:
        validation_errors.append(f"MLP checkpoint error: {exc}")

    if spec is not None:
        cgan_status = check_cgan_checkpoints_availability(cgan_resolved, spec)
        if not cgan_status["all_compatible"]:
            validation_errors.append(
                f"Only {cgan_status['total_compatible']}/{cgan_status['total_expected']} stage CGAN checkpoints are compatible "
                f"({cgan_status['total_missing']} missing, {cgan_status['total_incompatible']} incompatible)."
            )

    if not dataset_csv_str.strip():
        validation_errors.append("Enter the local path to the NF-UQ-NIDS-v2 CSV dataset.")
    elif not _resolve_local_path(dataset_csv_str).is_file():
        validation_errors.append(f"NF-UQ-NIDS-v2 CSV not found at: {_resolve_local_path(dataset_csv_str)}")

    # Checkpoint Status Cards
    st.subheader("B. Checkpoint Compatibility & Readiness")
    c_card1, c_card2, c_card3 = st.columns(3)
    card(
        c_card1,
        "Stage 19 MLP Classifier",
        mlp_meta["filename"] if mlp_meta else "Not found",
        "ok" if mlp_meta else "warn",
    )
    card(
        c_card2,
        "MLP Architecture",
        f"{mlp_meta['input_dim']} → {mlp_meta['hidden_sizes']} → {mlp_meta['num_classes']}" if mlp_meta else "Unavailable",
        "ok" if mlp_meta else "warn",
    )
    card(
        c_card3,
        "Stage CGAN Checkpoints",
        f"{cgan_status['total_compatible']} / {cgan_status['total_expected']} compatible" if cgan_status else "Unavailable",
        "ok" if (cgan_status and cgan_status["all_compatible"]) else "warn",
    )

    if cgan_status is not None:
        with st.expander(f"Inspect 19 Stage CGAN Checkpoints ({cgan_status['total_compatible']}/19 compatible)", expanded=not cgan_status["all_compatible"]):
            rows = []
            for item in cgan_status["present"] + cgan_status["missing"]:
                rows.append({
                    "Stage": item["stage"],
                    "Attack Class": item["attack_name"],
                    "Local Class ID": item["local_class_id"],
                    "Expected Checkpoint": item["filename"],
                    "Status": item["status"],
                    "Details": item.get("error", "Architecture and metadata compatible."),
                })
            rows.sort(key=lambda r: r["Stage"])
            st.dataframe(pd.DataFrame(rows), hide_index=True, use_container_width=True)

    if validation_errors:
        for err in validation_errors:
            st.warning(err)
    else:
        st.success("All checkpoints, metadata files, and dataset paths are validated and compatible.")

    # Execution Controls
    st.subheader("C. Synthetic Generation & Inference Execution")
    cli_args = [
        "src/inference/demo_inference.py",
        "--mlp_checkpoint", str(mlp_resolved),
        "--cgan_dir", str(cgan_resolved),
        "--dataset_csv", str(_resolve_local_path(dataset_csv_str)) if dataset_csv_str.strip() else "<DATASET_CSV>",
        "--target_col", target_col,
        "--stage_manifest", str(manifest_resolved),
        "--feature_file", str(feature_resolved),
        "--sampling_mode", sampling_mode,
        "--total_samples", str(total_samples),
        "--samples_per_class", str(samples_per_class),
        "--gen_batch_size", str(gen_batch_size),
        "--seed", str(seed),
        "--save_synthetic_dataset" if save_synth_npz else "--no-save_synthetic_dataset",
    ]
    st.code(subprocess.list2cmdline([sys.executable, "-u", *cli_args]), language="batch")

    b_col1, b_col2, b_col3 = st.columns(3)
    can_launch = (not validation_errors) and (not demo_running())
    if b_col1.button("Generate & Run Stage 19 Inference", type="primary", disabled=not can_launch):
        launch_demo(cli_args)
        st.rerun()
    if b_col2.button("Refresh status", disabled=not demo_running()):
        st.rerun()
    if b_col3.button("Stop demo", disabled=not demo_running()):
        st.session_state.demo_process.terminate()
        st.rerun()

    if st.session_state.demo_process is not None:
        d_snap = demo_snapshot()
        with st.container(border=True):
            p1, p2, p3 = st.columns(3)
            card(p1, "Execution phase", d_snap["phase"], "ok" if not demo_running() and st.session_state.demo_process.poll() == 0 else "")
            card(p2, "Stage generation progress", f"{d_snap['stage_cur']} / {d_snap['stage_tot']}")
            card(p3, "Elapsed time", demo_elapsed())
            if d_snap["stage_tot"] > 0 and d_snap["stage_cur"] > 0:
                st.progress(min(d_snap["stage_cur"] / d_snap["stage_tot"], 1.0), text=d_snap["stage_detail"])
            st.text_area(
                "Demonstration output log",
                "\n".join(st.session_state.demo_logs[-200:]) or "Waiting for output...",
                height=220,
                disabled=True,
            )

    # Results Display
    st.subheader("D. Synthetic Inference Results")
    st.info(
        "Evaluation metrics below are computed strictly on CGAN-generated synthetic Top30 attack samples "
        "conditioned on NF-UQ-NIDS-v2 attack frequencies (Benign class excluded). They do not represent "
        "real-world network traffic detection performance."
    )

    demo_reports = sorted(
        (ROOT / "outputs" / "stage19_synthetic_demo").rglob("synthetic_inference_report.json"),
        key=lambda p: p.stat().st_mtime,
        reverse=True,
    ) if (ROOT / "outputs" / "stage19_synthetic_demo").exists() else []

    report_options = []
    if st.session_state.demo_report_path and Path(st.session_state.demo_report_path).is_file():
        report_options.append(str(Path(st.session_state.demo_report_path)))
    for rp in demo_reports:
        if str(rp) not in report_options:
            report_options.append(str(rp))

    if not report_options:
        st.caption("No synthetic inference reports generated yet. Run the demonstration once CGAN checkpoints are available.")
        return

    selected_report_path = st.selectbox("Select saved synthetic inference report", options=report_options)
    with Path(selected_report_path).open("r", encoding="utf-8") as fh:
        report = json.load(fh)

    sm = report["summary_metrics"]
    m1, m2, m3, m4 = st.columns(4)
    card(m1, "Synthetic Samples", f"{sm['total_synthetic_samples']:,}")
    card(m2, "Accuracy (Synthetic)", f"{sm['accuracy']:.2%}", "ok")
    card(m3, "Macro-F1 (19 Attacks)", f"{sm['macro_f1_19_attacks']:.2%}", "ok")
    card(m4, "Execution Time", f"{sm['total_pipeline_seconds']:.2f}s")

    m5, m6, m7, m8 = st.columns(4)
    card(m5, "Macro Precision (19)", f"{sm['macro_precision_19_attacks']:.2%}")
    card(m6, "Macro Recall (19)", f"{sm['macro_recall_19_attacks']:.2%}")
    card(m7, "Predicted as Benign", f"{sm['predicted_as_benign_count']:,} ({sm['false_benign_rate_on_synthetic_attacks']:.2%})", "warn")
    card(m8, "Gen / Infer Time", f"{sm['generation_seconds']:.2f}s / {sm['inference_seconds']:.2f}s")

    st.markdown("#### Per-Class Synthetic Performance & Distribution")
    per_class_df = pd.DataFrame(report["per_class_metrics"])
    per_class_display = per_class_df.copy()
    for column in ("precision", "recall", "f1", "f1-score"):
        if column in per_class_display:
            per_class_display[column] = per_class_display[column].map(
                lambda value: f"{value:.2%}" if pd.notna(value) else "N/A"
            )
    st.dataframe(per_class_display, hide_index=True, use_container_width=True)

    st.markdown("#### Confusion Matrix (20 × 20)")
    cm_df = pd.DataFrame(
        report["confusion_matrix_20x20"],
        index=report["class_names_20"],
        columns=report["class_names_20"],
    )
    st.dataframe(cm_df, use_container_width=True)

    cm_png = report.get("artifacts", {}).get("confusion_matrix_png")
    if cm_png and Path(cm_png).is_file():
        st.image(cm_png, caption="Stage 19 MLP Confusion Matrix on CGAN-Generated Synthetic Traffic")

    st.markdown("#### Classification Report")
    st.caption("Synthetic inference report only. Numeric columns are displayed in aligned table columns.")
    report_classes = pd.DataFrame(report["per_class_metrics"])
    report_classes = report_classes[~report_classes["is_benign"].astype(bool)].copy()
    report_classes = report_classes.sort_values("local_class_id")
    report_table = pd.DataFrame({
        "Class": report_classes["class_name"],
        "Precision": report_classes["precision"],
        "Recall": report_classes["recall"],
        "F1-score": report_classes["f1_score"],
        "Support": report_classes["synthetic_support"],
    })
    support_total = int(report_classes["synthetic_support"].sum())
    if support_total:
        weighted_precision = float((report_classes["precision"] * report_classes["synthetic_support"]).sum() / support_total)
        weighted_recall = float((report_classes["recall"] * report_classes["synthetic_support"]).sum() / support_total)
    else:
        weighted_precision = weighted_recall = 0.0
    summary_rows = pd.DataFrame([
        {"Class": "micro avg", "Precision": sm["accuracy"], "Recall": sm["accuracy"], "F1-score": sm["accuracy"], "Support": support_total},
        {"Class": "macro avg", "Precision": sm["macro_precision_19_attacks"], "Recall": sm["macro_recall_19_attacks"], "F1-score": sm["macro_f1_19_attacks"], "Support": support_total},
        {"Class": "weighted avg", "Precision": weighted_precision, "Recall": weighted_recall, "F1-score": sm["weighted_f1_19_attacks"], "Support": support_total},
    ])
    report_table = pd.concat([report_table, summary_rows], ignore_index=True)
    st.dataframe(
        report_table,
        hide_index=True,
        use_container_width=True,
        column_config={
            "Precision": st.column_config.NumberColumn(format="percent"),
            "Recall": st.column_config.NumberColumn(format="percent"),
            "F1-score": st.column_config.NumberColumn(format="percent"),
            "Support": st.column_config.NumberColumn(format="%d"),
        },
    )


def main():
    st.set_page_config(page_title="NIDS LAB | Phase 2", page_icon="🛡️", layout="wide")
    initialise()
    theme()
    st.sidebar.markdown("<div class='eyebrow'>Security research</div><h2>NIDS LAB</h2>", unsafe_allow_html=True)
    page = st.sidebar.radio("Navigation", ["Overview", "Experiment Setup", "Live Monitor", "Results & Evaluation", "Stage 19 Demo"])
    st.sidebar.divider()
    st.sidebar.caption("Feature exploration runs separately:")
    st.sidebar.code("streamlit run feature_analysis.py", language="batch")
    {
        "Overview": overview,
        "Experiment Setup": setup,
        "Live Monitor": monitor,
        "Results & Evaluation": results,
        "Stage 19 Demo": demo,
    }[page]()


if __name__ == "__main__":
    main()
