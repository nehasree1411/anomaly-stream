"""Central configuration. Every value can be overridden with an environment variable."""
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = Path(os.getenv("DATA_DIR", ROOT / "data" / "smd"))
ART_DIR = Path(os.getenv("ART_DIR", ROOT / "artifacts"))
RESULTS_DIR = Path(os.getenv("RESULTS_DIR", ROOT / "results"))
CKPT_DIR = Path(os.getenv("CKPT_DIR", ROOT / "checkpoints"))

# ---------------------------------------------------------------- dataset (SMD)
ALL_MACHINES = (
    [f"machine-1-{i}" for i in range(1, 9)]
    + [f"machine-2-{i}" for i in range(1, 10)]
    + [f"machine-3-{i}" for i in range(1, 12)]
)
_m = os.getenv("MACHINES", "machine-1-1,machine-2-1,machine-3-1")
MACHINES = ALL_MACHINES if _m.strip() == "all" else [s.strip() for s in _m.split(",") if s.strip()]
N_METRICS = 38
N_SELECTED = int(os.getenv("N_SELECTED", "12"))  # metrics kept for window features

# ---------------------------------------------------------------- windows
WINDOW_MIN = 15          # sliding window length (rows == minutes in SMD)
SLIDE_MIN = 1
TUMBLE_MIN = 5
WATERMARK = os.getenv("WATERMARK", "2 minutes")
STEP_MIN = 1.0           # SMD sampling interval in minutes
# Synthetic event-time axis: row i of the replayed partition -> SYNTH_START + i minutes.
SYNTH_START_MS = int(os.getenv("SYNTH_START_MS", "1704067200000"))  # 2024-01-01T00:00:00Z

# ---------------------------------------------------------------- detectors
VAL_SEG_FRAC = float(os.getenv("VAL_SEG_FRAC", "0.35"))  # validation = chronological prefix of the test file holding ~35% of its anomaly segments
FPR_CAP = float(os.getenv("FPR_CAP", "0.01"))    # threshold selection: maximise F1 s.t. FPR <= cap
EWMA_LAMBDA = 0.2
EPS = 0.01               # z-score denominator floor (SMD metrics are scaled to [0, 1])
SD_FLOOR = 0.01
DYN_Q = 0.995
DYN_WINDOW = 360         # trailing scores used by the dynamic threshold (6 h of 1-min windows)
DYN_MIN_HIST = 60
DYN_FLOOR_FACTOR = 0.8   # dynamic threshold never drops below 0.8 x static threshold

# ---------------------------------------------------------------- alerting
ALERT_DETECTOR = os.getenv("ALERT_DETECTOR", "if")        # z | ewma | if | ae
ALERT_USE_DYNAMIC = os.getenv("ALERT_USE_DYNAMIC", "0") == "1"   # only valid for "if"
ALERT_CONSECUTIVE = int(os.getenv("ALERT_CONSECUTIVE", "2"))
ALERT_COOLDOWN_MIN = float(os.getenv("ALERT_COOLDOWN_MIN", "10"))

# ---------------------------------------------------------------- infrastructure
KAFKA_BOOTSTRAP = os.getenv("KAFKA_BOOTSTRAP", "localhost:9094")
TOPIC_RAW = os.getenv("TOPIC_RAW", "events.raw")
PG = dict(
    host=os.getenv("PGHOST", "localhost"),
    port=int(os.getenv("PGPORT", "5432")),
    dbname=os.getenv("PGDATABASE", "anomaly"),
    user=os.getenv("PGUSER", "anomaly"),
    password=os.getenv("PGPASSWORD", "anomaly"),
)
