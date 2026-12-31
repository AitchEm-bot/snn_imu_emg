"""Stop if another Colab session is saving to the same Drive folder.

    python extra_runs/session_check.py /content/drive/MyDrive/snn_imu_emg_campaign

run_colab.sh adds a line to sync_log.txt every ten minutes and a last one,
"final", when it ends. Two sessions on one folder would train the same networks
twice and overwrite each other's saves, so a recent line that is not "final"
means: wait, or stop the other session first.
"""
from __future__ import annotations

import sys
from datetime import datetime, timezone
from pathlib import Path

LIVE_MINUTES = 25                                             # two missed saves and a margin


def live_session(log: Path, now: datetime) -> str | None:
    """The time of the other session's last save if it looks alive."""
    lines = log.read_text(encoding="utf-8").split("\n") if log.exists() else []
    lines = [x.split() for x in lines if len(x.split()) >= 2]
    if not lines or lines[-1][1] == "final":
        return None
    last = datetime.strptime(lines[-1][0], "%Y-%m-%dT%H:%M:%SZ").replace(tzinfo=timezone.utc)
    age = (now - last).total_seconds() / 60
    return f"{lines[-1][0]} ({age:.0f} minutes ago)" if age < LIVE_MINUTES else None


if __name__ == "__main__":
    alive = live_session(Path(sys.argv[1]) / "sync_log.txt", datetime.now(timezone.utc))
    if alive:
        raise SystemExit(f"STOP: another session saved to this folder at {alive}. Stop it, or wait {LIVE_MINUTES} minutes "
                         "after it has ended, then run this cell again.")
    print("No other session is using this folder.")
