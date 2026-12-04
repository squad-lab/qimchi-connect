"""Publish an xarray dataset without a framework-specific provider.

Run with:  python examples/generic_producer.py

The callback pattern shown here works with any acquisition library: update the
data under a lock and return an independent ``xarray.Dataset`` snapshot.

The dataset follows Qimchi's guide to writing datasets
(https://qimchi.squad-lab.org/docs/custom-datasets/): each coordinate and
variable has a ``label`` and a ``unit``, and the dataset has a
``Measurement ID`` and a ``Timestamp``. Qimchi then shows proper axis titles
and units, and keeps the measurement's hearts, tags and notes with it.

"""

from __future__ import annotations

import threading
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import xarray as xr

from qimchi_connect import live_measurement

# Module-level settings let the tests shorten the run.
NUM_POINTS = 50
POINT_DELAY = 0.05


def main() -> Path:
    """
    Run and publish a simulated acquisition.

    Returns:
        Path: The netCDF file the finished measurement was written to.

    """
    voltages = np.linspace(-1.0, 1.0, NUM_POINTS)
    currents = np.full(NUM_POINTS, np.nan)
    measurement_id = "generic-demo-sweep"
    started = datetime.now().astimezone().isoformat()

    # The server reads snapshots from another thread. Lock the shared array and
    # return a copy so each response is consistent.
    lock = threading.Lock()

    def snapshot() -> xr.Dataset:
        with lock:
            data = currents.copy()
        return xr.Dataset(
            {"current": ("voltage", data, {"label": "Drain current", "unit": "A"})},
            coords={
                "voltage": ("voltage", voltages, {"label": "Gate voltage", "unit": "V"})
            },
            attrs={
                "Measurement ID": measurement_id,
                "Timestamp": started,
                "Experiment Name": "Gate sweep",
            },
        )

    def acquire() -> None:
        for i, voltage in enumerate(voltages):
            time.sleep(POINT_DELAY)  # replace with a real instrument read
            with lock:
                currents[i] = 1e-9 * (
                    np.sin(voltage * np.pi) + 0.01 * np.random.randn()
                )

    with live_measurement(
        measurement_id=measurement_id,
        snapshot=snapshot,
        metadata={"source_package": "generic-example"},
    ) as registration:
        acquire()

        # Save the final dataset and advertise its path for later viewing.
        final_path = Path("./generic_demo_sweep.nc").resolve()
        snapshot().to_netcdf(final_path)
        registration.update_disk_path(final_path)

    print(f"Done. Dataset stored at: {final_path}")
    return final_path


if __name__ == "__main__":
    main()
