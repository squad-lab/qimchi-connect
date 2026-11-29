"""Lifecycle API for publishing live measurements."""

from __future__ import annotations

import logging
import threading
import time
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path
from types import TracebackType
from typing import Any, Iterator, Mapping

import xarray as xr

from qimchi_connect import registry, server
from qimchi_connect.server import SnapshotProvider

logger = logging.getLogger(__name__)

_REGISTRATIONS: dict[str, LiveMeasurementRegistration] = {}
_REGISTRATION_LOCK = threading.RLock()

# One thread sends heartbeats for every measurement published by this process.
_HEARTBEAT_THREAD: threading.Thread | None = None
_HEARTBEAT_STOP = threading.Event()


def _heartbeat_loop(interval: float) -> None:
    """
    Send heartbeats for every open registration until stopped.

    Args:
        interval (float): Seconds between heartbeat rounds.

    """
    while not _HEARTBEAT_STOP.wait(interval):
        with _REGISTRATION_LOCK:
            measurement_ids = list(_REGISTRATIONS)
        for measurement_id in measurement_ids:
            try:
                registry.heartbeat(measurement_id)
            except Exception:
                # Keep serving data if the registry is temporarily unavailable.
                # Consumers will consider the measurement stale after its
                # heartbeats expire.
                logger.warning(
                    "Could not record a heartbeat for %s",
                    measurement_id,
                    exc_info=True,
                )


def _ensure_heartbeat(interval: float) -> None:
    """
    Start the shared heartbeat thread unless it is already running.

    The caller must hold ``_REGISTRATION_LOCK``. The first registration sets
    the interval for all registrations in this process.

    Args:
        interval (float): Seconds between heartbeat rounds. A non-positive
            value disables heartbeats, so consumers must probe the endpoint.

    """
    global _HEARTBEAT_THREAD
    if interval <= 0:
        return
    if _HEARTBEAT_THREAD is not None and _HEARTBEAT_THREAD.is_alive():
        return

    _HEARTBEAT_STOP.clear()
    _HEARTBEAT_THREAD = threading.Thread(
        target=_heartbeat_loop,
        args=(interval,),
        daemon=True,
        name="qimchi-connect-heartbeat",
    )
    _HEARTBEAT_THREAD.start()


def stop_heartbeat() -> None:
    """
    Stop the shared heartbeat thread and wait up to two seconds for it to exit.

    Do not call this while holding ``_REGISTRATION_LOCK`` because the heartbeat
    thread acquires that lock before it exits.

    """
    global _HEARTBEAT_THREAD
    thread = _HEARTBEAT_THREAD
    _HEARTBEAT_STOP.set()
    if thread is not None and thread is not threading.current_thread():
        thread.join(timeout=2.0)
    _HEARTBEAT_THREAD = None


class QCoDeSSnapshotProvider:
    """
    Snapshot provider for a running QCoDeS measurement.

    QCoDeS requires handling for thread-affine database access and buffered
    writes:

    1. **Thread affinity.** A run's SQLite connection is bound to the
       measurement thread. The server thread cannot read the run or
       ``dataset.cache`` without raising ``sqlite3.ProgrammingError``. Instead,
       the measurement thread refreshes a locked snapshot cache that the server
       thread can read safely.
    2. **Buffered writes.** QCoDeS may buffer ``add_result`` calls. ``refresh``
       flushes pending results before it reads the dataset.

    ``to_xarray_dataset`` reads the entire run, so refreshing after every point
    has quadratic cost. ``refresh_interval`` limits the refresh rate; callers
    may still invoke ``refresh`` after each point.

    The datasaver is duck-typed to keep ``qcodes`` optional.

    """

    #: Producer metadata applied when the caller does not pass its own.
    metadata: Mapping[str, Any] = {"source_package": "qcodes"}

    def __init__(self, datasaver: Any, *, refresh_interval: float = 0.25) -> None:
        """
        Wrap a QCoDeS datasaver as a live snapshot source.

        Args:
            datasaver (Any): The object yielded by ``Measurement.run()``, or
                anything exposing ``flush_data_to_database`` and a ``dataset``
                with ``to_xarray_dataset``.
            refresh_interval (float): Minimum seconds between real refreshes.
                Zero refreshes on every call.

        Raises:
            ValueError: If ``refresh_interval`` is negative.

        """
        if refresh_interval < 0:
            raise ValueError("refresh_interval must not be negative")

        self._datasaver = datasaver
        self._refresh_interval = float(refresh_interval)
        self._lock = threading.Lock()
        self._snapshot = xr.Dataset()
        self._last_refresh = float("-inf")

    def refresh(self, *, force: bool = False) -> None:
        """
        Refresh the cached snapshot from the measurement thread.

        Args:
            force (bool): Refresh even if ``refresh_interval`` has not elapsed.
                Used for the initial seed and the final snapshot.

        """
        now = time.monotonic()
        if not force and now - self._last_refresh < self._refresh_interval:
            return

        # Both calls access the thread-bound SQLite connection and must run on
        # the measurement thread, never in __call__.
        self._datasaver.flush_data_to_database(block=True)
        snapshot = self._datasaver.dataset.to_xarray_dataset()

        with self._lock:
            self._snapshot = snapshot
        self._last_refresh = now

    def add_result(self, *results: Any) -> None:
        """
        Record one point and refresh the snapshot.

        Args:
            *results (Any): Arguments forwarded to ``datasaver.add_result``.

        """
        self._datasaver.add_result(*results)
        self.refresh()

    def prepare(self) -> None:
        """
        Seed the cache before the measurement is published.

        ``register_live_measurement`` calls this before publishing the run so
        the first client receives the current data.

        """
        self.refresh(force=True)

    def __call__(self) -> xr.Dataset:
        """
        Return the cached snapshot. Safe to call from any thread.

        Returns:
            xr.Dataset: Most recent refreshed snapshot of the run.

        """
        with self._lock:
            return self._snapshot


class QanarySnapshotProvider:
    """
    Snapshot provider for a running Qanary measurement.

    Qanary writes live data to an in-memory Zarr store. Each call reads the
    current contents of that store.

    Each call opens and closes the store because Qanary may be writing to it
    concurrently from another thread.

    """

    #: Producer metadata applied when the caller does not pass its own.
    metadata: Mapping[str, Any] = {
        "source_package": "qanary",
        "source_format": "zarr",
    }

    def __init__(self, store: Any) -> None:
        """
        Wrap an in-memory Zarr store as a live snapshot source.

        Args:
            store (Any): Zarr store the measurement writes into. Qanary uses a
                plain dict, which Zarr treats as an in-memory store.

        """
        self._store = store
        self._snapshot: xr.Dataset | None = None

    def __call__(self) -> xr.Dataset:
        """
        Read the current contents of the store. Safe to call from any thread.

        Qanary sometimes empties the store before rewriting it. A read during
        this interval may find no variables or group, so return the previous
        snapshot instead.

        Returns:
            xr.Dataset: The measurement as written so far.

        """
        store = self._store
        # Copy the dict so this read uses a stable key set while Qanary adds
        # chunks to the original store.
        if isinstance(store, dict):
            store = dict(store)
        try:
            # Disable dask because its setup costs more than this in-memory read.
            with xr.open_zarr(store=store, consolidated=False, chunks=None) as dataset:
                current = dataset.load()
        except Exception:
            if self._snapshot is None:
                raise
            logger.debug("Qanary store is being rewritten; serving the last snapshot")
            return self._snapshot
        if current.data_vars or self._snapshot is None:
            self._snapshot = current
        else:
            logger.debug("Qanary store is being rewritten; serving the last snapshot")
        return self._snapshot


class QuantifySnapshotProvider:
    """
    Snapshot provider for a running Quantify measurement.

    Quantify writes the dataset to disk during acquisition, and
    ``load_dataset`` reads it without QCoDeS-style thread restrictions. This
    provider derives the measurement ID and path from a TUID, identifies the
    producer, and retains the previous snapshot while the file is unreadable.

    ``quantify_core`` is imported lazily to keep it optional.

    Example:
        >>> from quantify_core.data.handling import get_tuids_containing
        >>> tuid = get_tuids_containing("my-experiment")[-1]
        >>> provider = QuantifySnapshotProvider(tuid)
        >>> with live_measurement(provider.measurement_id, provider):
        ...     MC.run("my-experiment")

    """

    def __init__(self, tuid: str) -> None:
        """
        Wrap a Quantify experiment as a live snapshot source.

        Args:
            tuid (str): Quantify tuid of the run to publish.

        Raises:
            ImportError: If ``quantify_core`` is not installed.

        """
        try:
            from quantify_core.data.handling import (
                load_dataset,
                locate_experiment_container,
            )
        except ImportError as exc:  # pragma: no cover - depends on the extra
            raise ImportError(
                "QuantifySnapshotProvider needs quantify-core; install "
                "qimchi-connect[quantify]"
            ) from exc

        self._tuid = str(tuid)
        self._load_dataset = load_dataset
        self._locate_container = locate_experiment_container
        self._snapshot = xr.Dataset()

    @property
    def tuid(self) -> str:
        """
        Return the tuid of the published run.

        Returns:
            str: Quantify tuid.

        """
        return self._tuid

    @property
    def measurement_id(self) -> str:
        """
        Return the identifier to publish this run under.

        Returns:
            str: The TUID prefixed with ``quantify-``.

        """
        return f"quantify-{self._tuid}"

    @property
    def metadata(self) -> Mapping[str, Any]:
        """
        Return the producer metadata for this run.

        Returns:
            Mapping[str, Any]: Producer identification.

        """
        return {"source_package": "quantify", "source_format": "hdf5"}

    @property
    def disk_path(self) -> Path | None:
        """
        Return the dataset file Qimchi should fall back to.

        Returns:
            Path | None: The run's ``dataset.hdf5``, or ``None`` before
                Quantify creates the experiment container.

        """
        try:
            return Path(self._locate_container(self._tuid)) / "dataset.hdf5"
        except Exception:
            return None

    def __call__(self) -> xr.Dataset:
        """
        Re-read the run from disk. Safe to call from any thread.

        Return the previous snapshot if a read fails while Quantify rewrites
        the file during acquisition.

        Returns:
            xr.Dataset: The run as last read, empty before the first success.

        """
        try:
            self._snapshot = self._load_dataset(self._tuid)
        except Exception:
            logger.debug(
                "Quantify dataset for %s not readable yet; serving the "
                "previous snapshot",
                self._tuid,
                exc_info=True,
            )
        return self._snapshot


@dataclass(slots=True)
class LiveMeasurementRegistration:
    """
    Handle for one published live measurement.

    :func:`register_live_measurement` and :func:`live_measurement` return this
    handle. It updates the advertised disk path and closes the publication.

    """

    measurement_id: str
    ws_url: str
    ws_port: int
    disk_path: str | None = None
    _closed: bool = field(default=False, init=False, repr=False)

    def update_disk_path(self, disk_path: str | Path) -> None:
        """
        Update the persisted fallback path advertised for this measurement.

        Args:
            disk_path (str | Path): New persisted measurement location.

        Raises:
            RuntimeError: If the registration has already been closed.

        """
        if self._closed:
            raise RuntimeError("live measurement registration is closed")
        self.disk_path = str(disk_path)
        registry.update_measurement_path(self.measurement_id, disk_path)

    def close(self) -> None:
        """
        Stop advertising the measurement and mark its discovery record ended.

        """
        if self._closed:
            return

        end_error: Exception | None = None
        with _REGISTRATION_LOCK:
            if _REGISTRATIONS.get(self.measurement_id) is self:
                _REGISTRATIONS.pop(self.measurement_id, None)
                try:
                    # End the record first, so a client never finds the
                    # measurement live in the registry but gone from the server.
                    registry.end_measurement(self.measurement_id)
                except Exception as exc:
                    end_error = exc
                finally:
                    server.unregister_snapshot_provider(self.measurement_id)
            self._closed = True
            remaining = len(_REGISTRATIONS)

        # Release the lock before joining the heartbeat thread because it may
        # be waiting to acquire the same lock.
        if not remaining:
            stop_heartbeat()
        if end_error is not None:
            raise end_error

    def __enter__(self) -> LiveMeasurementRegistration:
        """
        Return the active registration.

        Returns:
            LiveMeasurementRegistration: This active registration.

        """
        return self

    def __exit__(
        self,
        exception_type: type[BaseException] | None,
        exception: BaseException | None,
        traceback: TracebackType | None,
    ) -> None:
        """
        Close the registration when its context exits.

        Args:
            exception_type (type[BaseException] | None): Exception type from the
                managed block, if any.
            exception (BaseException | None): Exception from the managed block,
                if any.
            traceback (TracebackType | None): Associated traceback, if any.

        """
        self.close()


def register_live_measurement(
    measurement_id: str,
    snapshot: SnapshotProvider | QCoDeSSnapshotProvider,
    *,
    disk_path: str | Path | None = None,
    metadata: Mapping[str, Any] | None = None,
    append_only: bool | None = None,
    host: str = "localhost",
    port: int = 0,
    maintain: bool = True,
    retention_days: int = 7,
    heartbeat_interval: float = registry.DEFAULT_HEARTBEAT_INTERVAL,
) -> LiveMeasurementRegistration:
    """
    Publish a live xarray snapshot callback and register it for discovery.

    Args:
        measurement_id (str): Stable identifier shown to live-data consumers.
        snapshot (SnapshotProvider | QCoDeSSnapshotProvider): Callback
            returning the current measurement, or a provider that also knows how
            to seed and describe itself (see ``QCoDeSSnapshotProvider``). The
            server takes ownership of each returned dataset, materializes it,
            and closes its backing resources.
        disk_path (str | Path | None): Optional persisted fallback location.
        metadata (Mapping[str, Any] | None): Optional producer metadata.
            Defaults to the provider's own ``metadata`` when it has one.
        append_only (bool | None): Whether the measurement only appends rows
            along its leading dimension. Set to ``False`` if previously written
            rows can change, for example when averaging repeated sweeps into
            the same rows. This disables incremental snapshots. Defaults to the
            provider's ``append_only`` value when available, otherwise ``True``.
        host (str): WebSocket bind host used when starting a server.
        port (int): WebSocket port, or zero for an operating-system choice.
        maintain (bool): Whether to reconcile and prune the registry first.
        retention_days (int): Retention period for ended discovery rows.
        heartbeat_interval (float): Seconds between registry heartbeats. A
            non-positive value disables heartbeats, so consumers must probe the
            endpoint. One thread handles all measurements in the process; the
            first publication sets the interval.

    Returns:
        LiveMeasurementRegistration: Handle used to update or close publication.

    Raises:
        RuntimeError: If the WebSocket server cannot be started.
        TypeError: If the identifier or snapshot callback is invalid.
        ValueError: If an identifier or maintenance argument is invalid.

    """
    # Self-describing providers may supply metadata and prepare an initial
    # snapshot. Plain callbacks do neither.
    if metadata is None:
        metadata = getattr(snapshot, "metadata", None)
    if append_only is None:
        append_only = getattr(snapshot, "append_only", True)
    prepare = getattr(snapshot, "prepare", None)
    if callable(prepare):
        prepare()

    with _REGISTRATION_LOCK:
        existing = _REGISTRATIONS.get(measurement_id)
        if existing is not None:
            existing.close()

        if maintain:
            # Registry maintenance is best-effort; a locked, read-only, or
            # migrating registry must not prevent publication.
            try:
                result = registry.maintain_registry(retention_days=retention_days)
                if result.stale_measurement_ids or result.deleted_count:
                    logger.info(
                        "Live registry maintenance marked %d stale and deleted "
                        "%d old measurement record(s)",
                        len(result.stale_measurement_ids),
                        result.deleted_count,
                    )
            except Exception:
                logger.warning(
                    "Could not maintain the live registry before publishing %s",
                    measurement_id,
                    exc_info=True,
                )

        server.register_snapshot_provider(
            measurement_id, snapshot, metadata, append_only=append_only
        )
        if not server.is_server_running() and not server.start_live_server(host, port):
            server.unregister_snapshot_provider(measurement_id)
            raise RuntimeError("failed to start the live WebSocket server")

        active_host = server.get_server_host() or host
        active_port = server.get_server_port()
        ws_url = f"ws://{active_host}:{active_port}"
        try:
            registry.register_measurement(
                measurement_id, disk_path, ws_url, active_port
            )
        except Exception:
            server.unregister_snapshot_provider(measurement_id)
            raise

        registration = LiveMeasurementRegistration(
            measurement_id=measurement_id,
            ws_url=ws_url,
            ws_port=active_port,
            disk_path=str(disk_path) if disk_path is not None else None,
        )
        _REGISTRATIONS[measurement_id] = registration
        if heartbeat_interval >= registry.DEFAULT_STALE_AFTER:
            logger.warning(
                "Heartbeat interval of %.1fs for %s is longer than the default "
                "staleness window of %.1fs, so consumers using that window will "
                "treat this measurement as dead between beats",
                heartbeat_interval,
                measurement_id,
                registry.DEFAULT_STALE_AFTER,
            )
        if heartbeat_interval > 0:
            # Write the first heartbeat before returning to avoid an initial
            # stale interval.
            registry.heartbeat(measurement_id)
            _ensure_heartbeat(heartbeat_interval)
        return registration


def get_live_registration(measurement_id: str) -> LiveMeasurementRegistration | None:
    """
    Return the open publication for a measurement, if there is one.

    Args:
        measurement_id (str): Identifier to resolve.

    Returns:
        LiveMeasurementRegistration | None: The open registration, or ``None``
            when the measurement is not currently published.

    """
    with _REGISTRATION_LOCK:
        return _REGISTRATIONS.get(measurement_id)


def close_live_measurement(measurement_id: str) -> bool:
    """
    Stop publishing a measurement by identifier.

    This avoids passing a registration handle between the code that starts and
    stops publication.

    Args:
        measurement_id (str): Identifier to stop publishing.

    Returns:
        bool: Whether a publication was open and has now been closed.

    """
    registration = get_live_registration(measurement_id)
    if registration is None:
        return False
    registration.close()
    return True


def update_live_disk_path(measurement_id: str, disk_path: str | Path) -> bool:
    """
    Update the persisted path advertised for a published measurement.

    Args:
        measurement_id (str): Identifier to update.
        disk_path (str | Path): New persisted measurement location.

    Returns:
        bool: Whether a publication was open and has now been updated.

    """
    registration = get_live_registration(measurement_id)
    if registration is None:
        return False
    registration.update_disk_path(disk_path)
    return True


@contextmanager
def live_measurement(
    measurement_id: str,
    snapshot: SnapshotProvider | QCoDeSSnapshotProvider,
    **options: Any,
) -> Iterator[LiveMeasurementRegistration]:
    """
    Publish a measurement for the duration of a managed acquisition block.

    Args:
        measurement_id (str): Stable identifier shown to live-data consumers.
        snapshot (SnapshotProvider | QCoDeSSnapshotProvider): Callback
            returning the current measurement, or a self-describing provider.
        **options (Any): Options forwarded to ``register_live_measurement``.

    Yields:
        LiveMeasurementRegistration: Active publication handle.

    Raises:
        RuntimeError: If the WebSocket server cannot be started.
        TypeError: If the identifier or snapshot callback is invalid.
        ValueError: If an identifier or maintenance argument is invalid.

    """
    registration = register_live_measurement(measurement_id, snapshot, **options)
    try:
        yield registration
    finally:
        registration.close()
