"""Run computations off the UI thread, one at a time, delivering results on the UI thread."""
import traceback
from concurrent.futures import ThreadPoolExecutor

from PySide6.QtCore import QObject, Signal


class SerialComputeRunner(QObject):
    """One worker thread; callbacks run on the thread that owns this object (the UI thread).

    ``is_current`` is checked before a job starts and again before its result is delivered,
    so a job superseded by a newer request is skipped or its result dropped.
    """

    _finished = Signal(object, object, object)   # callbacks, result, error

    def __init__(self, parent=None):
        super().__init__(parent)
        self._executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix='chromakit-compute')
        self._finished.connect(self._deliver)

    def submit(self, compute, on_done, on_error=None, is_current=None):
        def run():
            if is_current is not None and not is_current():
                return
            try:
                result, error = compute(), None
            except Exception as e:      # reported on the UI thread
                traceback.print_exc()
                result, error = None, e
            try:
                self._finished.emit((on_done, on_error, is_current), result, error)
            except RuntimeError:        # the owner was destroyed while this job ran
                pass

        self._executor.submit(run)

    def _deliver(self, callbacks, result, error):
        on_done, on_error, is_current = callbacks
        if is_current is not None and not is_current():
            return
        if error is None:
            on_done(result)
        elif on_error is not None:
            on_error(error)

    def shutdown(self):
        self._executor.shutdown(wait=False, cancel_futures=True)


class InlineComputeRunner:
    """Runs each job immediately on the calling thread (for tests that need synchronous results)."""

    def submit(self, compute, on_done, on_error=None, is_current=None):
        if is_current is not None and not is_current():
            return
        try:
            result = compute()
        except Exception as e:
            traceback.print_exc()
            if on_error is not None:
                on_error(e)
            return
        on_done(result)

    def shutdown(self):
        pass
