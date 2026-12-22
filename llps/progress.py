"""
Progress reporting for long runs, on stderr so stdout tables stay clean.

On a TTY, one line is redrawn in place, nested tasks joined with ``|``:

    [ 7/30] gine dpc/meiler | fold  4/10 [####------]  40%  12s | eta 18s

Otherwise there are no carriage returns: a ``[progress]`` heartbeat every
``NON_TTY_INTERVAL`` seconds and a line when a task finishes.
``LLPS_PROGRESS=0`` silences it.
"""
from __future__ import annotations

import os
import sys
import time
from contextlib import contextmanager

#: Seconds between heartbeat lines when output is not a TTY.
NON_TTY_INTERVAL = 30.0
#: Minimum seconds between redraws on a TTY (throttles 200-epoch loops).
TTY_REDRAW_INTERVAL = 0.1
#: Tasks shorter than this never print anything, to avoid noise.
MIN_DURATION_TO_REPORT = 2.0

_BAR_WIDTH = 10


def enabled() -> bool:
    return os.environ.get('LLPS_PROGRESS', '1') not in ('0', 'false', 'no')


def _is_tty() -> bool:
    try:
        return sys.stderr.isatty()
    except Exception:
        return False


def format_duration(seconds: float) -> str:
    if seconds < 0 or seconds != seconds:            # negative or NaN
        return '--'
    if seconds < 60:
        return f'{seconds:.0f}s'
    if seconds < 3600:
        return f'{int(seconds // 60)}m{int(seconds % 60):02d}s'
    return f'{int(seconds // 3600)}h{int((seconds % 3600) // 60):02d}m'


class _Task:
    __slots__ = ('desc', 'total', 'done', 'started', 'suffix', 'transient')

    def __init__(self, desc: str, total: int | None, transient: bool = False):
        self.desc = desc
        self.total = total
        self.done = 0
        self.started = time.perf_counter()
        self.suffix = ''
        #: shown live, never announced on completion
        self.transient = transient

    @property
    def elapsed(self) -> float:
        return time.perf_counter() - self.started

    def eta(self) -> float | None:
        if not self.total or self.done <= 0:
            return None
        return self.elapsed * (self.total - self.done) / self.done

    def render(self, with_bar: bool) -> str:
        if self.total:
            head = f'{self.desc} {self.done:>{len(str(self.total))}}/{self.total}'
            if with_bar:
                filled = int(_BAR_WIDTH * self.done / self.total)
                head += f' [{"#" * filled}{"-" * (_BAR_WIDTH - filled)}]'
                head += f' {100 * self.done / self.total:3.0f}%'
        else:
            head = f'{self.desc} {self.done}'
        if self.suffix:
            head += f' {self.suffix}'
        return head


class _Reporter:
    """Module-level singleton holding the stack of active tasks."""

    def __init__(self):
        self.stack: list[_Task] = []
        self._last_draw = 0.0
        self._last_heartbeat = 0.0
        self._dirty_line = False

    # ---------------------------------------------------------------- output
    def _write(self, text: str) -> None:
        try:
            sys.stderr.write(text)
            sys.stderr.flush()
        except Exception:
            pass                                     # never let logging break a run

    def _clear_line(self) -> None:
        if self._dirty_line:
            self._write('\r\033[K')
            self._dirty_line = False

    def _compose(self, with_bar: bool) -> str:
        return ' | '.join(t.render(with_bar and i == len(self.stack) - 1)
                          for i, t in enumerate(self.stack))

    def draw(self, force: bool = False) -> None:
        if not (enabled() and self.stack):
            return
        now = time.perf_counter()
        root = self.stack[0]

        if _is_tty():
            if not force and now - self._last_draw < TTY_REDRAW_INTERVAL:
                return
            self._last_draw = now
            line = self._compose(with_bar=True)
            eta = self.stack[-1].eta()
            line += f'  {format_duration(root.elapsed)}'
            if eta is not None:
                line += f' | eta {format_duration(eta)}'
            self._write(f'\r\033[K{line[:200]}')
            self._dirty_line = True
            return

        # non-TTY: heartbeat only, and only once the job is clearly long
        if not force and (now - self._last_heartbeat < NON_TTY_INTERVAL
                          or root.elapsed < MIN_DURATION_TO_REPORT):
            return
        self._last_heartbeat = now
        eta = self.stack[-1].eta()
        suffix = f', eta {format_duration(eta)}' if eta is not None else ''
        self._write(f'[progress] {self._compose(with_bar=False)}  '
                    f'{format_duration(root.elapsed)} elapsed{suffix}\n')

    # ------------------------------------------------------------ task stack
    def push(self, desc: str, total: int | None,
             transient: bool = False) -> _Task:
        task = _Task(desc, total, transient)
        self.stack.append(task)
        return task

    def pop(self, task: _Task, note: str | None = None) -> None:
        if task in self.stack:
            self.stack.remove(task)
        if not enabled():
            return
        # transient and brief tasks finish silently
        if task.transient or task.elapsed < MIN_DURATION_TO_REPORT:
            if not self.stack:
                self._clear_line()
            return
        message = f'{task.desc} done in {format_duration(task.elapsed)}'
        if note:
            message += f' ({note})'
        if _is_tty():
            self._clear_line()
            self._write(f'  {message}\n')
        else:
            self._write(f'[progress] {message}\n')
        self._last_heartbeat = time.perf_counter()


_REPORTER = _Reporter()


@contextmanager
def task(desc: str, total: int | None = None, note: str | None = None,
         transient: bool = False):
    """
    Context manager for a unit of work; step it with :func:`advance`.
    ``transient=True`` shows it live but prints nothing when it completes.
    """
    handle = _REPORTER.push(desc, total, transient)
    try:
        yield handle
    finally:
        _REPORTER.pop(handle, note)


def advance(handle: _Task, step: int = 1, suffix: str = '') -> None:
    """Record progress on ``handle`` and refresh the display."""
    handle.done += step
    if suffix:
        handle.suffix = suffix
    _REPORTER.draw()


def set_suffix(handle: _Task, suffix: str) -> None:
    """Label what is running *now*, without advancing the counter."""
    handle.suffix = suffix
    _REPORTER.draw()


def track(iterable, desc: str, total: int | None = None):
    """Wrap an iterable in a progress task; ``total`` defaults to ``len()``."""
    if total is None:
        try:
            total = len(iterable)
        except TypeError:
            total = None
    with task(desc, total) as handle:
        for item in iterable:
            yield item
            advance(handle)


def note(message: str) -> None:
    """Emit a one-off line without disturbing an active progress line."""
    if not enabled():
        return
    _REPORTER._clear_line()
    _REPORTER._write(f'{message}\n')
