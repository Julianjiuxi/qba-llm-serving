from __future__ import annotations

import numpy as np
import bisect
import math
import weakref

from llm_in_queuing.types import Request, EngineState


class _WaitHistory(list):
    """A normal list whose owned, finite append-only prefix can be cached.

    Only this engine-owned list uses the fast path. Assigning an external list
    preserves that list and its aliases, and falls back to the original NumPy
    calculation. The weak owner avoids retaining completed engine states.
    """
    def __init__(self, values=(), *, owner=None):
        super().__init__(values)
        self._owner_ref = weakref.ref(owner) if owner is not None else None
        self._version = 0
        self._rewrite_version = 0
        self._ordered = None
        self._sorted_n = 0
        self._eligible = None if self else True

    def _owner(self):
        ref = getattr(self, '_owner_ref', None)
        return ref() if ref is not None else None

    @staticmethod
    def _finite_float(value):
        # NumPy's singleton/partition conventions also preserve signed zero;
        # leave that unusual public-list input on the exact NumPy path.
        return (type(value) in (float, np.float64) and math.isfinite(value)
                and not (value == 0.0 and math.copysign(1.0, value) < 0.0))

    def _appended(self, start):
        self._version = getattr(self, '_version', 0) + 1
        if getattr(self, '_eligible', None) is True:
            self._eligible = all(self._finite_float(x) for x in self[start:])

    def _rewrite(self):
        owner = self._owner()
        if owner is not None and owner.arrived_started_waits is self:
            # Preserve the *previous threshold's* diagnostic snapshot before
            # any operation can overwrite or remove its prefix.
            owner._materialize_history_stats()
        self._version = getattr(self, '_version', 0) + 1
        self._rewrite_version = getattr(self, '_rewrite_version', 0) + 1
        self._ordered = None
        self._sorted_n = 0
        self._eligible = None

    def append(self, value):
        start = len(self)
        super().append(value)
        self._appended(start)

    def extend(self, values):
        start = len(self)
        try:
            super().extend(values)
        finally:
            # Iterators can raise after appending some elements.
            self._appended(start)

    def __iadd__(self, values):
        self.extend(values)
        return self

    def __setitem__(self, index, value):
        self._rewrite()
        super().__setitem__(index, value)

    def __delitem__(self, index):
        self._rewrite()
        super().__delitem__(index)

    def insert(self, index, value):
        self._rewrite()
        super().insert(index, value)

    def pop(self, index=-1):
        self._rewrite()
        return super().pop(index)

    def remove(self, value):
        self._rewrite()
        super().remove(value)

    def clear(self):
        self._rewrite()
        super().clear()

    def reverse(self):
        self._rewrite()
        super().reverse()

    def sort(self, *, key=None, reverse=False):
        self._rewrite()
        super().sort(key=key, reverse=reverse)

    def __imul__(self, count):
        self._rewrite()
        super().__imul__(count)
        return self

    def _quantile(self, q):
        if self._eligible is None:
            self._eligible = all(self._finite_float(x) for x in self)
        if not self._eligible:
            return False, None
        n = len(self)
        if self._ordered is None:
            self._ordered = sorted(self)
        else:
            for value in self[self._sorted_n:]:
                bisect.insort_right(self._ordered, value)
        self._sorted_n = n
        if not n:
            return True, 0.0
        index = (n - 1) * q
        lo = int(math.floor(index))
        hi = min(lo + 1, n - 1)
        fraction = index - lo
        left, right = float(self._ordered[lo]), float(self._ordered[hi])
        diff = right - left
        if not math.isfinite(diff):
            return False, None
        # Match NumPy 1.26 linear _lerp's operation order exactly. In particular,
        # do not replace the upper-half expression by an algebraic equivalent.
        threshold = (right - diff * (1.0 - fraction) if fraction >= 0.5
                     else left + diff * fraction)
        return True, float(threshold)

    def __getstate__(self):
        state = self.__dict__.copy()
        state.pop('_owner_ref', None)
        return state

    def __setstate__(self, state):
        self.__dict__.update(state)
        self._owner_ref = None  # Rebound by the copied/unpickled owning state.


class HistoryStatsState(EngineState):
    """Keep history diagnostics exact while deferring unused NumPy reductions.

    Public diagnostic reads, dataclass conversion, deepcopy and pickle observe
    the values at the last threshold calculation, not the latest history. Plain
    EngineState instances retain the original eager NumPy implementation.
    """
    def __setattr__(self, name, value):
        if name == 'arrived_started_waits':
            previous = self.__dict__.get(name)
            if previous is not value:
                self._materialize_history_stats()
                self.__dict__.pop('_history_stats_cached_key', None)
                self.__dict__.pop('_history_stats_cached_values', None)
        elif name == 'ageing_measure' and self.__dict__.get(name) != value:
            self._materialize_history_stats()
        super().__setattr__(name, value)

    def _materialize_history_stats(self):
        pending = self.__dict__.get('_history_stats_pending')
        if pending is None:
            return
        source, n, key = pending
        waits = np.asarray(source[:n], dtype=np.float64)
        mean = float(waits.mean()) if n else 0.0
        std = float(waits.std(ddof=0)) if n else 0.0
        values = (mean, std, std * std)
        self.__dict__.update(wait_queue_wait_mean=values[0],
                             wait_queue_wait_std=values[1], wait_queue_wait_var=values[2],
                             _history_stats_cached_key=key,
                             _history_stats_cached_values=values)
        self.__dict__.pop('_history_stats_pending', None)

    def _defer_history_stats(self, source):
        n = len(source)
        key = (id(source), n, source._rewrite_version)
        if self.__dict__.get('_history_stats_cached_key') == key:
            mean, std, var = self.__dict__['_history_stats_cached_values']
            self.__dict__.update(wait_queue_wait_mean=mean, wait_queue_wait_std=std,
                                 wait_queue_wait_var=var)
            self.__dict__.pop('_history_stats_pending', None)
        else:
            self.__dict__['_history_stats_pending'] = (source, n, key)

    def _set_eager_stats(self, mean, std):
        self.__dict__.pop('_history_stats_pending', None)
        self.__dict__.update(wait_queue_wait_mean=float(mean),
                             wait_queue_wait_std=float(std),
                             wait_queue_wait_var=float(std) * float(std))

    def _read_history_stat(self, name):
        self._materialize_history_stats()
        return self.__dict__.get(name, 0.0)

    def _write_history_stat(self, name, value):
        self._materialize_history_stats()
        self.__dict__[name] = value

    wait_queue_wait_mean = property(
        lambda self: self._read_history_stat('wait_queue_wait_mean'),
        lambda self, value: self._write_history_stat('wait_queue_wait_mean', value))
    wait_queue_wait_std = property(
        lambda self: self._read_history_stat('wait_queue_wait_std'),
        lambda self, value: self._write_history_stat('wait_queue_wait_std', value))
    wait_queue_wait_var = property(
        lambda self: self._read_history_stat('wait_queue_wait_var'),
        lambda self, value: self._write_history_stat('wait_queue_wait_var', value))

    def __getstate__(self):
        self._materialize_history_stats()
        state = self.__dict__.copy()
        history = state.get('arrived_started_waits')
        state['_restore_managed_history'] = (
            isinstance(history, _WaitHistory) and history._owner() is self)
        return state

    def __setstate__(self, state):
        state = state.copy()
        owned = state.pop('_restore_managed_history', False)
        # Cached keys contain object IDs and must not cross a copy boundary.
        state.pop('_history_stats_cached_key', None)
        state.pop('_history_stats_cached_values', None)
        self.__dict__.update(state)
        if owned and self.arrived_started_waits._owner() is None:
            # A shallow copy deliberately shares the original list. Leave its
            # live owner intact and use the eager path for the shallow copy.
            self.arrived_started_waits._owner_ref = weakref.ref(self)


def init_simulator_state(cfg: dict) -> EngineState:
    """初始化模拟器状态 (refine.py L144-L194 迁移)"""
    KV_total_capacity = int(cfg["KV_total_capacity"])
    KV_safety_threshold = float(KV_total_capacity) * float(cfg["KV_safety_threshold"])
    budget_tokens = int(cfg["budget_tokens"])
    request_block_size = int(cfg["request_block_size"])
    gamma = float(cfg.get("gamma", 0.95))
    ageing_measure = str(cfg.get("ageing_measure", "waiting_queue"))
    quota_k = int(cfg.get("quota_k", 5))
    mech_diag_enabled = bool(cfg.get("mech_diag_enabled", False))

    state = (HistoryStatsState if ageing_measure == "history" else EngineState)(
        KV_total_capacity=KV_total_capacity,
        KV_safety_threshold=KV_safety_threshold,
        budget_tokens=budget_tokens,
        request_block_size=request_block_size,
        gamma=gamma,
        ageing_measure=ageing_measure,
        quota_k=max(1, quota_k),
        schedule_method=str(cfg.get("schedule_method", "FCFS")),
    )
    if isinstance(state, HistoryStatsState):
        state.arrived_started_waits = _WaitHistory(owner=state)
    state.mech.enabled = mech_diag_enabled
    return state


def is_prefill_continuation(req: Request) -> bool:
    """
    判断是否为prefill请求的继续
    """
    return bool(req.prefill_chunk) and int(req.prefill_res_token) > 0


def add_to_wait_queue(ev: Request, state: EngineState, front: bool = False) -> None:
    """
    将事件ev添加到等待队列state中
    front: 是否将ev添加到队列的最前面（默认False）
    """
    if front:
        state.wait_queue.insert(0, ev)
    else:
        state.wait_queue.append(ev)
    a = float(ev.arrival_time)
    state.wait_queue_n += 1
    state.wait_queue_sum_arrival += a
    state.wait_queue_sum_arrival_sq += a * a


def remove_from_wait_queue(ev: Request, state: EngineState) -> None:
    """
    从等待队列state中移除事件ev
    """
    state.wait_queue.remove(ev)
    a = float(ev.arrival_time)
    state.wait_queue_n -= 1
    state.wait_queue_sum_arrival -= a
    state.wait_queue_sum_arrival_sq -= a * a


def mark_request_started(ev: Request, state: EngineState) -> None:
    """
    标记请求开始
    """
    a = float(ev.arrival_time)
    w = float(ev.waiting_time)

    ev.started = True
    state.arrived_not_started_n -= 1
    state.arrived_not_started_sum_arrival -= a
    state.arrived_not_started_sum_arrival_sq -= a * a

    state.arrived_started_n += 1
    state.arrived_started_sum_wait += w
    state.arrived_started_sum_wait_sq += w * w
    state.arrived_started_waits.append(w)


def compute_and_record_aging_threshold(state: EngineState) -> float:
    """
    计算老化阈值并记录
    """
    ageing_measure = str(state.ageing_measure)
    q = float(state.gamma)
    if not np.isfinite(q):
        q = 0.95
    q = float(np.clip(q, 0.0, 1.0))

    if ageing_measure == "waiting_queue":
        n = int(state.wait_queue_n)
        if n > 0:
            t_now = float(state.current_time)
            waits = np.asarray([t_now - float(e.arrival_time) for e in state.wait_queue], dtype=np.float64)
            threshold = float(np.quantile(waits, q))
            mean_wt = float(waits.mean())
            std_wt = float(waits.std(ddof=0))
        else:
            threshold = 0.0
            mean_wt = 0.0
            std_wt = 0.0
    elif ageing_measure == "history":
        history = state.arrived_started_waits
        if (isinstance(state, HistoryStatsState) and isinstance(history, _WaitHistory)
                and history._owner() is state):
            fast, threshold = history._quantile(q)
            if fast:
                state._defer_history_stats(history)
                state.aging_threshold_times.append(float(state.current_time))
                state.aging_threshold_values.append(float(threshold))
                return float(threshold)
        waits = np.asarray(state.arrived_started_waits, dtype=np.float64)
        if waits.size > 0:
            threshold = float(np.quantile(waits, q))
            mean_wt = float(waits.mean())
            std_wt = float(waits.std(ddof=0))
        else:
            threshold = 0.0
            mean_wt = 0.0
            std_wt = 0.0
    else:
        raise ValueError(f"Unknown ageing_measure: {ageing_measure}")

    if isinstance(state, HistoryStatsState):
        state._set_eager_stats(mean_wt, std_wt)
    else:
        state.wait_queue_wait_mean = float(mean_wt)
        state.wait_queue_wait_var = float(std_wt) * float(std_wt)
        state.wait_queue_wait_std = float(std_wt)
    state.aging_threshold_times.append(float(state.current_time))
    state.aging_threshold_values.append(float(threshold))
    return float(threshold)
