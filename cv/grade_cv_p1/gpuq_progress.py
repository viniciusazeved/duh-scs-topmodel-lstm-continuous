"""Helper de progresso STANDALONE do gpuq (zero dependencias).

Use este arquivo quando o pacote `gpuq` NAO esta instalado no venv do projeto de
treino. Basta copiar `gpuq_progress.py` para a pasta do projeto e importar:

    import gpuq_progress as progress
    tr = progress.track(total_epochs=200, name="preto-lstm")
    for epoch in range(1, 201):
        ...                                   # seu treino
        tr.epoch(epoch, metrics={"val_nse": nse, "loss": loss})
    tr.done()

Fora da fila (rodando o script na mao, sem o daemon) vira no-op silencioso: so
escreve algo se a env var GPUQ_JOB_ID estiver setada — o daemon a injeta ao subir
o processo. Assim o mesmo script roda igual dentro e fora do gpuq.

Escreve o MESMO progress.json que o pacote oficial (`from gpuq import progress`),
entao o daemon le do mesmo jeito. Se um dia instalar o gpuq no venv, troque o
import por `from gpuq import progress` sem mudar mais nada.
"""

from __future__ import annotations

import json
import os
import tempfile
import time
from pathlib import Path
from typing import Optional

_EMA_ALPHA = 0.3
_JOB_ENV_ID = "GPUQ_JOB_ID"


def _gpuq_home() -> Path:
    env = os.environ.get("GPUQ_HOME")
    return Path(env) if env else (Path.home() / ".gpuq")


def _current_job_id() -> Optional[int]:
    raw = os.environ.get(_JOB_ENV_ID)
    if not raw:
        return None
    try:
        return int(raw)
    except ValueError:
        return None


def _progress_path(job_id: int) -> Path:
    return _gpuq_home() / "jobs" / str(job_id) / "progress.json"


def _atomic_write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=str(path.parent), suffix=".tmp")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            json.dump(payload, f)
        os.replace(tmp, path)
    except Exception:
        try:
            os.unlink(tmp)
        except OSError:
            pass


class Tracker:
    def __init__(
        self, total_epochs: Optional[int] = None, name: Optional[str] = None
    ) -> None:
        self.job_id = _current_job_id()
        self.enabled = self.job_id is not None
        self.total_epochs = total_epochs
        self.name = name
        self.path = _progress_path(self.job_id) if self.enabled else None
        self._start = time.time()
        self._last_ts: Optional[float] = None
        self._last_epoch: Optional[int] = None
        self._sec_per_epoch: Optional[float] = None

    def epoch(
        self,
        epoch: int,
        total_epochs: Optional[int] = None,
        metrics: Optional[dict] = None,
    ) -> None:
        if not self.enabled or self.path is None:
            return
        if total_epochs is not None:
            self.total_epochs = total_epochs
        now = time.time()
        if self._last_ts is not None and self._last_epoch is not None:
            depoch = epoch - self._last_epoch
            if depoch > 0:
                inst = (now - self._last_ts) / depoch
                self._sec_per_epoch = (
                    inst
                    if self._sec_per_epoch is None
                    else _EMA_ALPHA * inst + (1 - _EMA_ALPHA) * self._sec_per_epoch
                )
        self._last_ts = now
        self._last_epoch = epoch
        eta = None
        if self._sec_per_epoch is not None and self.total_epochs:
            eta = max(0, self.total_epochs - epoch) * self._sec_per_epoch
        self._write(epoch=epoch, eta=eta, elapsed=now - self._start,
                    metrics=metrics, finished=False)

    def done(self, metrics: Optional[dict] = None) -> None:
        if not self.enabled or self.path is None:
            return
        self._write(epoch=self._last_epoch or 0, eta=0.0,
                    elapsed=time.time() - self._start, metrics=metrics, finished=True)

    def _write(self, *, epoch, eta, elapsed, metrics, finished) -> None:
        _atomic_write_json(self.path, {
            "job_id": self.job_id,
            "epoch": epoch,
            "total_epochs": self.total_epochs,
            "sec_per_epoch": self._sec_per_epoch,
            "eta_seconds": eta,
            "elapsed_seconds": elapsed,
            "updated_at": time.time(),
            "metrics": metrics or {},
            "finished": finished,
        })


_GLOBAL: Optional[Tracker] = None


def track(total_epochs: Optional[int] = None, name: Optional[str] = None) -> Tracker:
    global _GLOBAL
    _GLOBAL = Tracker(total_epochs=total_epochs, name=name)
    return _GLOBAL


def report(epoch: int, total_epochs: Optional[int] = None,
           metrics: Optional[dict] = None) -> None:
    global _GLOBAL
    if _GLOBAL is None:
        _GLOBAL = Tracker(total_epochs=total_epochs)
    _GLOBAL.epoch(epoch, total_epochs=total_epochs, metrics=metrics)


def done(metrics: Optional[dict] = None) -> None:
    if _GLOBAL is not None:
        _GLOBAL.done(metrics=metrics)
