"""Файловые логи приложения и библиотек, включая рабочие процессы."""

from contextlib import contextmanager
import logging
from logging.handlers import QueueHandler, QueueListener, RotatingFileHandler
import multiprocessing
from pathlib import Path
import warnings

from rdkit import rdBase


def _clear_handlers(logger):
    for handler in logger.handlers[:]:
        logger.removeHandler(handler)
        handler.close()


def setup_logging(level: str = "INFO", log_queue=None, log_file=None):
    """Направить сообщения в файл задачи либо в очередь родителя.

    В терминал logging не пишет. Повторный вызов в рабочем процессе
    сохраняет уже установленный QueueHandler. Без log_file сохраняется
    текущий файловый обработчик, а при первом вызове — logs/logfile.log.
    """
    numeric_level = getattr(logging, level.upper(), None)
    if not isinstance(numeric_level, int):
        raise ValueError(f"Неизвестный уровень логирования: {level}")
    root = logging.getLogger()
    existing_queue = next((h for h in root.handlers if isinstance(h, QueueHandler)), None)
    existing_file = next((h for h in root.handlers if isinstance(h, logging.FileHandler)), None)
    if log_queue is not None or (existing_queue is None and (log_file is not None or existing_file is None)):
        _clear_handlers(root)
        if log_queue is not None:
            handler = QueueHandler(log_queue)
        else:
            path = Path(log_file) if log_file is not None else Path("logs/logfile.log")
            path.parent.mkdir(parents=True, exist_ok=True)
            if log_file is None:
                handler = RotatingFileHandler(
                    path, maxBytes=5*1024*1024, backupCount=3, encoding="utf-8",
                )
            else:
                handler = logging.FileHandler(path, encoding="utf-8")
            handler.setFormatter(logging.Formatter(
                "%(asctime)s - %(processName)s - %(name)s - %(levelname)s - %(message)s",
                datefmt="%Y-%m-%d %H:%M:%S",
            ))
        root.addHandler(handler)
    root.setLevel(numeric_level)

    # У RDKit есть собственный StreamHandler; одной настройки root мало.
    for name in list(logging.Logger.manager.loggerDict) + ["rdkit", "py.warnings", "logfile", "cifragmenter"]:
        if name in ("rdkit", "py.warnings", "logfile", "cifragmenter") or name.startswith(("rdkit.", "pymatgen", "cifragmenter.")):
            logger = logging.getLogger(name)
            _clear_handlers(logger)
            logger.setLevel(logging.NOTSET)
            logger.propagate = True
    logging.captureWarnings(True)
    warnings.simplefilter("default")
    rdBase.LogToPythonLogger()
    for channel in ("rdApp.error", "rdApp.warning", "rdApp.info", "rdApp.debug"):
        rdBase.EnableLog(channel)
    try:
        from openbabel import openbabel as ob
        ob.obErrorLog.StartLogging()
        ob.obErrorLog.SetOutputLevel(-1)
    except ImportError:
        pass


def flush_native_logs():
    """Перенести накопленные сообщения OpenBabel в Python logging."""
    try:
        from openbabel import openbabel as ob
    except ImportError:
        return
    logger = logging.getLogger("cifragmenter.openbabel")
    for ob_level, level in ((ob.obError, logging.ERROR), (ob.obWarning, logging.WARNING),
                            (ob.obInfo, logging.INFO), (ob.obDebug, logging.DEBUG)):
        for message in ob.obErrorLog.GetMessagesOfLevel(ob_level):
            logger.log(level, str(message).strip())
    ob.obErrorLog.ClearLog()


@contextmanager
def worker_log_queue(level="INFO", log_file=None):
    """Один писатель файла задачи для всех процессов."""
    setup_logging(level, log_file=log_file)
    queue = multiprocessing.get_context().Queue()
    listener = QueueListener(queue, *logging.getLogger().handlers, respect_handler_level=True)
    listener.start()
    try:
        yield queue
    finally:
        listener.stop()
        queue.close()
        queue.join_thread()


def setup_logger(name, log_file="logfile.log", level=logging.INFO):
    """Получить логгер приложения; запись выполняет общий обработчик."""
    # Совместимость с существующими вызовами setup_logger(...).
    # Назначение файла задаёт setup_logging при запуске задачи.
    if not any(isinstance(h, (logging.FileHandler, QueueHandler))
               for h in logging.getLogger().handlers):
        setup_logging(logging.getLevelName(level))
    logger = logging.getLogger(name)
    _clear_handlers(logger)
    logger.setLevel(logging.NOTSET)
    logger.propagate = True
    return logger
