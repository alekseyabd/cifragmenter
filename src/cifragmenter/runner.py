from __future__ import annotations
import logging
import json
import traceback
from pathlib import Path
import os
import re
import pandas as pd
import numpy as np
import shutil
import math
from copy import deepcopy
from datetime import datetime

from pymatgen.analysis.chemenv.coordination_environments.chemenv_strategies import SimplestChemenvStrategy
from pymatgen.analysis.chemenv.coordination_environments.coordination_geometry_finder import LocalGeometryFinder
from pymatgen.analysis.chemenv.coordination_environments.structure_environments import LightStructureEnvironments
from pymatgen.core.structure import Structure, Molecule
from pymatgen.core.periodic_table import Element
from pymatgen.analysis.local_env import VoronoiNN
from pymatgen.analysis.graphs import MoleculeGraph
from pymatgen.analysis.local_env import OpenBabelNN
from pymatgen.io.babel import BabelMolAdaptor
from pymatgen.io.cif import CifParser

import openbabel
from openbabel import pybel
from rdkit import Chem
from rdkit.Chem import AllChem, MolStandardize, rdDetermineBonds, rdFMCS
from rich import print
from rich.table import Table
from rich.progress import track
from concurrent.futures import ProcessPoolExecutor, as_completed
import networkx as nx

import os
import sys
from pathlib import Path
import ast

import logging
import signal
log = logging.getLogger("cifragmenter")
import traceback





if os.name == "nt":
    # Добавляем папку с DLL conda-forge в PATH на уровне процесса
    conda_lib_bin = Path(sys.prefix) / "Library" / "bin"
    if conda_lib_bin.exists() and str(conda_lib_bin) not in os.environ.get("PATH", ""):
        os.environ["PATH"] = f"{conda_lib_bin};{os.environ.get('PATH', '')}"    
    os.environ.setdefault("BABEL_DATADIR", str(Path(sys.prefix) / "Library" / "share" / "openbabel"))

PROJECT_ROOT = Path.cwd()
from .logging_conf import setup_logger, setup_logging, flush_native_logs, worker_log_queue
logger = setup_logger('logfile', 'logfile.log')

from .functions import cif_to_mol, sdf_io

def merge_sdf(input_files, output_file):
    """Объединить файлы со сквозной нумерацией, сохранив блоки связей."""
    return sdf_io.merge_sdf(input_files, output_file)

def process_one_cif(args):
    (cif_path, ccdc_chemical_name_systematic, db_code_pattern, min_occ, fragment_type, property, TIMEOUT, uniq_fragments, log_level, average_values) = args
    setup_logging(log_level)
    cif_path = Path(cif_path)
    try:
        res = cif_to_mol.cif_to_mols(str(cif_path), cif_path.name, ccdc_chemical_name_systematic, db_code_pattern, min_occ, fragment_type, property, uniq_fragments, average_values)
        if res != False:
            # Стандартный pickle RDKit Mol теряет пользовательские свойства
            # при передаче через ProcessPoolExecutor. Передаём явные bytes
            # с атомными, молекулярными и связевыми свойствами.
            serialized = []
            for index, mol in enumerate(res):
                if mol.HasProp("normalization_status") and not mol.GetBoolProp("normalization_status"):
                    reason = mol.GetProp("normalization_error") if mol.HasProp("normalization_error") else "причина не указана"
                    log.warning("%s, фрагмент %s: кратности не определены: %s", cif_path.name, index, reason)
                serialized.append(mol.ToBinary(Chem.PropertyPickleOptions.AllProps))
            return {"status": "ok", "cif_name": cif_path.name, "cif_path": str(cif_path), "serialized_mols": serialized}
        else:
            return {"status": "error", "cif_name": cif_path.name, "cif_path": str(cif_path), "serialized_mols": []}
    except Exception:
        logger.exception("Ошибка обработки CIF %s", cif_path)
        return {"status": "error", "cif_name": cif_path.name, "cif_path": str(cif_path), "serialized_mols": []}
    finally:
        flush_native_logs()

def run(
    input_file: Path,
    ccdc_chemical_name_systematic: str = "_chemical_name_systematic",
    db_code_pattern: str = "_database_code_depnum_ccdc_archive",
    min_occ: float = 0.5,
    fragment_type: str = "coord",
    property: str = "melting_point",
    TIMEOUT: int = 3000,
    n_jobs: int | None = None,
    uniq_fragments: str = "chem",
    log_level: str = "INFO",
    average_values: str = "y"
) -> int:
    input_dir = Path(input_file)
    if not input_dir.is_dir():
        setup_logging(log_level)
        logger.error("Папка %s не найдена", input_dir)
        return 2
    log_path = input_dir / datetime.now().strftime("task_%Y%m%d_%H%M%S_%f.log")
    setup_logging(log_level, log_file=log_path)
    logger.info("Начало задачи. Папка %s, fragment_type=%s, uniq_fragments=%s, average_values=%s",
                input_dir.resolve(), fragment_type, uniq_fragments, average_values)
    print(f"[blue]Запуск CiFragmenter в папке [bold]{input_file}[/bold][/blue]")
    for d in ["done", "error", "mols", "timeout"]: (input_dir / d).mkdir(exist_ok=True)
    cif_files = sorted(input_dir.glob("*.cif"))
    n_jobs = max(1, (os.cpu_count() or 1) - 1) if n_jobs is None else n_jobs
    tasks = [(str(c), ccdc_chemical_name_systematic, db_code_pattern, min_occ, fragment_type, property, TIMEOUT, uniq_fragments, log_level, average_values) for c in cif_files]
    num_ok, num_err, num_timeout = 0, 0, 0
    with worker_log_queue(log_level, log_file=log_path) as log_queue, ProcessPoolExecutor(
        max_workers=n_jobs, initializer=setup_logging, initargs=(log_level, log_queue),
    ) as executor:
        futures = {executor.submit(process_one_cif, t): Path(t[0]) for t in tasks}
        for future in track(as_completed(futures), total=len(futures), description="Фрагментация..."):
            cif_path = futures[future]
            try:
                result = future.result(timeout=TIMEOUT)
            except TimeoutError:
                num_timeout += 1
                if cif_path.exists(): shutil.move(str(cif_path), str(input_dir / "timeout" / cif_path.name))
                continue
            except Exception:
                logger.exception("Ошибка рабочего процесса для CIF %s", cif_path)
                num_err += 1
                if cif_path.exists(): shutil.move(str(cif_path), str(input_dir / "error" / cif_path.name))
                continue
            if result["status"] == "error":
                num_err += 1
                if cif_path.exists(): shutil.move(str(cif_path), str(input_dir / "error" / cif_path.name))
                continue
            molecules = [Chem.Mol(payload) for payload in result["serialized_mols"]]
            sdf_io.write_sdf(molecules, f"{input_dir}/mols/{cif_path.stem}.sdf")
            num_ok += 1
            if cif_path.exists(): shutil.move(str(cif_path), str(input_dir / "done" / cif_path.name))
    sdfs = sorted((input_dir / "mols").glob("*.sdf"))
    merge_sdf(sdfs, f"{input_dir}/result.sdf")
    # Ненормализованные фрагменты тоже допустимы в выходном файле;
    # здесь читаем его только для подсчёта, без повторной нормализации.
    result = sdf_io.read_sdf(f"{input_dir}/result.sdf", sanitize=False)
    table = Table(title="Результаты")
    table.add_column("Всего cif"); table.add_column("Успешно"); table.add_column("Ошибка"); table.add_column("Таймаут"); table.add_column("Фрагментов")
    table.add_row(str(len(cif_files)), str(num_ok), str(num_err), str(num_timeout), str(len(result)))
    print(table); print("[green]Готово[/green]")
    logger.info("Задача завершена. Всего CIF: %s, успешно: %s, ошибок: %s, таймаутов: %s, фрагментов: %s",
                len(cif_files), num_ok, num_err, num_timeout, len(result))
    print(f"Лог задачи: {log_path}")
    return 0
