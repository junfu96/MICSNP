import csv
import logging
import os
from datetime import datetime


def make_logger(log_dir, name):
    os.makedirs(log_dir, exist_ok=True)
    logger = logging.getLogger(name + "_" + datetime.now().strftime("%H%M%S%f"))
    logger.setLevel(logging.INFO)
    logger.propagate = False
    fmt = logging.Formatter("%(asctime)s | %(levelname)s | %(message)s")
    # Preserve every invocation's log instead of silently overwriting the
    # previous run.log when a seed/configuration is rerun.
    log_name = "run_{}.log".format(datetime.now().strftime("%Y%m%d_%H%M%S_%f"))
    fh = logging.FileHandler(os.path.join(log_dir, log_name), mode="x", encoding="utf-8")
    fh.setFormatter(fmt)
    sh = logging.StreamHandler()
    sh.setFormatter(fmt)
    logger.addHandler(fh)
    logger.addHandler(sh)
    return logger


def write_epoch_csv(path, rows):
    if not rows:
        return
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
