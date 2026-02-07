import os
from pathlib import Path

from joblib import Parallel, delayed
from loguru import logger

if __name__ == "__main__":

    target_dir = Path("/workspace/dl/BDSE_DL_v2024.09/")

    paths = list(target_dir.glob("**/._*"))
    logger.info(f"Number of junk files to be deleted={len(paths)}")

    # for path in paths:
    # os.remove(path)

    Parallel(n_jobs=8)(delayed(os.remove)(path) for path in paths)

    paths = list(target_dir.glob("**/._*"))
    logger.info(f"Number of junk files after junk removal={len(paths)}")
    logger.info(f"Number of junk files after junk removal={len(paths)}")
