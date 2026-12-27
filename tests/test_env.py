import os
import shutil
import subprocess
import sys
from pathlib import Path

import stocksense


def test_prepare_sees_dotenv_values(tmp_path):
    shutil.copytree(Path(stocksense.__file__).parent, tmp_path / "src" / "stocksense")
    (tmp_path / ".env").write_text("GEMINI_API_KEY=dummy\nSTOCKSENSE_DB=data/from_dotenv.db\n")
    env = {k: v for k, v in os.environ.items() if k not in ("GEMINI_API_KEY", "GOOGLE_API_KEY", "STOCKSENSE_DB")}
    env["PYTHONPATH"] = str(tmp_path / "src")
    code = "from stocksense import cli, db, rag; print(cli.__file__, rag._has_key(), db.DEFAULT_DB)"
    out = subprocess.run([sys.executable, "-c", code], env=env, cwd=tmp_path, capture_output=True, text=True, check=True).stdout
    assert str(tmp_path) in out
    assert out.split()[-2:] == ["True", "data/from_dotenv.db"]
