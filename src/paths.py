"""Path discovery helpers for portable notebooks and scripts."""

from __future__ import annotations

from pathlib import Path


def find_project_dir(start=None) -> Path:
    """Find the project directory from common notebook/script locations."""

    search_roots = []
    if start is not None:
        start_path = Path(start).resolve()
        search_roots.extend([start_path, *start_path.parents])

    cwd = Path.cwd().resolve()
    search_roots.extend([cwd, *cwd.parents])

    seen = set()
    for root in search_roots:
        if root in seen:
            continue
        seen.add(root)

        if (root / "src" / "paths.py").is_file() and (root / "notebooks").is_dir():
            return root

        plan_dir = root / "plan"
        if (plan_dir / "src").exists():
            return plan_dir

    raise FileNotFoundError(
        "Không tìm thấy thư mục dự án chứa src/ và notebooks/. "
        "Hãy chạy notebook từ thư mục dự án hoặc notebook bên trong dự án."
    )
