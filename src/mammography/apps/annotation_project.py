"""Server-controlled project selection shared by the labeling pages."""

import os
from pathlib import Path


def _guess_project_root() -> Path:
    """Default to the directory from which the server was launched."""
    return Path.cwd()


def annotation_projects() -> tuple[Path, ...]:
    """Only the server operator can grant access to additional projects."""
    configured = os.environ.get("MAMMOGRAPHY_ANNOTATION_ROOTS")
    if not configured:
        return (_guess_project_root(),)
    roots = tuple(
        Path(entry).expanduser().resolve(strict=True)
        for entry in configured.split(os.pathsep)
        if entry.strip()
    )
    if not roots or not all(root.is_dir() for root in roots):
        raise ValueError("Invalid MAMMOGRAPHY_ANNOTATION_ROOTS configuration")
    return roots


def select_project(st, key: str) -> Path:
    """Look up the selection in server configuration, never as a path."""
    projects = annotation_projects()
    current = st.session_state.get("annotation_root")
    index = next((i for i, path in enumerate(projects) if str(path) == current), 0)
    if len(projects) > 1:
        index = st.selectbox(
            "Project root",
            range(len(projects)),
            index=index,
            format_func=lambda i: str(projects[i]),
            key=key,
        )
    else:
        st.caption(f"Project root: {projects[0]}")
    if index not in range(len(projects)):
        raise ValueError("Invalid project selection")
    project = projects[index]
    st.session_state.annotation_root = str(project)
    return project
