"""Analytics: SQL metrics over the collected data and a self-contained HTML dashboard.

    python -m referral_finder.analytics --db data/messages.db --out reports/dashboard.html

See ``ANALYSIS.md`` for the metric definitions and the current conclusions.
"""

from .dashboard import render_html, write_html
from .metrics import collect
from .snapshot import open_snapshot

__all__ = ["collect", "open_snapshot", "render_html", "write_html", "build_dashboard"]


def build_dashboard(db_path, out_path, **options):
    """Snapshot ``db_path``, collect metrics and write the HTML to ``out_path``."""
    from .__main__ import build

    return build(db_path, out_path, **options)
