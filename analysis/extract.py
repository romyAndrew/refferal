"""Read the aggregate data embedded in a dashboard HTML file."""
import json
import re
import sys


def load(path):
    html = open(path, encoding="utf-8").read()
    m = re.search(r'<script type="application/json" id="dashboard-data">(.*?)</script>', html, re.S)
    return json.loads(m.group(1).replace("<\\/", "</"))
if __name__ == "__main__":
    for p in sys.argv[1:]:
        d = load(p)
        print("==", p)
        print("meta:", d["meta"])
        print("overview:", d["overview"])
        for k, v in d.items():
            if isinstance(v, list):
                print(f"  {k}: {len(v)} rows; keys={list(v[0].keys()) if v else []}")
            elif k not in ("meta", "overview"):
                print(f"  {k}: {type(v).__name__} {str(v)[:200]}")
