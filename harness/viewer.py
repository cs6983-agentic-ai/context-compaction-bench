"""Trace -> one HTML table, one row per record (FP3 viewer; the full viewer is a later task).

Usage: python -m harness.viewer results/<run>/episodes/<id>.trace.jsonl.gz
writes <id>.trace.html next to the trace. Reads gzipped or plain JSONL (trace.read_trace).
"""
import html
import json
import sys

from harness.trace import read_trace


def render_html(records: list[dict]) -> str:
    rows = []
    for r in records:
        kind = r.get("kind", "")
        body = html.escape(json.dumps({k: v for k, v in r.items() if k != "kind"}))
        css = {"compaction": "#fde", "end": "#dfd"}.get(kind, "#eef")
        rows.append(f'<tr style="background:{css}"><td><b>{html.escape(kind)}</b></td>'
                    f'<td><pre>{body}</pre></td></tr>')
    return ("<!doctype html><html><head><meta charset='utf-8'>"
            "<title>FP4 trace</title></head><body>"
            "<h1>FP4 episode trace</h1><table border=1 cellpadding=6>"
            + "".join(rows) + "</table></body></html>")


def main(argv=None) -> str:
    path = (argv if argv is not None else sys.argv[1:])[0]
    stem = path.removesuffix(".gz").removesuffix(".jsonl")
    out = stem + ".html"
    with open(out, "w") as f:
        f.write(render_html(read_trace(path)))
    print(f"wrote {out}")
    return out


if __name__ == "__main__":
    main()
