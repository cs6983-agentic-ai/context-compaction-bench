import html, json, sys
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
            "<title>FP3 trace</title></head><body>"
            "<h1>FP3 episode trace</h1><table border=1 cellpadding=6>"
            + "".join(rows) + "</table></body></html>")

def main():
    path = sys.argv[1]
    out = path.replace(".jsonl", ".html")
    with open(out, "w") as f:
        f.write(render_html(read_trace(path)))
    print(f"wrote {out}")

if __name__ == "__main__":
    main()
