"""Regenerate a self-contained replay from the synthetic data only."""
from html import escape
from pathlib import Path

from newsqa import SAMPLE, Index, excerpt, load, respond

QUESTIONS = [
    ("松湾图书馆夜读开放到几点？", "fact"),
    ("松湾图书馆夜读有哪些配套服务？", "open"),
    ("晴石公园雨水花园有什么作用？", "fact"),
    ("火星探测器何时抵达？", "fact"),
]
PAGE = """<!doctype html>
<html lang="zh-CN"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>新闻问答 · 检索回放</title>
<style>
:root{color-scheme:light dark;--paper:#faf8f1;--ink:#252721;--dim:#676863;--red:#a3321e;--rule:#d7d4ca}
@media(prefers-color-scheme:dark){:root{--paper:#1d201e;--ink:#f0f0e8;--dim:#c7c5bc;--red:#ff997f;--rule:#474b46}}
*{box-sizing:border-box}
body{max-width:730px;margin:0 auto;padding:5vh 22px;color:var(--ink);background:var(--paper);font:16px/1.75 system-ui,sans-serif}
header{border-top:4px solid;padding:18px 0}
nav{display:flex;justify-content:space-between;margin:0 0 12px}
a{color:var(--red);text-underline-offset:3px;font-size:14px}
h1{font:700 clamp(28px,6vw,40px)/1.35 Georgia,"Songti SC",serif;margin:0}
small,p{color:var(--dim);font-size:14px}
details>small{display:flex;flex-wrap:wrap;gap:0 14px}
strong,b,summary::marker{color:var(--red)}
summary{cursor:pointer;font-weight:600;padding:15px 0}
summary:hover,details[open] summary{color:var(--red)}
details,footer{border-top:1px solid var(--rule)}
article{margin:4px 0 22px;padding-left:14px;border-left:3px solid var(--red)}
blockquote{margin:0 0 8px}p{margin:8px 0}
th,td{font-size:14px;padding:6px 0;text-align:left;border-bottom:1px dotted var(--rule)}
tr:last-child td{border:none}td:nth-child(n+2),th:nth-child(n+2){text-align:right;font-variant-numeric:tabular-nums;padding-left:8px}
table{border-collapse:collapse;width:100%;margin:0 0 24px}footer{padding:12px 0}
</style>
<nav aria-label="相关链接"><a href="https://cskong-ruc.github.io/#projects">← 返回主页</a>
<a href="https://github.com/CSKong-ruc/cskong-ruc.github.io/tree/main/projects/news-qa">项目源码 ↗</a></nav>
<header><h1>新闻问答 <strong>·</strong> 检索回放</h1>
<p>12 篇原创模拟报道，均为虚构。选择问题，查看 Python 实际检索出的原文和排序。</p></header>
"""


def render(index, question, mode, first):
    n, hits = index.search(question)
    caption, ids = respond(question, hits, mode)
    tag = "开放题" if mode == "open" else "事实题"
    parts = [f'<details name="query"{" open" if first else ""}>',
             f"<summary>{escape(question)}</summary>",
             f"<small><span>{tag}</span><span>BM25 召回 {n} 篇</span><span>TF-IDF 保留 {len(hits)} 篇</span></small>",
             f"<p>{caption}</p>"]
    for i in ids:
        a = hits[i-1].article
        parts.append(f"<article><blockquote>{escape(excerpt(a['text'], question, 180))}</blockquote>"
                     f"<small>[{i}] {escape(a['title'])} · {escape(a['date'])}</small></article>")
    if hits:
        parts.append("<table><tr><th>重排后的报道</th><th>BM25</th><th>余弦值</th></tr>")
        for i, hit in enumerate(hits, 1):
            parts.append(f"<tr><td>{i}. {escape(hit.article['title'])}</td>"
                         f"<td>{hit.bm25:.3f}</td><td>{hit.cosine:.3f}</td></tr>")
        parts.append("</table>")
    return "\n".join(parts) + "</details>\n"


if __name__ == "__main__":
    index = Index(load(SAMPLE))
    path = Path(__file__).parent / "demo" / "index.html"
    path.parent.mkdir(exist_ok=True)
    rows = "".join(render(index, q, m, i == 0) for i, (q, m) in enumerate(QUESTIONS))
    path.write_text(PAGE + rows + "<footer><small>这里只回放离线检索，未调用语言模型。"
                    "可运行 newsqa.py 自由提问。</small></footer></html>\n", encoding="utf-8")
