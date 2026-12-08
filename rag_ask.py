#!/usr/bin/env python3
"""blog-rag：对自己的博客做语义检索（纯本地离线，无网络请求）
用法: rag_ask.py "问题" [更多问题...]   环境变量: BLOG_DIR(默认 ~/Desktop/GYZApp), TOP_K(默认4)
输出: stderr = 检索过程；stdout = Top-K 片段 JSON（供上层拼接 Prompt 或人工阅读）
"""
import re, html, os, sys, json

MODEL_EMB = 'BAAI/bge-small-zh-v1.5'
BLOG_DIR = os.environ.get('BLOG_DIR', os.path.expanduser('~/Desktop/GYZApp'))
TOP_K = int(os.environ.get('TOP_K', '4'))

def strip_tags(s):
    s = re.sub(r'<(script|style)[^>]*>.*?</\1>', '', s, flags=re.S)
    s = re.sub(r'<h3[^>]*>', ' § ', s)
    s = re.sub(r'</h3>', '：', s)
    s = re.sub(r'<li[^>]*>', '\n· ', s)
    s = re.sub(r'<(tr|p|pre|div|table|ul|blockquote)[^>]*>', '\n', s)
    s = re.sub(r'</(td|th)>', ' | ', s)
    s = re.sub(r'<[^>]+>', '', s)
    s = html.unescape(s)
    s = re.sub(r'[ \t]+', ' ', s)
    return re.sub(r'\n\s*\n+', '\n', s).strip()

def load_articles():
    arts = []
    names = sorted(n for n in os.listdir(BLOG_DIR) if n.startswith('blog-') and n.endswith('.html'))
    for name in names:
        path = os.path.join(BLOG_DIR, name)
        s = open(path, encoding='utf-8').read()
        t = re.search(r'<h1 class="article-title">(.*?)</h1>', s, re.S)
        title = html.unescape(strip_tags(t.group(1))).strip() if t else name
        d = re.search(r'<div class="article-date">\s*(\d{4}\.\d{2})', s)
        date = d.group(1) if d else ''
        bq = re.search(r'<blockquote>(.*?)</blockquote>', s, re.S)
        intro = re.sub(r'\s+', ' ', strip_tags(bq.group(1))).strip() if bq else ''
        body = s.split('</blockquote>', 1)[-1].split('article-end', 1)[0]
        parts = re.split(r'(<h2>.*?</h2>)', body, flags=re.S)
        secs, cur, buf = [], '概述', []
        for seg in parts:
            m = re.match(r'<h2>(.*?)</h2>', seg, re.S)
            if m:
                if buf:
                    secs.append((cur, strip_tags(''.join(buf))))
                cur = html.unescape(strip_tags(m.group(1))).strip()
                buf = []
            else:
                buf.append(seg)
        if buf:
            secs.append((cur, strip_tags(''.join(buf))))
        arts.append({'file': name, 'title': title, 'date': date, 'intro': intro, 'sections': secs})
    return arts

def main():
    query = ' '.join(sys.argv[1:]).strip()
    if not query:
        print('用法: rag_ask.py "问题" [更多问题...]'); return
    arts = load_articles()
    chunks = []
    for a in arts:
        chunks.append({'a': a, 'section': '文章概览', 'text': f"《{a['title']}》（{a['date']}）摘要：{a['intro']}"})
        for name, body in a['sections']:
            if len(body) >= 40:
                chunks.append({'a': a, 'section': name, 'text': f"《{a['title']}》· {name}\n\n{body}"})
    print(f'[语料] {len(arts)} 篇文章 / {len(chunks)} chunks', file=sys.stderr)

    from fastembed import TextEmbedding
    import numpy as np
    model = TextEmbedding(MODEL_EMB)
    qv = np.asarray(list(model.embed([query]))[0], dtype=np.float32)
    texts = [c['text'] for c in chunks]
    dvs = np.asarray(list(model.embed(texts)), dtype=np.float32)
    dvs /= np.maximum(np.linalg.norm(dvs, axis=1, keepdims=True), 1e-9)
    qn = qv / max(float(np.linalg.norm(qv)), 1e-9)
    scores = dvs @ qn
    top = np.argsort(-scores)[:TOP_K]

    out = []
    print('[检索] 语义 Top-%d（余弦）:' % TOP_K, file=sys.stderr)
    for rank, idx in enumerate(top, 1):
        c = chunks[idx]
        line = f"《{c['a']['title']}》· {c['section']}"
        print(f'  {rank}. {line} (score={scores[idx]:.3f})', file=sys.stderr)
        out.append({'rank': rank, 'score': round(float(scores[idx]), 3),
                    'file': c['a']['file'], 'title': c['a']['title'],
                    'section': c['section'], 'date': c['a']['date'],
                    'url': f"https://bayshier.github.io/GYZApp/{c['a']['file']}",
                    'text': c['text'][:1500]})
    print(json.dumps(out, ensure_ascii=False, indent=1))

if __name__ == '__main__':
    main()
