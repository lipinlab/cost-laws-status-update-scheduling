#!/usr/bin/env python3
"""claim_trace4.py -- final claim tracer (notation-tolerant)."""
import os
import re
import sys

num_md, tex_path, root = sys.argv[1], sys.argv[2], sys.argv[3]
OLD_TEX = "./legacy_main.tex"
ALIAS = {
    "MANIFEST.txt": os.path.join(root, "data/MANIFEST.txt"),
    "analysis.txt": os.path.join(root, "results_sem/analysis.txt"),
}

BSL = chr(92)

def strip_cites(s):
    pat = re.compile(chr(92) + chr(92) + '(?:cite|ref|label)' + chr(92) + chr(123) + '[^' + chr(125) + ']*' + chr(92) + chr(125))
    return pat.sub('', s)
def clean(s):
    s = re.sub(re.escape(BSL) + r"times\s*10\^\{?", "e", s)
    s = s.replace("×10^", "e").replace("×10", "e")
    s = re.sub(r"10\^-(\d+)", r"1e-\1", s)
    for ch in ("}", "{", ",", "$", "~", BSL):
        s = s.replace(ch, "")
    s = s.replace("%", "")
    s = s.replace("--", " ")
    s = re.sub(r"10\^-(\d+)", r"1e-\1", s)
    s = re.sub(r"10\^(\d+)", r"1e\1", s)
    s = re.sub(r"(\d)\s+e(-?\d)", r"\1e\2", s)
    return s

def nums(s):
    s = clean(s)
    out = []
    for m in re.findall(r"(-?\d+\.?\d*(?:e-?\d+)?)([kM])?", s):
        try:
            v = float(m[0])
            if m[1] == "k":
                v *= 1e3
            elif m[1] == "M":
                v *= 1e6
            out.append(v)
        except ValueError:
            pass
    return out

def resolve(s):
    s = s.strip().lstrip("*").strip()
    s = re.split(r"\s*[;〈(（]\s*", s)[0].strip()
    for k, v in ALIAS.items():
        if s == k or s.startswith(k + " ") or s.startswith(k + "."):
            return v
    if s.startswith("main.tex"):
        return OLD_TEX
    s2 = s.replace("exp/", "")
    tok = s2.split()[0] if s2.split() else s2
    for c in (os.path.join(root, tok), s):
        if os.path.isfile(c):
            return c
    base = os.path.basename(tok)
    for dp, dn, fn in os.walk(root):
        if base in fn:
            return os.path.join(dp, base)
    return None

def match(v, h_nums):
    if v == 0:
        return any(h == 0 for h in h_nums)
    for hv in h_nums:
        for c in (v, v / 100.0, v * 100.0):
            if c == 0 or hv == 0:
                continue
            if abs(hv - c) / abs(c) < 2e-3:
                return True
    return False

rows = []
for ln in open(num_md):
    if ln.count("|") < 2 or ln.strip().startswith("#"):
        continue
    rows.append([p.strip() for p in ln.split("|")])

cache = {}
ok = missing = derived = skipped = counted = 0
problems = []
for parts in rows:
    val, src = parts[0], parts[1]
    if not val or set(val) <= set("- |") or val == "值":
        skipped += 1
        continue
    if "派生" in src or "derived" in src.lower() or "相减" in src:
        derived += 1
        continue
    if re.search(r"[\d,]+\s*(行|runs)", val) and ("jsonl" in src or "run.log" in src or "行" in src or "runs" in src):
        counted += 1
        continue
    vns = nums(val)
    if not vns:
        skipped += 1
        continue
    srcs = re.split(r"\s*[;,+]\s*|\s+and\s+|、", src)
    found = False
    for s in srcs:
        p = resolve(s)
        if p is None:
            continue
        if p not in cache:
            txt = open(p, errors="ignore").read()
            cache[p] = nums(txt)
        if all(match(v, cache[p]) for v in vns):
            found = True
            break
    if found:
        ok += 1
    else:
        missing += 1
        problems.append((val, src))

print(f"[claim-trace4] rows={len(rows)} ok={ok} derived={derived} counted={counted} skipped={skipped} MISSING={missing}")
for v, s in problems[:25]:
    print("   !!", v[:42], "|", s[:66])

# ---- 反向覆盖（2026-12-11 补）：稿面数字必须落账 ----
# 治理洞：主循环只查「账行->证据文件」，稿面未注册数天然绕检（Law 4 边际四值实锤漏网）。
# 圆整容差 5e-2：稿面两位有效数字圆整与账面精确值的合法差距；严容差仍用于账->证据方向。
def match_loose(v, h_nums, tol=5e-2):
    if v == 0:
        return any(h == 0 for h in h_nums)
    for hv in (abs(h) for h in h_nums):
        for c in (v, v / 100.0, v * 100.0):
            if c == 0 or hv == 0:
                continue
            if abs(hv - c) / abs(c) < tol:
                return True
    return False

row_vals = []
for parts in rows:
    row_vals.extend(nums(parts[0]))

def _suppress(tv):
    a = abs(tv)
    if a <= 10 and a == int(a):
        return True
    return 1900 <= a <= 2099 and a == int(a)

texdir = os.path.dirname(os.path.abspath(num_md))
for texname in ("paper_B.tex", "paper_B_TCCN.tex"):
    tp = os.path.join(texdir, texname)
    if not os.path.isfile(tp):
        continue
    body = open(tp, errors="ignore").read().split("\\begin{thebibliography}")[0]
    body = re.sub(r"\\begin\{tabular\}[^\n]*", "", body)  # 栏宽（p{3.2cm} 等）=排版非主张
    seen = set()
    unreg = []
    for v in nums(clean(strip_cites(body))):
        # 幅值口径：稿面负号=降幅写法（-28.7%），账面存幅值；符号核验属人工/账面层
        if _suppress(v) or match_loose(abs(v), row_vals):
            continue
        k = round(v, 12)
        if k not in seen:
            seen.add(k)
            unreg.append(v)
    print(f"[reverse] {texname}: UNREGISTERED={len(unreg)}")
    for v in unreg[:40]:
        print("   ??", v)
