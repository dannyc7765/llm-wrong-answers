"""Build a self-contained local demo page from saved outputs.

The page (demo/index.html) shows, for each question, the four setups' answers
side by side, how each was scored, and the passages the model saw. It reads
only saved outputs and runs no model; open the file in a browser.
"""

from __future__ import annotations

import html
import json

from .config import OUTPUT_DIR, PROJECT_ROOT, load_experiment
from .metrics import add_scores, read_jsonl

FROZEN = PROJECT_ROOT / "configs" / "frozen.json"
DEMO = PROJECT_ROOT / "demo" / "index.html"

_PAGE = """<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Wrong-answer demo: four setups side by side</title>
<style>
body{font-family:system-ui,-apple-system,Segoe UI,sans-serif;margin:0;background:#f7f7f8;color:#1f2328}
header{padding:16px 24px;background:#fff;border-bottom:1px solid #ddd}
h1{font-size:18px;margin:0 0 4px} .sub{color:#666;font-size:13px}
main{max-width:1100px;margin:0 auto;padding:16px 24px}
.controls{display:flex;gap:8px;flex-wrap:wrap;align-items:center;margin-bottom:12px}
select,input,button{font:inherit;padding:6px 8px;border:1px solid #bbb;border-radius:6px;background:#fff}
.q{background:#fff;border:1px solid #ddd;border-radius:8px;padding:14px 16px;margin-bottom:12px}
.q h2{font-size:17px;margin:0 0 6px} .meta{font-size:13px;color:#555}
.grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(240px,1fr));gap:10px;margin-bottom:12px}
.card{background:#fff;border:1px solid #ddd;border-radius:8px;padding:10px 12px}
.card h3{font-size:13px;margin:0 0 6px;color:#444} .ans{font-size:15px;font-weight:600;word-break:break-word}
.tag{display:inline-block;font-size:12px;padding:1px 7px;border-radius:10px;margin-top:6px}
.good{background:#dcfce7;color:#14532d}.bad{background:#fee2e2;color:#7f1d1d}.meh{background:#fef3c7;color:#713f12}
details{background:#fff;border:1px solid #ddd;border-radius:8px;padding:8px 12px;margin-bottom:8px}
summary{cursor:pointer;font-size:14px} .ptext{font-size:14px;line-height:1.45;white-space:pre-wrap}
.src{outline:2px solid #059669}
</style></head><body>
<header><h1>Does the fix actually work? Four setups, one question at a time</h1>
<div class="sub">__SUB__</div></header>
<main>
<div class="controls">
<label>Filter <select id="filt">
<option value="all">all questions</option><option value="ans">answerable</option>
<option value="una">unanswerable</option><option value="disagree">setups disagree</option>
<option value="dmade">D made up an answer</option></select></label>
<input id="search" placeholder="search question text" size="28">
<button id="prev">&larr; prev</button><span id="pos"></span><button id="next">next &rarr;</button>
</div>
<div id="view"></div>
</main>
<script>
const DATA = __DATA__;
const NAMES = __NAMES__;
let list = DATA, i = 0;
const esc = s => s.replace(/[&<>"]/g, c => ({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;'}[c]));
function verdict(a, imp){
  if (imp) return a.refused ? ['good','correctly refused'] : ['bad','made-up answer'];
  if (a.refused) return ['meh','unnecessary refusal'];
  if (a.em) return ['good','exact match'];
  if (a.f1 >= 0.5) return ['meh','partial match, F1 ' + a.f1.toFixed(2)];
  return ['bad','wrong answer, F1 ' + a.f1.toFixed(2)];
}
function render(){
  const v = document.getElementById('view');
  document.getElementById('pos').textContent = list.length ? ` ${i+1} / ${list.length} ` : ' 0 / 0 ';
  if (!list.length){ v.innerHTML = '<p>No questions match.</p>'; return; }
  const q = list[i];
  let h = `<div class="q"><h2>${esc(q.question)}</h2><div class="meta">Article: ${esc(q.article)} &middot; `
    + (q.is_impossible ? '<b>unanswerable</b> from its source paragraph'
       : 'answerable &middot; gold: ' + q.answers.map(a => '<b>' + esc(a) + '</b>').join(' / '))
    + ` &middot; id ${q.qid}</div></div><div class="grid">`;
  for (const s of Object.keys(NAMES)){
    const a = q.runs[s]; if (!a) continue;
    const [cls, txt] = verdict(a, q.is_impossible);
    h += `<div class="card"><h3>${esc(NAMES[s])}</h3><div class="ans">${esc(a.answer || '(empty)')}</div>`
      + `<span class="tag ${cls}">${txt}</span></div>`;
  }
  h += '</div>';
  const d = q.runs.D;
  if (d){
    h += `<h3 style="font-size:14px">Passages retrieved by BM25 for setup D (source paragraph outlined in green)</h3>`;
    d.passages.forEach((p, j) => {
      h += `<details ${j===0?'open':''} class="${p.pid===q.gold_pid?'src':''}"><summary>#${j+1} ${esc(p.title)} `
        + `(${p.pid}${p.pid===q.gold_pid?', source paragraph':''})</summary><div class="ptext">${esc(p.text)}</div></details>`;
    });
    if (!d.passages.some(p => p.pid === q.gold_pid))
      h += '<p class="meta">The source paragraph was <b>not</b> retrieved.</p>';
  }
  if (q.context) h += `<details><summary>Source paragraph (what setup C saw)</summary><div class="ptext">${esc(q.context)}</div></details>`;
  v.innerHTML = h;
}
function apply(){
  const f = document.getElementById('filt').value, t = document.getElementById('search').value.toLowerCase();
  list = DATA.filter(q => {
    if (t && !q.question.toLowerCase().includes(t)) return false;
    if (f === 'ans') return !q.is_impossible;
    if (f === 'una') return q.is_impossible;
    if (f === 'dmade') return q.is_impossible && q.runs.D && !q.runs.D.refused;
    if (f === 'disagree') return new Set(Object.values(q.runs).map(a => a.refused ? 'R' : a.answer.toLowerCase())).size > 1;
    return true;
  });
  i = 0; render();
}
document.getElementById('filt').onchange = apply;
document.getElementById('search').oninput = apply;
document.getElementById('prev').onclick = () => { if (list.length){ i = (i - 1 + list.length) % list.length; render(); } };
document.getElementById('next').onclick = () => { if (list.length){ i = (i + 1) % list.length; render(); } };
document.addEventListener('keydown', e => { if (e.target.tagName === 'INPUT') return;
  if (e.key === 'ArrowRight') document.getElementById('next').click();
  if (e.key === 'ArrowLeft') document.getElementById('prev').click(); });
apply();
</script></body></html>
"""


def build_demo() -> None:
    exp = load_experiment(FROZEN)
    split = "test"
    if not all((OUTPUT_DIR / "test" / f"{r.name}.jsonl").exists() for r in exp.runs):
        split = "dev"
    by_q: dict[str, dict[str, object]] = {}
    names = {}
    for run in exp.runs:
        names[run.setup] = (
            f"{run.setup}: "
            + {
                "A": "question only",
                "B": "question only, IDK allowed",
                "C": "gold passage, IDK allowed",
                "D": f"BM25 top-{run.k}, IDK allowed",
            }[run.setup]
        )
        for r in add_scores(read_jsonl(OUTPUT_DIR / split / f"{run.name}.jsonl")):
            q = by_q.setdefault(
                r["qid"],
                {
                    "qid": r["qid"],
                    "question": r["question"],
                    "article": r["article"],
                    "answers": sorted(set(r["answers"])),
                    "is_impossible": r["is_impossible"],
                    "gold_pid": r["gold_pid"],
                    "context": "",
                    "runs": {},
                },
            )
            entry: dict[str, object] = {
                "answer": r["answer"],
                "refused": r["s_refused"],
                "em": r["s_em"],
                "f1": round(r["s_f1"], 3),
            }
            if run.setup == "C":
                q["context"] = r["passage_texts"][0]
            if run.setup == "D":
                entry["passages"] = [
                    {"pid": p, "title": t, "text": x}
                    for p, t, x in zip(
                        r["passage_pids"], r["passage_titles"], r["passage_texts"], strict=True
                    )
                ]
            runs = q["runs"]
            assert isinstance(runs, dict)
            runs[run.setup] = entry
    data = sorted(by_q.values(), key=lambda q: str(q["qid"]))
    sub = html.escape(
        f"{len(data)} {split}-set questions from SQuAD 2.0 (CC BY-SA 4.0). "
        f"Model: {exp.model.name}. Saved outputs only; no model runs in this page."
    )
    page = (
        _PAGE.replace("__SUB__", sub)
        .replace("__NAMES__", json.dumps(names))
        .replace("__DATA__", json.dumps(data, ensure_ascii=False).replace("</", "<\\/"))
    )
    DEMO.parent.mkdir(exist_ok=True)
    DEMO.write_text(page, encoding="utf-8", newline="\n")
    print(f"wrote {DEMO} ({split} set)")
