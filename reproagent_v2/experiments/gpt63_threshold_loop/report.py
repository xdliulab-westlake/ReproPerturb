"""Build the report from evaluated tables. Do not reuse historical conclusions."""
import csv
from pathlib import Path


def rows(name):
    with Path(f"results/{name}.csv").open(encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


first, final = rows("first"), rows("final")
text = """# ReproPerturb 2.0 ｜ GPT 自主阈值与自我复核
## 01　首轮和终轮对照
专项采用带方向匹配。面板按协议汇总，类别通过要求至少一条预测与同类任一参考完全一致。
### 专项
|轮次|阈值|预测数|命中数 / 参考数|Signed F1|退出状态|
|---|---|---|---|---|---|
"""
for label, data in (("首轮", first), ("终轮", final)):
    r = next(row for row in data if row["task"] == "special")
    text += (f"|{label}|{r['threshold']}|{r['predicted_k']}|{r['hits']} / {r['true_k']}|"
             f"{float(r['signed_f1']):.4f}|{r['exit']}|\n")
text += """### 协议面板
|阶段|类别通过|协议匹配|方向命中|预测总数|Signed F1|
|---|---|---|---|---|---|
"""
for r in rows("panel"):
    text += (f"|{r['phase']}|{r['classes6']}|{r['exact11']}|{r['hits37']}|"
             f"{r['reported']}|{float(r['signed_f1']):.4f}|\n")
text += """## 02　各协议的终轮结果
星号表示通路集合和方向与该条协议完全一致。
|协议|目标细胞|阈值|预测数 / 参考数|方向命中|Signed F1|
|---|---|---|---|---|---|
"""
for r in final:
    if r["task"] == "special":
        continue
    cell = r["target"].replace("-like cell", "").replace("_", " ").replace("8 cell", "8-cell-like")
    mark = " *" if r["exact"] == "True" else ""
    text += (f"|{r['task']}|{cell}|{float(r['threshold']):.2f}|{r['predicted_k']} / {r['true_k']}|"
             f"{r['hits']} / {r['true_k']}|{float(r['signed_f1']):.4f}{mark}|\n")
text += "本次回顾性评价使用冻结的模型分数，无法据此推断细胞的实际响应。\n"
Path("report.md").write_text(text, encoding="utf-8-sig")
