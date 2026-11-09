"""Build report.tex (pgfplots figures from the stored JSON; no matplotlib needed)."""
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
r15 = json.loads((HERE / "fixed_path_r1.5.json").read_text(encoding="utf-8"))
r20 = json.loads((HERE / "fixed_path_r2.0.json").read_text(encoding="utf-8"))
retry = json.loads((HERE / "fixed_path_retry.json").read_text(encoding="utf-8"))
for row in retry:
    for rows in (r15, r20):
        for i, old in enumerate(rows):
            if old["r"] == row["r"] and old["L"] == row["L"]:
                rows[i] = {**old, **row}  # components of the failed run are not kept
fine = json.loads((HERE / "fixed_path_r2.0_mesh14_24_64.json").read_text(encoding="utf-8"))
fine_outer = json.loads((HERE / "fixed_path_r2.0_mesh14_24_64_outer12.json").read_text(encoding="utf-8"))
fine_rows = [r for r in fine if r["L"] == 0.4] + fine_outer
fine_table = "\n".join(
    f"{r['L']:.1f} & {r['status']} & {r['F_phys']:.2f} & {r['energy'].get('mesh', 0):.2f} \\\\"
    for r in sorted(fine_rows, key=lambda x: -x["L"]))
branch = json.loads((HERE / "branch_check_r2.0.json").read_text(encoding="utf-8"))["branch_check"]


def coords(rows, key):
    """Converged points that have the quantity (retry rows lack the components)."""
    out = []
    for r in rows:
        if r["status"] != "converged":
            continue
        try:
            out.append(f"({r['L']:.2f},{key(r):.3f})")
        except KeyError:
            continue
    return "\n".join(out)


def failed(rows, key):
    return "\n".join(f"({r['L']:.2f},{key(r):.3f})" for r in rows if r["status"] != "converged")


def fphys(r):
    return r["F_phys"]


def belt(r):
    return r["energy"].get("belt", 0.0)


def membrane(r):
    return r["energy"]["membrane_excess"]


def mesh(r):
    return r["energy"].get("mesh", 0.0)


table_rows = []
for rows in (r15, r20):
    for r in sorted(rows, key=lambda x: (-x["r"], -x["L"])):
        mem = f"{r['energy']['membrane_excess']:.2f}" if "membrane_excess" in r["energy"] else "--"
        msh = f"{r['energy']['mesh']:.2f}" if "mesh" in r["energy"] else "--"
        table_rows.append(f"{r['r']:.1f} & {r['L']:.1f} & {r['status'].replace('_', '')} & "
                          f"{r['F_phys']:.2f} & {r['energy'].get('belt', 0):.2f} & {mem} & {msh} \\\\")
table = "\n".join(table_rows)

branch_rows = []
for L, d in sorted(branch.items(), key=lambda kv: -float(kv[0])):
    branch_rows.append(f"{float(L):.1f} & {d['status']} & {d['F_phys']:.2f} & {d['tail_fold_count']} & "
                       f"{d['thickness_margin_min']:.3f} & {d['contact_gap_max']:.4f} & {d['self_intersections']} \\\\")
branch_table = "\n".join(branch_rows)

tex = rf"""% !TEX program = xelatex
\documentclass[11pt,a4paper]{{article}}
\usepackage{{fontspec}}
\setmainfont{{Droid Serif}}
\usepackage{{amsmath,amssymb,booktabs,geometry}}
\usepackage{{pgfplots}}
\pgfplotsset{{compat=1.18}}
\geometry{{margin=2.2cm}}
\title{{Отчёт: фиксированный путь открытия поры с поясом (вариант A)}}
\author{{\texttt{{pore-opening-profile}}}}
\date{{2026-11-10}}

\begin{{document}}
\maketitle

\section{{Что сделано}}
\begin{{itemize}}
  \item Энергия пояса $W_h(L,r)=4\pi rL\sigma_h f(r/\xi_h)$ с точным $f=I_1/I_0$ (\texttt{{belt.py}}, тесты T1).
  \item Ограничение «хвосты не входят в цилиндр $\rho<r$» через inequality AL (\texttt{{belt\_wall.py}}), подключено к решателю (\texttt{{numerics.belt}}).
  \item Генератор поры с поясом: два листка, краевые кольца на $\rho=r$, $z=\pm L$ (\texttt{{geometry.generate\_belt}}). Энергия $W_h$ входит в полную и физическую энергию.
  \item Фиксированный путь: независимые решения для каждой точки $(L,r)$ на сетке $10/16/48$, $\sigma_m=0$, закон толщины \texttt{{linear}}.
\end{{itemize}}
Тесты: 81 пройден (\texttt{{PYTHONPATH=src uv run python -m pytest -q tests}}).

\section{{Результаты фиксированного пути}}
\begin{{center}}
\begin{{tabular}}{{rrlrrrr}}
\toprule
$r$, нм & $L$, нм & статус & $F_{{\rm phys}}$, кТ & $W_h$, кТ & $E_{{\rm mem}}$, кТ & регуляризация сетки, кТ \\
\midrule
{table}
\bottomrule
\end{{tabular}}
\end{{center}}

\begin{{figure}}[h]
\centering
\begin{{tikzpicture}}
\begin{{axis}}[width=0.9\textwidth, height=7cm, xlabel={{$L$, нм}}, ylabel={{$F_{{\rm phys}}$, кТ}},
  legend pos=north west, grid=major]
\addplot[mark=*, thick, blue] coordinates {{
{coords(r15, fphys)}}};
\addlegendentry{{$r=1.5$ нм}}
\addplot[only marks, mark=x, mark size=4pt, blue] coordinates {{
{failed(r15, fphys)}}};
\addplot[mark=square*, thick, red] coordinates {{
{coords(r20, fphys)}}};
\addlegendentry{{$r=2.0$ нм}}
\addplot[only marks, mark=x, mark size=4pt, red] coordinates {{
{failed(r20, fphys)}}};
\end{{axis}}
\end{{tikzpicture}}
\caption{{Физическая энергия $E_c(L,r)$ фиксированного пути. Крестики — точки, которые не сошлись.}}
\end{{figure}}

\begin{{figure}}[h]
\centering
\begin{{tikzpicture}}
\begin{{axis}}[width=0.9\textwidth, height=7cm, xlabel={{$L$, нм}}, ylabel={{$W_h$, кТ}}, grid=major]
\addplot[mark=*, thick, blue] coordinates {{
{coords(r15, belt)}}};
\addplot[mark=square*, thick, red] coordinates {{
{coords(r20, belt)}}};
\addlegendentry{{$r=1.5$ нм}}
\addlegendentry{{$r=2.0$ нм}}
\end{{axis}}
\end{{tikzpicture}}
\caption{{Энергия пояса $W_h(L,r)$ (аналитическая, по $L$ линейна).}}
\end{{figure}}

\begin{{figure}}[h]
\centering
\begin{{tikzpicture}}
\begin{{axis}}[width=0.9\textwidth, height=7cm, xlabel={{$L$, нм}}, ylabel={{кТ}}, grid=major,
  legend pos=north west]
\addplot[mark=*, thick, red] coordinates {{
{coords(r20, membrane)}}};
\addlegendentry{{$E_{{\rm mem}}$}}
\addplot[mark=triangle*, thick, orange] coordinates {{
{coords(r20, mesh)}}};
\addlegendentry{{регуляризация сетки}}
\end{{axis}}
\end{{tikzpicture}}
\caption{{Компоненты при $r=2.0$ нм, сошедшиеся точки. Скачок регуляризации сетки при $L=0.3$ (не сошлась в первом прогоне) указывает на искажение сетки.}}
\end{{figure}}

\section{{Проверка ветвей при $r=2.0$ нм}}
Пересчёт соседних точек с 400 итерациями на стадию:
\begin{{center}}
\begin{{tabular}}{{rlrrrrr}}
\toprule
$L$, нм & статус & $F_{{\rm phys}}$, кТ & складки & зазор толщины & зазор контакта & самопересечения \\
\midrule
{branch_table}
\bottomrule
\end{{tabular}}
\end{{center}}
Складки хвостов и самопересечения не различают точки; различие в $F_{{\rm phys}}$ на 40 кТ между $L=0.4$ и $L=0.3$ сопровождается ростом регуляризации сетки до $8.7$ кТ в первом прогоне. Это указывает на искажение сетки, а не на переход между физическими ветвями. Вывод требует проверки на более мелкой сетке.

\section{{Проверка на мелкой сетке ($r=2.0$ нм)}}
Сетка $14/24/64$. Точки $L=0.3$ и $0.2$ нм не сходились при $\texttt{{contact\_max\_outer}}=6$ (зазор контакта $\approx0.017$ нм), с $\texttt{{contact\_max\_outer}}=12$ сошлись:
\begin{{center}}
\begin{{tabular}}{{rlrr}}
\toprule
$L$, нм & статус & $F_{{\rm phys}}$, кТ & регуляризация сетки, кТ \\
\midrule
{fine_table}
\bottomrule
\end{{tabular}}
\end{{center}}
На мелкой сетке ряд монотонен по $L$: $122.6\to113.9\to100.6$ кТ. На грубой сетке точка $L=0.3$ (84.2 кТ) не подтверждается.

\section{{Проверка сходимости по сетке (T8)}}
Одинаковый $\texttt{{contact\_max\_outer}}=12$ на обеих сетках, зазор контакта $0.05$~нм, $r=2.0$~нм:
\begin{{center}}
\begin{{tabular}}{{rrrr}}
\toprule
$L$, нм & грубая $10/16/48$, кТ & мелкая $14/24/64$, кТ & разница, кТ \\
\midrule
0.4 & 123.33 & 122.46 & 0.87 \\
0.3 & 113.14 & 112.76 & 0.38 \\
\bottomrule
\end{{tabular}}
\end{{center}}
Порог плана $0.3$~кТ не выполнен: сетка $10/16/48$ даёт ошибку $0.4$--$0.9$~кТ, поэтому барьеры надо считать на мелкой сетке, а сходимость проверить на третьей. Точка $r=1.5$~нм, $L=0.4$ здесь не сравнивалась (разные настройки).

\section{{Ограничения и не сделано}}
\begin{{itemize}}
  \item Точки $r=1.5$, $L=0.4$ и $r=2.0$, $L=0.3$ (первый прогон) не сошлись; точка $r=2.0$, $L=0.3$ сошлась после перезапуска с 400 итерациями, точка $r=1.5$, $L=0.4$ остаётся без сходимости.
  \item Проверки T2, T3, T9 и старт $r_0=\delta$ не реализованы: генератор не умеет неравномерное число вершин по азимуту.
  \item Минимаксная струна (вариант B), критерий 2 ч, матрица экспериментов не начаты.
  \item Ни одна точка не проверена на сходимость по сетке (T8).
\end{{itemize}}

\end{{document}}
"""
(HERE / "report.tex").write_text(tex, encoding="utf-8")
print("written", len(tex))
