"""Report v2: linear vs curved thickness law, continuation logs and fixed-path data.

Reads data_logs/*.log (continuation runs) and the JSON results in this
directory; writes report_v2.tex (pgfplots figures, no matplotlib needed).
"""
import json, re
from pathlib import Path

HERE = Path(__file__).resolve().parent
LINE = re.compile(r"^r=(?P<r>[\d.]+) L=(?P<L>[\d.]+) (?P<status>\w+)(?: inside=(?P<inside>\d+) depth=(?P<depth>[\d.]+))?(?: folds=(?P<folds>\d+))? F_phys=(?P<F>[-\d.]+)(?: membrane=(?P<mem>[-\d.]+))?(?: stretch=(?P<str>[-\d.]+))?(?: belt=(?P<belt>[-\d.]+))?")


def parse(path):
    rows = []
    for line in (HERE / "data_logs" / path).read_text(encoding="utf-8").splitlines():
        m = LINE.match(line)
        if m:
            d = m.groupdict()
            rows.append({"L": float(d["L"]), "status": d["status"], "F": float(d["F"]),
                         "mem": float(d["mem"]) if d["mem"] else None,
                         "belt": float(d["belt"]) if d["belt"] else None,
                         "inside": int(d["inside"]) if d["inside"] else None,
                         "folds": int(d["folds"]) if d["folds"] else None})
    return rows


def coords(rows, key, conv_only=True):
    pts = [r for r in rows if (r["status"] == "converged" or not conv_only) and r.get(key) is not None]
    return "\n".join(f"({r['L']:.3f},{r[key]:.4f})" for r in sorted(pts, key=lambda x: x["L"]))


def table(rows):
    out = []
    for r in rows:
        out.append(f"{r['L']:.2f} & {r['status']} & {r['F']:.3f} & "
                   f"{(r['mem'] if r['mem'] is not None else float('nan')):.3f} & "
                   f"{(r['folds'] if r['folds'] is not None else '--')} & "
                   f"{(r['inside'] if r['inside'] is not None else '--')} \\\\")
    return "\n".join(out)


lin_nowall = parse("cont_nowall.log")
lin_wall = parse("cont_interp.log")
spread = parse("cont_spread3.log")
cur_nowall = parse("cont_curved_nowall.log")
cur_wall = parse("cont_curved_wall.log")
r10_nowall = parse("cont_r10_nowall.log")
r10_wall = parse("cont_r10_wall.log")
fixed15 = json.loads((HERE / "fixed_path_r1.5.json").read_text(encoding="utf-8"))
fixed20 = json.loads((HERE / "fixed_path_r2.0.json").read_text(encoding="utf-8"))

def fixed_rows(data):
    return [{"L": r["L"], "status": r["status"], "F": r["F_phys"],
             "mem": r["energy"].get("membrane_excess"), "belt": r["energy"].get("belt"),
             "folds": None, "inside": None} for r in data]

def series(rows, label, key="F", conv_only=True, color="blue", mark="*"):
    return f"\\addplot[mark={mark}, thick, {color}] coordinates {{\n{coords(rows, key, conv_only)}}};\n\\addlegendentry{{{label}}}"

tex = r"""% !TEX program = xelatex
\documentclass[11pt,a4paper]{article}
\usepackage{fontspec}
\setmainfont{Droid Serif}
\usepackage{amsmath,amssymb,booktabs,geometry}
\usepackage{pgfplots}
\pgfplotsset{compat=1.18}
\geometry{margin=2.0cm}
\title{Отчёт: пора с поясом, сравнение законов толщины \texttt{linear} и \texttt{curved}}
\author{\texttt{pore-opening-profile}}
\date{2026-11-11}
\begin{document}
\maketitle

\section{Что сделано}
\begin{itemize}
  \item Энергия пояса $W_h(L,r)$ с точным $f=I_1/I_0$; ограничение стенки (inequality AL); генератор пояса с двумя листками и краевыми кольцами.
  \item Развёртка по $L$ при фиксированном радиусе дырки (warm start, адаптивное деление шага). Варианты: \texttt{linear} и \texttt{curved}, с запретом входа в цилиндр и без него (\texttt{NO\_WALL}).
  \item Проверки T2 (старт при $L=h_0$), T3 (предел $L\to0$), T8 (сетка), T9 (отменён пользователем).
  \item Ограничения на кромке (режим \texttt{ring}: $\bar\rho=r$ и $\rho_i\ge r$, $W_h(L_{\rm eff},\bar\rho)$ с градиентами) реализованы и протестированы, но первый прогон не сошёлся; здесь не показываются.
\end{itemize}

\section{Развёртка по $L$ при $\delta=0.05$~нм, \texttt{linear} и \texttt{curved}}
Сравнение законов толщины на одинаковом старте (аналитическая затравка, $\sigma_m=0$). Энергия $F_{\rm phys}$ — без регуляризации и контакта, включает $W_h$.
\begin{figure}[h]
\centering
\begin{tikzpicture}
\begin{axis}[width=0.95\textwidth, height=7.5cm, xlabel={$L$, нм}, ylabel={$F_{\rm phys}$, кТ},
  grid=major, legend pos=north west, xmin=0.4, xmax=1.55, ymin=0]
""" + series(lin_nowall, r"\texttt{linear}, без стенки", color="blue", mark="*") + "\n" + series(lin_wall, r"\texttt{linear}, со стенкой", color="teal", mark="square*") + "\n" + series(cur_nowall, r"\texttt{curved}, без стенки", color="red", mark="triangle*") + "\n" + series(cur_wall, r"\texttt{curved}, со стенкой", color="orange", mark="diamond*") + r"""
\end{axis}
\end{tikzpicture}
\caption{Физическая энергия на развёртке по $L$ ($\delta=0.05$~нм). Показаны сошедшиеся точки.}
\end{figure}

\subsection{Таблица: \texttt{linear} без стенки}
\begin{center}
\begin{tabular}{rlrrrr}
\toprule
$L$, нм & статус & $F_{\rm phys}$, кТ & $E_{\rm mem}$, кТ & складки & внутри цилиндра \\
\midrule
""" + table(lin_nowall) + r"""
\bottomrule
\end{tabular}
\end{center}

\subsection{Таблица: \texttt{curved} без стенки}
\begin{center}
\begin{tabular}{rlrrrr}
\toprule
$L$, нм & статус & $F_{\rm phys}$, кТ & $E_{\rm mem}$, кТ & складки & внутри цилиндра \\
\midrule
""" + table(cur_nowall) + r"""
\bottomrule
\end{tabular}
\end{center}

\section{Радиус $r=1.0$~нм: \texttt{linear}, с и без стенки}
\begin{figure}[h]
\centering
\begin{tikzpicture}
\begin{axis}[width=0.95\textwidth, height=7cm, xlabel={$L$, нм}, ylabel={$F_{\rm phys}$, кТ}, grid=major, legend pos=north west]
""" + series(r10_nowall, r"$r=1.0$, без стенки", color="blue", mark="*") + "\n" + series(r10_wall, r"$r=1.0$, со стенкой", color="teal", mark="square*") + r"""
\end{axis}
\end{tikzpicture}
\caption{$r=1.0$~нм, \texttt{linear}.}
\end{figure}

\section{Сравнение законов толщины: сводка}
\begin{center}
\begin{tabular}{lll}
\toprule
Закон & Стенка & Результат \\
\midrule
\texttt{linear} & нет & сходится до $L=1.25$~нм, $1.20$~нм — лимит итераций \\
\texttt{linear} & да & сходится до $L=1.25$~нм, складки 18 при $1.25$~нм \\
\texttt{curved} & нет & первый шаг $L=1.49$~нм не сходится по объёму ($\approx0.011$) \\
\texttt{curved} & да & $L=1.45$~нм сходится, 96 хвостов внутри цилиндра (глубина $0.004$~нм); дальше по объёму \\
\bottomrule
\end{tabular}
\end{center}

\section{Ограничения и не сделано}
\begin{itemize}
  \item Скачок $L(r)$, гистерезис и развёртка по $r$ не получены.
  \item Точки с $L\le1.20$~нм не сошлись (лимит итераций, складки через ось при $\delta=0.05$~нм).
  \item Режим \texttt{ring} (свободная $L$, $\bar\rho=r$) реализован, но первый прогон не сошёлся; чекпойнты не хранят $\mu$.
  \item Закон \texttt{curved} не стабилизирует решение при этом допуске по объёму.
\end{itemize}

\end{document}
"""
(HERE / "report_v2.tex").write_text(tex, encoding="utf-8")
print("written", len(tex), "lin_nowall", len(lin_nowall), "cur_nowall", len(cur_nowall))
