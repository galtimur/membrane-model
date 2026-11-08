# akimov_fig34: скрипты отчёта `docs/akimov_pore_comparison.tex`
Команды из корня репозитория; полная цепочка с точными командами — раздел «Воспроизведение» отчёта.

- `digitize.py` -> `replication_plan/digitized.json` (оцифровка рисунков статьи).
- `collect.py RUN_DIR` -> `data/results.json` (3D; `RUN_DIR` вне репозитория, пишет `run_point.py` при `OUT=...`).
- `sweep1d.py LIPID R linear|curved [KB]` -> `data/1d/`, `data/1dc/` (1D, нужны jax и scipy).
- `slopes.py paper` -> `data/paper_slope_all.json`; `slopes.py axi LIPID LAW` -> stdout.
- `profiles.py`, `paper_profile.py` -> `data/profiles/*.npz`.
- `junction_scan.py`, `trunc_check.py`, `strip_stability.py`, `strip_scan.py` -> stdout (сохранённый вывод: `data/*.txt`).
- `strip_summary.json` (`data/`) собран вручную из `strip_scan.py` и `slopes.py axi`; не пересоздаётся.
- `final_stats.py` -> `data/results_all.json`, stdout -> `data/final_stats.txt`.
- `tables.py` -> `docs/akimov_figs/tab_{checks,strip_energy,axi_energy}.tex`.
- `plots_final.py`, `plot_profiles.py`, `plot_axi.py` -> `docs/akimov_figs/*.png`, `tab_{main,verif,paper_fit,full}.tex`.
- Библиотеки: `axisym1d.py`, `axisym1d_curved.py`, `strip1d.py`, `paper_model.py`; 3D-решатель: `run_point.py`.
- Пересборка отчёта из `data/`: numpy, matplotlib, Pillow; решатели 1D и `trunc_check.py` требуют jax и scipy.
