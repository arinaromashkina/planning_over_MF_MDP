# H12 — Pool vs Plan: распределение compute-бюджета между proposer и search

**Статус:** PRE-REGISTERED 2026-12-06, до любых запусков H12.
**Ветка:** `h12/pool-vs-search-budget` (worktree `planning_over_MF_MDP_h6`, поверх h11).
**Контекст:** продолжение H3 (`h3-wt`, единственная конструктивная линия) и H11
(`outputs/h11/REPORT.md`: ценность eq. (8) не чинится калибровкой; lookahead нигде не
бьёт greedy; обновления помогают только под LLN).

## 1. Исследовательский вопрос

H3 показала на ML-1M: ограничение планировщика SASRec-пулом даёт +55% реального
R@10 при ~2× меньшей задержке, а бюджет поиска (nsim 25→200) не двигает качество
вообще. H11 показала на реальных исходах KuaiRec: lookahead не бьёт greedy ни в
одном протоколе, а «починка ценности» калибровкой не переносится. Вместе это
указывает на перераспределение роли compute: **выигрыш сидит в пуле кандидатов, а
не в поиске по нему.**

**H12a (pool dominance).** На KuaiRec decision replay (реальные исходы) J зависит
от состава пула при фиксированном M (sasrec/union > mf ≈ pop ≈ random) и почти не
зависит от поискового бюджета внутри пула (Plan-K nsim 25→100→200 — плоско).
Перенос frontier H3 с ranking-прокси на decision-уровень.

**H12b (budget allocation).** При фиксированном wall-clock на решение frontier
«compute → real J» доминируется политиками proposer+greedy/Plan-1; предельная
ценность поискового бюджета ≈ 0 на реальных данных. Формально: политика,
максимизирующая J при любом бюджете B из измеренного диапазона, — proposer +
мелкий readout, а не search-heavy.

**H12c (positive control / граница).** В Env-C (высокий leverage d/n = 16/30)
поисковый бюджет покупает true J хотя бы в одном режиме — т.е. измерение frontier
способно увидеть ценность поиска, когда она есть; кроссовер характеризует, когда
поиск окупается.

**H0.** Состав пула при фиксированном M не двигает real J (пулы взаимозаменимы),
либо поисковый бюджет двигает J сильнее, чем выбор пула.

## 2. Что H12 НЕ повторяет

- **H3** измеряла pools × search на ML-1M с R@10 и latency; H11 показала, что
  ranking-прокси и decision-метрика расходятся. H12 — тот же вопрос на реальных
  исходах (fully-observed replay), плюс frontier как первичный объект, плюс
  Env-C positive control.
- **H11** варьировала ценность при фиксированном пуле (все live-кандидаты); H12
  варьирует пул при фиксированной ценности.
- **H10 закрыта** (gate FAIL): никакого policy gradient — только фиксированные
  readout'ы.

## 3. Дизайн

### E12-0 — Proposer (SASRec на KuaiRec)

- Модуль `h3-wt/src/mf_mdp/proposal/sasrec.py` (torch, MPS), конфиг как в H3
  (dim=64, 2 слоя, maxlen=200, full softmax, early stop по valid Recall@10).
- Обучение на train-окне (GTS) / prefix (LLN) последовательностях пользователей;
  valid = next-item Recall@10 по первому событию окна/хвоста.
- Артефакт: per-user logits по каталогу (npz) для каждого eval-пользователя,
  отдельно для GTS и LLN. Контроль качества: SASRec Recall@10 на KuaiRec
  докладывается (сравнение с MF static — аналог H3-таблицы).

### E12-A — pools × search × replay (основной)

- Протоколы: **LLN (основной — настройка H3)** и **GTS (вторичный)**; движок
  replay из H11 (`experiments/h11/run_kuairec_alignment.py`), update rule = U0.
- Пулы (per user, root, из prefix; далее ∩ live на каждом шаге):
  `full` (=все live; бbaseline), `sasrec@M`, `mf@M` (top-M root cos),
  `union@M` (mf ∪ sasrec), `pop@M` (top-M log_pop), `rand@M` (случайные live,
  фиксированный seed; exploration-контроль).
  M ∈ {50, 100} для LLN (live=100); M ∈ {50, 100, 200} для GTS (live ~640).
- Readout'ы: greedy, Plan-1, Plan-K nsim ∈ {25, 100} (masked MCTS из H11).
  Plan-K — на подвыборке 400 users (как H11).
- Первичные контрасты (paired CI95):
  1. `J(greedy@sasrec@M) − J(greedy@full)` — pool-эффект на реальных исходах;
  2. `J(planK@sasrec@M, nsim=100) − J(greedy@sasrec@M)` — search-эффект в лучшем
     пуле;
  3. `J(greedy@union@M) − max(J(greedy@mf@M), J(greedy@sasrec@M))` —
     комплементарность (H3-c на decision-уровне).
- Secondary: coverage пулов против реализованных позитивов (аналог H3-a).

### E12-B — budget frontier

- Для каждой (pool, search) точки: wall-clock на pick (perf_counter в readout'е)
  и real J. Frontier: J vs wall-clock; проверка H12b — доминирует ли
  proposer+greedy все search-армы при равном/меньшем времени.

### E12-C — Env-C positive control

- Ячейки stationary / drift_strong (конфиг H11 E11-C), политики greedy / Plan-1 /
  Plan-K nsim ∈ {25, 100} (optimistic fold-in переходы, замороженный eq. (8)
  reward — «бумажный» планировщик в истинной среде), 8 seeds × 200 users,
  парные CI95 true J.
- H12c поддержана, если Plan-K > greedy значимо хотя бы в одной ячейке; если
  поиск не покупает J даже при leverage 0.53 — усиление негативного результата
  (граница ещё уже).

## 4. Критерии фальсификации

- **H12a SUPPORTED:** при фиксированном M разброс J по пулам значим (paired CI95
  лучшего пула против full исключает 0), а разброс по nsim внутри пула — нет.
  REJECTED: пулы взаимозаменимы ИЛИ nsim двигает J сопоставимо с выбором пула.
- **H12b SUPPORTED:** frontier J-vs-wall-clock имеет неположительный наклон по
  search-компоненте: каждая search-точка доминируется какой-либо
  proposer+мелкий-readout точкой с меньшим временем и не меньшим J.
- **H12c SUPPORTED:** Plan-K значимо > greedy в ≥1 ячейке Env-C; иначе —
  «search не окупается даже при высоком leverage» (отдельный сильный результат).
- Итоговый вердикт линии: SUPPORTED / REJECTED / SPLIT по совокупности a+b (c —
  контроль валидности измерения).

## 5. Мощность и бюджет (фиксируется до запуска)

- E12-A LLN: 5 seeds × все eval users (~1130/seed); Plan-K — 400 users/seed.
- E12-A GTS: 2 seeds × 1411 users (вторичный протокол); Plan-K — 400 users.
- E12-C: 2 ячейки × 8 seeds × 200 users.
- Smoke: 100 users × 1 seed перед каждым полным прогоном.
- SASRec: 1 seed обучения (как H3); MPS, ~20 мин.

> **Amendment 2 (2026-12-06, после smoke, до полных прогонов).**
> (a) **LLN pool sizes M ∈ {10, 25, 50}** вместо {50, 100}: при tail=100 live-множество
> = 100 айтемов, и pool@100 совпадает со всем live (smoke: все M=100 арммы тождественны
> full). Пул в replay может только ограничивать opportunity set (исходы наблюдаются
> только у его айтемов), поэтому содержательные M < 100. GTS без изменений
> (live ~640; M ∈ {50, 100, 200}).
> (b) **MCTS-армы сокращены** до nsim ∈ {25, 100} × пулы {full, sasrec@50, mf@50}
> на 150 users/seed (было: 4 пула × 400 users): smoke-замер 332 мс/pick при nsim=100
> делал полную матрицу ~6 ч/сид. Парность и первичные контрасты сохранены.
> (c) Smoke-наблюдение (не результат): coverage sasrec@50 = 0.571 vs mf@50 = 0.592 —
> несмотря на R@10 0.313 vs 0.008, top-50 SASRec покрывает не больше tail-позитивов,
> чем MF (концентрация на ближайших айтемах vs размазанность по вкусовым кластерам);
> проверяется на полном прогоне.

> **Amendment 3 (2026-12-06, после полных прогонов, при разборе).**
> (a) **Артефакт длины эпизода:** пулы с M < H=20 обрезают эпизод (live пустеет после
> M показов), поэтому J(pool@M<H) — это среднее по M показам, а не по H: сравнение с
> full (H показов) смешивает качество пула с длиной эпизода. Армы @10 (LLN)
> переклассифицированы в «short-episode references», НЕ pool-эффекты; первичные
> pool-контрасты — M ≥ H (25, 50 для LLN; все M для GTS).
> (b) **Frontier по подвыборкам:** MCTS-армы считаются на первых 150 eval users —
> подвыборка нерепрезентативна (более лёгкая), поэтому J MCTS-арм несопоставим с
> greedy-армами по всем пользователям; сравнение — только paired deltas (они
> корректны). В отчёте frontier приводится на общей MCTS-подвыборке.

> **Amendment 4 (2026-12-06):** E12-C выполнен в сокращении 6 seeds × 100 users на
> ячейку (парный CI по 600 users) после таймаута полного прогона (2 ч, MCTS-стоимость);
> мощность для primary-контрастов достаточна (оба CI95 исключают 0 с запасом).

## 6. Артефакты

- `experiments/h12/train_sasrec_kuairec.py` (запуск интерпретатором h3-wt с torch),
  `outputs/h12/sasrec_kuairec_{gts,lln}.npz` + `sasrec_quality.json`.
- `experiments/h12/run_pool_budget.py` — pools × search × replay + wall-clock.
- `experiments/h12/run_envc_search_budget.py` — E12-C.
- `tests/test_h12_pool_budget.py` — пулы (mask/union/rand детерминизм, ∩ live),
  frontier-агрегация, отсутствие утечки (пул из prefix only).
- `outputs/h12/pool_budget_{lln,gts}.json`, `envc_search_budget.json`, `REPORT.md`.
- Существующие модули и outputs других линий не изменяются.
