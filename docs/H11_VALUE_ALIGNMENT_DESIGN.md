# H11 — Value Alignment: согласованность внутренней ценности планировщика с реальными исходами

**Статус:** PRE-REGISTERED 2026-12-05, до любых запусков H11.
**Ветка:** `h11/value-alignment` (worktree `planning_over_MF_MDP_h6`, поверх дерева E5).
**Контекст:** продолжение `docs/H5_H9_HYPOTHESES_REPORT_RU.md`; опирается на инфраструктуру
E5 (`planning_over_MF_MDP_h6/docs/H6_KUAIREC_PROTOCOL.md`).

## 1. Исследовательский вопрос

Три независимые линии сошлись на одном подозреваемом — рассогласованности внутренней
ценности планировщика (reward eq. (8) и производные Q) с реальной наградой:

- **H3:** на ML-1M J(π) планировщика антикоррелирована с реальным R@10 между армами;
  ограничение планировщика SASRec-пулом дало +55% R@10 — «оптимальное действие»
  планировщика не является реальным оптимумом.
- **H7:** точный oracle-переход проигрывает оптимистичному MF fold-in — выигрывает
  модель, согласованная с внутренним utility стека, а не с истинной динамикой.
- **H6/E5:** на fully-observed KuaiRec Static ≡ greedy ≡ Plan-1 при oracle gap
  0.535 → 0.999 — ни одно update-правило не закрывает gap.

H11 превращает это в измеримую и фальсифицируемую гипотезу.

**H11 (основная).** Выигрыш планирования ΔJ = J(planned) − J(static) предсказывается
измеримой *согласованностью* (alignment) внутренней ценности с реализованными
исходами: в режимах, где ранговая связь внутренней ценности с реальными исходами
высока, планирование помогает; где низка — не помогает независимо от алгоритма
(Plan-1, Plan-K, GRPO).

**H11b (decision value of alignment).** На fully-observed данных часть oracle gap,
закрываемая идеальной калибровкой внутренней ценности под реальные исходы
(aligned ranker), — это потолок выигрыша, доступного *любому* методу планирования
поверх MF-состояния. Если J(aligned) ≈ J(greedy cos), decision-headroom для
reward-realignment и H10 отсутствует.

**H0.** Alignment не предсказывает ΔJ (кросс-режимная корреляция ≈ 0), либо aligned
ranker не превосходит greedy cos (рассогласованность — не биндящее ограничение;
узкое место в другом месте стека).

## 2. Что H11 НЕ повторяет

- **H3** измерила антикорреляцию J vs R@10 между pool-армами на ML-1M; H11 измеряет
  candidate-level alignment напрямую и связывает его с ΔJ количественно, на трёх
  тестбедах.
- **Phase 4** обучала reward/value предиктивно и проверяла их как компоненты
  планировщика на ML-1M (где планировщик бесполезен). H11 не обучает модель награды
  для планирования — она измеряет *потолок* выигрыша от идеальной согласованности на
  данных, где каждый исход наблюдаем. Если потолок нулевой — это сильнее любого
  отрицательного результата Phase 4; если высокий — противоречит пессимизму Phase 4
  и мотивирует reward-realignment как отдельную линию.
- **H6/E5** сравнивала update-правила при фиксированной ценности; H11 фиксирует
  update-правило (U0 — E5 показал, что правила не дают ничего) и варьирует ценность.
- **H10** (GRPO) — H11 является его обязательным gate: измеряет decision-headroom,
  доступный policy optimization.

## 3. Определения

- **Внутренняя ценность** кандидата i в состоянии s: `v_int(s,i) = r(s,i)` по eq. (8)
  (cos(u,v_i) + η/(1+|Δs(i)|)), а также её компоненты: cos, leverage τ = v'Pv,
  Δs, η-член; отдельно Plan-1 value.
- **Реализованный исход:** y ∈ {0,1} (и watch_ratio) из лога; на KuaiRec наблюдаем
  для КАЖДОГО кандидата test-окна (fully-observed).
- **Candidate-level alignment** на шаге replay: Spearman ρ(v_int, y) и AUC(v_int → y)
  по live-кандидатам; аналогично для компонентов и контролей (log-popularity).
- **Per-step internal regret:** y(realized argmax) − y(internal argmax) — цена
  выбора по внутренней ценности против hindsight-лучшего (только измерение).
- **Aligned ranker:** логистическая P(y=1 | cos, τ, Δs, η-член, log_pop), обученная
  на VALIDATION replay, применённая к test; контроли: popularity-only, cos-only.
- **Decision value of alignment:** J(aligned) − J(greedy cos); доля закрытого oracle
  gap: (J(aligned) − J(greedy)) / (J(oracle) − J(greedy)).
- **ΔJ планирования:** J(readout) − J(static) для readout ∈ {greedy, Plan-1, Plan-K}.

## 4. Эксперименты

### E11-A — KuaiRec GTS (основной тестбед; протокол E5 без изменений)

- Те же данные/сплит/iALS/H=20/5 seeds × 1411 users, что E5; update rule = U0
  (positive-only fold-in, правило статьи). Меняется только readout/ценность.
- Readout-армы (все на одном состоянии U0, парные пользователи):
  Static (frozen root ranking), greedy cos, Plan-1 (eq. 8), **Plan-K** (MCTS eq. 10,
  маскированный на live-кандидатов; конфиг из reproduction: γ=0.9, c_uct=1.0,
  width=20, n_sim=100, horizon=10; подвыборка пользователей по мощности — фиксируется
  до запуска), **Aligned** (калибровка на validation), popularity-only, Oracle
  (hindsight top-H).
- Запись на каждом шаге: internal scores всех live-кандидатов + реализованные
  исходы → candidate-level alignment по шагам/пользователям/сидам; per-step internal
  regret; декомпозиция oracle gap: (J_oracle − J_aligned) + (J_aligned − J_greedy).
- Within-dataset связка: per-user alignment vs per-user ΔJ(Plan-1 − Static).

### E11-A2 — KuaiRec LLN (проверка позитивного клейма статьи)

- Per-user leave-last-n: состояние из prefix, episode по held-out хвосту с реальными
  исходами; iALS на prefix-позитивах (та же конфигурация). Те же readout-армы.
- Статья заявляет выигрыш планирования на KuaiRec именно под LLN — это прямой тест
  с реальными исходами вместо ranking-прокси.

> **Amendment 1 (2026-12-05, после smoke, до полного прогона):** при n=20 = H эпизод
> показывает ВСЕ held-out кандидаты — mean reward не зависит от порядка показа, все
> readout-армы совпадают тождественно (smoke: Static ≡ greedy ≡ Plan-1 ≡ aligned ≡ pop
> = 0.3338). Decision-level LLN требует n > H: фиксируется **leave-last-100, H=20**
> (5× selection). Это сохраняет дух LLN (per-user временной сплит, состояние из
> prefix) и делает выбор нетривиальным. Калибровка aligned ranker — на 20%
> user-сплите (их хвосты), оценка на остальных 80%.

### E11-B — ML-1M LLN (ranking-level, consistency с H3)

- Internal scores vs held-out last-n позитивы: AUC/R@10 внутренней ценности;
  абляция η (0 vs 1) и sim (cos vs dot); ожидание из H3/REPRODUCTION: alignment
  низкий, ΔJ ≈ 0. Плюс сопоставление с arm-level антикорреляцией J vs R@10 из
  артефактов H3 (`outputs/h3/`), без новых прогонов H3.

### E11-C — Env-C (simulator, exact alignment)

- Точная alignment: corr(v_int, E[true reward]) по кандидатам вдоль rollout'ов по
  режимам (stationary / drift_medium / drift_strong); true reward — аналитическое
  ожидание награды Env-C (без сэмплирования).
- ΔJ-сторона — из существующих артефактов H2/H6 (stochastic-vs-optimistic, U4 по
  режимам), новые большие прогоны не требуются.

### Synthesis — кросс-режимная проверка H11

- Точки (alignment, ΔJ): KuaiRec GTS (5 seeds), KuaiRec LLN, ML-1M, Env-C режимы.
- H11 поддержана, если связь монотонна (Spearman по режимам > 0 с CI95, исключающим
  0, либо знак совпадает во всех точках при недостаточной мощности — тогда
  «suggestive») И aligned ranker закрывает значимую часть oracle gap на KuaiRec.
- H11 REJECTED, если aligned ≈ greedy (headroom от согласованности отсутствует) или
  кросс-режимная связь отсутствует/обратная.
- SPLIT: candidate-level alignment есть, но decision value отсутствует
  (очередное predictive ≠ decision) — тогда bottleneck ниже ценности (семантика
  состояния/награды самого стека).

## 5. Gate для H10 (pre-registered)

- Decision-headroom = J(aligned) − J(greedy cos) на KuaiRec test (pooled, CI95).
- Headroom ≤ 0 или CI включает 0 при |оценке| < 0.01 → H10 (GRPO поверх MF-belief)
  не имеет достижимого преимущества над greedy и НЕ запускается (H0 H10 подтверждена
  дёшево). Headroom > 0 значимо → reward-realignment линия оправдана, H10-A может
  рассматриваться после неё.

## 6. Мощность и бюджет (фиксируется до запуска)

- E11-A: 5 seeds × 1411 users; Plan-K арм — на первых 400 users (по id после
  детерминированной сортировки) × 5 seeds, n_sim=100 (парность сохраняется).
- E11-A2: 5 seeds × все users (LLN дешевле: нет val-tuning).
- E11-B: конфиг воспроизведения ML-1M (6035 test users).
- E11-C: 3 режима × 8 seeds × 500 rollout-состояний.
- Smoke: 100 users × 1 seed перед каждым полным прогоном; sanity-проверки в тестах.

## 7. Артефакты

- `experiments/h11/run_kuairec_alignment.py` — E11-A/A2 раннер (переиспользует
  `experiments/h6/run_kuairec_foldin.py`: данные, ArmState, replay-скелет).
- `src/mf_mdp/alignment/` — метрики согласованности (Spearman/AUC без scipy),
  masked MCTS readout, aligned-ranker калибровка.
- `tests/test_h11_alignment.py` — инварианты: метрики на известных распределениях,
  маскирование MCTS, no-leakage калибровки (train только на val), детерминизм,
  aligned ≡ greedy при вырожденных признаках.
- `outputs/h11/kuairec_alignment_{gts,lln}.json`, `ml1m_alignment.json`,
  `envc_alignment.json`, `REPORT.md`.
- Существующие модули и `outputs/h1`–`outputs/h8` не изменяются.
