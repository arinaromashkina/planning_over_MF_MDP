## Fold-in derivation added to the main method — 2026-12-28

User requested the derived fold-in in the presentation's method section.
Read the exact ials_fold_in.pdf (one page) and its LaTeX source. Added main
slides 6–7: weighted loss and stationarity → Au=b, P=A⁻¹, u=Pb; replacement
of one confidence/preference pair → rank-one A update and exact Sherman–Morrison
updates for P and u. Coefficients delta=c⁺−c, kappa=c⁺p⁺−cp and the first-positive
standard-iALS case delta=alpha, kappa=1+alpha are explicit. The previously unseen
item already has confidence 1 and target 0. Do not equate this with the paper's
separate unit-observation addition. Notes include the algebra and applicability.

Source and builder: final_presentation/fold_in_slides.py. Main deck now has
18 slides, planned 15 minutes; appendix stays at 19 slides. Reduced repeated
method narration to preserve the defense timing. Both README files and slide
number references updated; source manifest also hashes the supplied PDF/TeX.
All checks passed, including glyphs, geometry, source records and the new
method sequence. New slides visually inspected; 25 formula tests pass.

Work now takes place on main: the preceding user request fast-forwarded and
pushed main to d5a2b2b. Use the main GitHub page for the defense. No research jobs
launched; imported archive and examples remain untouched.

## Repository overview prepared for the defense — 2026-12-28

Root README.md now leads with the final presentation, author/supervisors/course,
problem and objective, method, baseline definitions, scope of each experimental
series and verified results. The old chronological README is preserved in
docs/RESEARCH_HISTORY.md with repaired relative links and an explicit historical
status notice. Do not revive its obsolete "current study" or unopened-test claims.

README's GTS search table uses the same 500-user, three-seed records as the
presentation. Fifteen benchmark values and six pilot values checked against
CSV/JSON; 80 local links checked for existence, Git inclusion and anchors.
The documented CPU formula check passes: 25 tests. No research jobs launched.
The presentation remains at 16 slides. Defense materials are on
h9/self-loop-transitions; default-branch metadata still points to main. Give
the direct GitHub tree link for this branch when showing the repository.
User explicitly requested committing and pushing these documentation changes.

## Result tables explained and separated — 2026-12-28

Owner found slide 8 unclear and explicitly prefers more result slides with
clear explanations of baselines. Replaced its mixed best-static/greedy/MCTS
table with six slides: definitions of popularity/norm/dot/cosine; their GTS
results; history ALS versus two iALS profiles; definitions of Plan-1/greedy/MCTS;
matched search results separately for GTS and LLN. Result slides now live in
final_presentation/result_slides.py. All four numerical benchmark tables use
the same 500-user cohort within each dataset/protocol and three factor seeds.
Full available catalog and common search pool are explicitly distinguished.
History repeats are explained separately from duplicate recommendations.

Latest main deck: 16 slides, 14 min 45 sec; separate appendix remains 19 slides.
Response-model table now names input features; GRPO table explains what SFT,
extra-SFT and REINFORCE do. Preserve the existing problem-led opening, author,
supervisors, course and credited paper illustration. Prefer one comparison per
table and definitions before numbers; an unexplained best-baseline column is
not enough even if its names appear in footnotes. Validation pilots stay separate.

Rebuilt PDF/PPTX and speaker notes; all main slides visually checked. Automated
checks passed, including 75 displayed benchmark values against common-cohort
CSV rows, text/geometry/fonts and source hashes. No research jobs launched.
KB registry is unconfigured; existing project memory and exact local reports
provided context. User's archive and presentation examples remain untouched.

## Short scientific defense with author and paper figure — 2026-12-28

Latest presentation supersedes the versions below: 11 main slides, planned
12 min 25 sec (745 seconds), with a separate 19-slide appendix. Title names:
Ромашкина Арина; scientific supervisors Максим Утушкин и Александр Дьяконов;
course «Научная студия». Preserve these exact names and the problem → goal →
formal task → method opening. Main body reduced from 705 to 438 words (38%);
academic dark-blue/black styling, sparse tables and two main-deck equations.

Main deliverables remain final_presentation/final_research.pdf and .pptx.
Details now live in appendix_research.pdf/.pptx with separate specifications
and speaker notes. Main slide 5 embeds unchanged Figure 3 (page 4) from the
provided 2607.02115v2.pdf: movie history and recommendation tree. Visible credit
to Trapeznikov and Utushkin (2026), full reference in notes/README/appendix;
figures/source.json records provenance, crop and source/artifact hashes.
This is the paper's method illustration, not our measured result.

All 30 pages visually inspected; verification passed for native text/tables,
geometry, fonts, notes, title details, source figure bytes and source hashes.
Twelve source files and 30 pilot-source hashes checked. Test and validation
series remain separate; no universal planning gain or full reproduction claim.
No research jobs launched. User's archive and example presentations untouched.

## Defense narrative corrected after repeated feedback — 2026-12-28

User rejected v2's framing: "сначала надо сформулировать проблему ... в чем
проблема и зачем мы это решаем ... затем нужно цель постановку задачи описание
метода ... не надо много гипотез фокусируйся на главном". Repro: open the deck
at commit d873683; it starts with a combined goal/problem slide, a task inventory,
then labels six experiments as separate hypotheses. Expected: one motivated
research problem followed by goal, formal task and method. The previous visual
simplification had left that content problem unresolved.

Current deck has14main slides (13min20s),18backup slides. Slides2–5 are explicitly
Problem → Goal → Formal task → Method; the verifier checks this ordering and
absence of per-experiment "Гипотеза:" blocks. Core motivation: recommendation
feedback changes available preference information, but original MF-MDP assumes
every selected item is accepted. Goal: develop/evaluate planning with possible
acceptance/skipping and a consistent iALS update. Formula, response model and
GRPO are parts of this question, not independent research themes. Analytic
outcome implementation updates profile on acceptance and keeps it on skip;
selected items are excluded either way. Exact implementation checked against
research/paper/manuscript_ru.md. Do not imply GRPO-SIM or a combined end-to-end
test has completed: components were evaluated separately.

All32 PDF pages rendered; PPTX/PDF texts, bounds, glyphs, source hashes and notes
verified. Clear prose formulation: final_presentation/research_story_ru.md.
Detailed confidence/world-model/outcome tables moved to backup. Keep future
defenses problem-led; fewer hypothesis labels alone do not repair missing
motivation. This local project-memory entry records the reproducible artifact
bug; no external feedback was sent and no research experiments were launched.

## Presentation revised to match academic examples — 2026-12-28

Owner found v1 vague and visually scattered; explicitly requested closer adherence
to the examples. Reworked the main narrative and layout, not just colors.
Current deliverables keep the same paths in final_presentation/:16main slides,
planned13min20s,15backup slides. Main content is now in main_slides.py.
Reference style: m1p_presentation_final.pdf (plain white, light gray title bar,
blue regular title, orange section labels). Kiselev example guides the sequence:
problem/goal → tasks → formal setting → method → hypothesis/evidence → conclusions.
Avoid dashboard cards, colored banners, multiple competing callouts, repetitive
takeaway bars and source paths in main-slide footers for this user's defenses.
Sources remain in slide notes and final appendix.

All work remains covered:exact iALS/confidence, outcome, Response/Hybrid/Neural
models, GRPO versus static/tree/SFT/REINFORCE. Each main experiment now has one
question, one readable table and one result. State “given/required/metric” clearly,
and define what each model trains. Latest test and older validation pilots stay
explicitly separate. All31 PDF pages visually checked; native PPTX/PDF text,
tables, glyphs, geometry, notes and source hashes verified. No research jobs run.
Original examples and user's PlanMCTSALS directory remain untouched.

## Final scientific presentation — 2026-12-27

Owner requested a 12–15 minute scientific defense covering the whole project:
iALS/confidence, outcome, response/hybrid/neural world models and offline GRPO.
Delivered `final_presentation/final_research.pptx`, `final_research.pdf`,
`speaker_notes_ru.md`, README, builder and verification/source manifests.
19 main slides (planned14min),14 backup slides. Editable native PPTX tables/text/
diagrams; formula LaTeX retained in speaker notes. PDF rendered from shared slide
geometry with ReportLab; native PowerPoint/Keynote rendering was unavailable.
All33 PDF pages visually checked; automated text/geometry/font/notes checks pass.
The author's example PDFs remain untouched in `final_presentation/examples/`.

Narrative reformulates goal around measured component contributions. Main slides
cover exact iALS transitions, five confidence schemes, latest five-dataset tests,
tree versus greedy/static, learned response/order, outcome/no-update, world-model
transitions, GRPO versus dot/MCTS/SFT/extra-SFT/REINFORCE, and article reproduction.
No universal planning gain or full reproduction claimed. Clearly separate latest
test series (3MFseeds, up-to2000full/search500) from earlier validation pilots
(3model/policyseeds, fixedMF17, other thresholds/pools). GRPO is offline LIST
policy training, replacing search at serving; GRPO-SIM is not completed.
All ranking metrics converted to fractions except explicitly labeled paired GRPO
effects in percentage points. All30 pilot-source hashes match the report.
No research training or remote jobs launched for this presentation; H14 untouched.

Rebuild: `.venv/bin/python final_presentation/build_presentation.py`, then
`.venv/bin/python final_presentation/verify_presentation.py`. Renderer uses
python-pptx1.0.2/reportlab4.2.5 installed in local.venv, plus existing plotting/
PDF/image libraries. QA images live in ignored outputs/final_presentation/qa.

## ALS versus exact iALS comparison completed — 2026-12-27

Owner requested old ALS states versus new iALS formulas, plus another bounded
article-reproduction attempt. COMPLETE:40 evaluations (10validation+30test),
all exits0; audit40/40; provenance/summarize/render exits0. Server workspace
`/root/work/mf-mdp-als-vs-ials`, code/protocol commit4a60918 pushed on
`h9/self-loop-transitions`; report committed separately afterwards.
Reports `research/als_vs_ials/findings_ru.md`, `tables_ru.md`, `comparison_ru.pdf`.
The PDF has five pages, with explicit baselines, confidence schemes, tree controls
and article comparison. Both article tables extracted from the exact PDF/text;
cosine means/SD cross-checked between Table1 and Table2.

The archive already trains iALS but folds users in using history-only ridge with
event multiplicities (A0). Distinguish binary history C0, constant-catalog C1,
unit-increase C2, binary-standard C3-bin, count-standard C3, strength C4 and the
article-unit control (C3 root, delta=kappa=1). Exact first-positive C3 uses
delta=alpha,kappa=1+alpha. Fixed previously selected factors, not separately
retrained confidence objectives. Reuse all five datasets, both LLN/GTS, seeds0/1/2.
Full users<=2000, nested search500, validation<=1000. All-target denominators,
same histories/actions, no seen recommendations. Previously explored test periods.

Recovered original strengths with exact history/valid/test event/order/offset
parity in all ten conditions; train-only normalization. KuaiRec clipped >2
strength is identically1, so C4=C3. Relative strength SD≈2.5%YAMBDA,≈5%VK.
VK time is official week plus row order, not observed within-week timestamps.

Fixed-lambda formula comparisons; separate seed0-validation Plan1 nDCG selection
of lambda multiplier{.1,1,10,100} and eta{0,.1,1} for A0/article-unit/C3.
Cosine action kernel includes exact user norm updates. Search common union of
C3-root top50dot/cos/Plan1; <=150 actions. Same-pool static/Plan1/greedy controls.
MCTS256,width5,c_uct.1,gamma.95,horizon10; normalized reward, cosine-prior UCT,
immediate-reward expansion and explicit closed-form heuristic leaf. Average
selected C3 path:4.0268 searched positions+5.9732 greedy tail. Not exact author ANN
or leaf reconstruction. Pre-transition reward controls retained too.

Server independently verified5,469,331 raw rankings, original-input/factor/source
hashes, frozen selections, cohort identities and algebraic identities. Compact
audited arrays downloaded to `outputs/als_vs_ials/audit`; local aggregation/paired
bootstrap recomputed, matching server to1.25e-16 at most. Server report preserved
in `outputs/als_vs_ials/server_report`.25 formula tests passed. No raw interactions,
checkpoints or user predictions committed. User's untracked `PlanMCTSALS/` preserved.

Main nDCG results: C3 ordinary dot improves over A0 in6/10 exploratory paired CIs,
loses KuaiLLN; remaining3 inconclusive. ML GTS .130241→.151179;
KuaiGTS .006718→.018442; KuaiLLN .061948→.027679.
Weighted Plan1 C4>C3 on ML:LLN .055598→.056207;GTS .092373→.093842,
both nDCG CI95 positive. Other confidence results retained in full tables.
Fixed C3 MCTS improves nDCG over greedy only on KuaiLLN:
delta+.00171776 CI[.00040498,.00310801]; ordinary cosine/strong static higher.
No tested MCTS variant/calibration establishes nDCG gain over validation-best static.

Calibrated article-unit ML LLN Plan1 .061406 is close to article .0612, but its own
dot .064498 is higher: numeric proximity does not reproduce the relative gain.
Calibrated A0 VK_UP LLN Plan1 .00773395 beats own dot .00591092 and popularity
.00544691 in paired nDCG; same-calibration ordinary cosine .00807439 is higher,
Plan1-minus-cosine CI includes0. Do not attribute this gain to planning.
No universal formula gain or full article reproduction claimed. Joint
factor/fold-in validation selection is a next experiment, not completed here.

H14 was unexpectedly active on arrival; six processes SIGSTOP-paused and verified
still paused after evaluation:906,1226,1227,1230,1460,1481. Do not resume them.
Pause record in remaining-benchmarks outputs/h14_paused_20261227T184030Z.json.

## Remaining benchmarks completed — 2026-12-18

Owner requested the same reward-matched nDCG/Recall comparisons on YAMBDA,
VK_IP and VK_UP, both LLN/GTS. COMPLETE. Server /root/work/mf-mdp-remaining-benchmarks,
venv symlink to planning-gain. Branch h9/self-loop-transitions; launch/source
commits75f0810,b148fcf pushed; final report committed afterwards. No H14 resumed.
All queues exit0:30new fits,24evaluations(6validation+18test),3reportingsteps.
Server audit60configs/6prepared inputs/36best-factor files. Server and local
summarizers independently recomputed1,074,000ranking rows; hashes648/618
(local omits30new factor files; reused6factor originals checked by server audit).

Main docs research/remaining_benchmarks/findings_ru.md and tables_ru.md;
protocol/README contain commands. Raw JSON evidence (no factors) is ignored at
outputs/remaining_benchmarks/server. Aggregates90rows, per-seed270rows, all paired
CIs and source provenance tracked. source_snapshot is from server audit time;
auxiliary launcher/report-helper revisions are recorded in verification.json.
Numerical runtime shared/run/kernel and original train/backend stayed unchanged.

Full official prepared data; all-catalog training/Gram, top5000 actions, exclude
history, all-target denominators. Profiles0reused,1/2/5new, checkpoints1/5/10/20/40/80;
MF validation-dot selection on1000users. Test2000users/cohort seed20261219,
factor seeds0/1/2. Eight static controls including same-pool norm/popularity/cosine
preregistered. Search pool unionroot top50dot/top50matchedPlan1, post-dot reward,
matched first-positive transition, gamma.95, eta0; beam8/32, MCTSwidth3/10,
sims256/1024. This differs from main article configuration; exact reproduction
remains unconfirmed. Exploratory paired bootstrap10000, average seeds per user.

Selected MF: YAM LLN d128/a5/reg10/20epochs, GTSsame10epochs; VK_UP LLN
 d64/a5/reg1/1epoch, GTSd64/a20/reg1/80epochs; VK_IP LLN d64/a5/reg1/1epoch,
GTSprior d48/a40/reg.1/1epoch. Selected trees: MCTS3/256 for bothYAM andVK_IPLLN,
MCTS3/1024 forVK_UPLLN, beam8 forbothVK GTS. Best-static by validation: dot for
bothYAM/bothVK_IP; popularityVK_UPLLN; pool_cosineVK_UPGTS.

No selected-tree advantage over validation-best static established in any of6
conditions. VK_IPGTS Beam nDCG.003101582 vsgreedy.002988219: delta+.000113363,
CI[.0000015,.0002708], ~3.8%. POST-HOC effect-support diagnostic finds only5of2000
users change nDCG (4positive/1negative); this is weak exploratory evidence.
VersusPlan1 both Recall/nDCG CIspositive; versusdot nDCGdelta+.000158827,
CI[-.0000740,.0005292], inconclusive. VK_IPLLN tree worse than dot,Plan1,greedy
in nDCG; VK_UPLLN worse than popularity in both metrics. YAM primary intervals
all include0. VK_UPGTS Recall worse thanPlan1, no nDCGgain overgreedy established.

YAM LLN available target pairs13.45%, seen57.76%; YAMGTSavailable9.99%;
VK_IPGTSavailable4.95%. Small absolute metrics partly reflect candidate/history
restrictions. Further tests should use a wider fixed cohort for weakVK_IPGTS
signal; do not claim article gain or silently change repeat rules/denominators.

Two first YAMprofile5 attempts failed numerical residual checks at epoch10
(.012027/.004932 vs.002); identical-config retries completed under original
threshold. No failed checkpoint entered selection. Cause not established.
execution_notes.json verifies byte-identical configs; originals in server
outputs/failed_attempts. Numerical-only CG64/128 probes were not selectable.
Resume helpers preserve successful jobs and permit one unchanged numerical retry.
Reporting initially stopped on historical non-runtime planning_gain audit/
summarize/reference hashes; verifier records these separately while enforcing
all numerical runtime hashes. No tests/rankings/selection rules changed.

## Full-cohort replication and deeper search completed — 2026-12-17

Owner said continue. Completed a new exploratory followup rather than waiting
for author configs. Server /root/work/mf-mdp-planning-followup, venv symlink to
prior planning-gain GPU env; old data/code/results unchanged. Initial registered
protocol/runtime commit0b040b2. All queues exit0: expanded16,rolling41,search8,
pool_controls6evaluations,reporting4steps.24new fits,10validation comparisons,
30tests. Reports research/planning_followup/findings_ru.md and tables_ru.md.
Raw JSON/JSONL downloaded to outputs/planning_followup/server; no raw/factors/
user predictions committed. No H14 resumed or new GRPO/world model started.

A: all eligible users, prior selected factors3seeds, frozen matched post-dot
Plan1 eta0. n=ML LLN5804,GTS980;Kuai LLN1386,GTS1377. Baselines popularity,
dot,cosine,unitPlan1,predeclared leverage-only and ITEM-NORM controls.
Main revision: Kuai GTS dot.023626/.018442 ->Plan1.031053/.024615, but static
itemnorm.042372/.058716 is much stronger. Norm ranks by||v_i||, excluding history;
no user-vector direction or planning. Thus prior Plan1-vs-dot gain persists but
is not superiority over all strong static methods. Plan1-minus-dot Recall
+.007427 CI[.005177,.010067],nDCG+.006172 CI[.004521,.008262].
ML GTS Plan1.051941/.157227 >dot.048503/.151179;popularity nDCG.169692 higher.
LLN Plan1 nDCG decreases vsdot: ML-.003053 CI[-.003951,-.002137],Kuai-.001429
CI[-.002265,-.000614]. Keep all conditions, no claim of universal planning gain.

B: source filters unchanged, rollingW1=train<=50%,valid50-60,test60-70;
W2=train<=70%,valid70-80,test80-90 of positive-event global time quantiles.
Whole ties retained, later events excluded. All-public data previously studied;
NOT untouched confirmatory holdout. FourMF profiles48/40/.1,64/5/1,64/20/1,
128/5/10;checkpoints1/5/10/20/40/80,select validation dot onall eligible users.
ML W1 selectedprofile0epoch1;othersprofile1epoch1.26ML W1 testusers,375ML W2,
1319Kuai W1,1318Kuai W2. Preserve tiny26-user window, do not replace afterseeing
results. Plan1-minus-dot nDCG:ML W1-.008219,ML W2+.002152 CIincludes0;
Kuai W1+.000650 CI[.000233,.001089],Kuai W2+.000184 CIincludes0. Simpler
controls often higher; no generalization of large originalKuaiGTS effect.

C: previous trees used PRE reward while successfulPlan1 used POST. New search
matches confidence+post-dot reward,eta0,gamma.95,horizon10; rootfixed poolunion
top50dot/top50matchedPlan1(max100) contains unrestricted dot/Plan1top10. Kernel
K=V_pool P V_pool^T,q=V_pool u exact rankone updates; checked againstdense ALS
and exhaustive tinybeam. StandardUCT(no cosine prior),256/1024simulations,
width3/10;beam8/32,width10. Validation500Kuai/488ML;test500each,3factorseeds.
Selected KuaiMCTS1024width3,MLbeam8. ActualMCTS prefix7.29steps+2.71greedytail;
beam10steps. Multiple aspects changed vspriorseries, not isolated depth effect.

Matched500-user test Recall/nDCG:
Kuai Plan1.032909/.024754;greedy.030959/.023672;MCTS.030959/.026744;
fullnorm.045525/.060426;poolnorm.047468/.050398.
MCTS-minus-greedy nDCG+.003071 CI[.001565,.004849],Recall exactlysame;
98.47%same sets,mainly ordering. MCTS-minus-Plan1 nDCG+.001989 CIpositive,
Recall-.001950 CInegative. Poolnorm minusMCTS positive forbothmetrics.
ML Plan1.058375/.156086;greedy.056272/.154370;beam.055220/.156500;
poolnorm.066969/.160577;poolpopularity.053729/.164101. Beam-minus-Plan1
nDCG CIincludes0,Recall-.003156 CInegative. Do not claim tree universallyfails:
local ranking improvement exists, strongest simplecontrol stillbetter onKuai.

Additional pool_norm/popularity/cosine controls computed POST-HOC afterexpanded
normsignal, onexact frozen search pools. Separatepool_controls.py neverchanges
search/selection. Explicit protocoladdendum, initialprotocol in0b040b2. Main
predeclared diagnosticnorm was fullcatalog; poolcontrols aren't preregistered.

Evidence:639607ranking rows independently recomputed;546server artifacthashes,
522local transferredhashes,388runtime-source records;20sourcefile hashes match
local/server.64configs,8complete preparedinputs,36factorfiles,40numericalchecks,
max sampled ALS residual1.43e-6. Allcold factors zero. Exact parity4800old-series
rankings onoriginal200-user cohorts.2newmath tests passed. Bootstrap10000users,
seedsaveraged first,nomultiplicitycorrection. Source snapshot and server/local
verification JSONs tracked. Next direction: separate norm/uncertainty effects
from personalpreference before reward/outcome models or further search claims.

## Stronger MF and useful planning completed — 2026-12-17

Owner explicitly changes goal: stop waiting for author settings; investigate
undertraining and seek measured planning gains against strong baselines. Do not
ask for unavailable author configs. New empirical study, not exact reproduction.
Server /root/work/mf-mdp-planning-gain, independent venv, implicit0.7.3 GPU on L4,
CUDA13 + rmm-cu13 26.2.0. Code protocol commit751db8c, already pushed. Reports:
research/planning_gain/findings_ru.md, tables_ru.md, learning_curves.pdf.

All queues completed exit0: training_20261217(40profiles), planning_20261217
(4selections+8extra fits+12tests), reporting_20261217(reference/audit/summary/render).
Reference12evaluations use saved old d48/alpha40/reg.1/10-iteration factors on
exact new200-user cohorts. Raw JSON/JSONL copied to outputs/planning_gain/server.
Factor checkpoints/datasets/predictions not committed. All runtime sources match;
51shared source-file hashes match local/server;64config input identities and10
complete prepared-input manifests verified.4math tests passed.688256ranking
rows independently recomputed;964server artifact hashes including factors and
856transferred artifact hashes.128strict runtime source records.90checkpoint
solver checks, max sampled item residual6.45e-5; max independent loss discrepancy
.1529%. ML real GPU preflight vs saved NumPy factors relative error5e-6.

H14 processes were unexpectedly running. Reversibly SIGSTOP-paused14processes
under owner's earlier stop instruction. PID/start-time record in server outputs/
h14_paused_for_planning_gain.json. Do not resume silently. No new H14/GRPO jobs.

Data splits/filtering unchanged: KuaiRec primary official small/watch_ratio>2;
ML/YAM previous common_v1; official VK full slices. All-catalog training and
full-target denominators; VK/YAM action pooltop5000. Fixed original MF curves
(d48/40/.1,seed0,epochs1/5/10/20/40/80) on all10dataset/protocol conditions:
no80-iteration winner. Falling train loss does not imply better future ranking.
ML+Kuai grid selected MF/checkpoint by validation-dot nDCG on up to1000users.
Selected: ML LLN64/5/1/5epochs;ML GTS64/5/1/80;Kuai LLN128/5/10/1;
Kuai GTS64/20/1/1. Then100valid users for planners,200fixed testusers,3factorseeds.
Test periods previously inspected: exploratory, not fresh confirmatory holdout.

Mean test nDCG old-dot -> tuned-dot: ML LLN.061619->.070854;
ML GTS.114842->.152032;Kuai LLN.010098->.019121;Kuai GTS.012594->.017423.
Paired nDCG CI above0 only ML GTS andKuai LLN. Old cosine onKuai LLN.020555
still exceeds tuned dot; popularity remains essential (Kuai LLN.030906).

Main positive: Kuai GTS Plan1 Recall.025082/nDCG.020896 vs dot.021243/.017423.
Differences+.003839 CI[.001171,.007063], +.003473 CI[.001660,.005566].
Plan1 selected onvalidation: post-transition dot, eta0, training-consistent
firstpositive confidence1,p0 ->1+alpha,p1 (deltaA=alpha*vv', deltab=(1+alpha)*v).
This differs from paper unitaddition. Approximately+18%Recall/+20%nDCG; not
long-horizon tree gain or recovered author configuration.

Selected tree Kuai GTS.021481/.017768: nDCG delta+.000345 CI[-.000008,.000827].
No strictly positive95%CI for selected tree vs validation-selected beststatic
or matchedgreedy on any of4conditions. Tree vs weaker cosine can be positive;
do not call that an advantage over the stronger dot/popularity baselines.
ML LLN tuned-dot.085/.070854 exceeds all planner means. ML GTS Plan1
.052826/.157871 exceeds dot means, but popularity nDCG.166992 is higher.
Kuai LLN popularity.046/.030906 exceeds all planner means.

New MCTS uses complete greedy remaining-horizon rollout, compared to old MCTS
control and beam. Selected MCTS256/width20 still yields only2.1-2.3explicit tree
positions then greedy tail; beam selected forML GTS has10searched positions.
Do not imply all MCTS paths are10deep or universal tree uselessness. Selection
screens12rewards(dot/cos x unit/matched x eta0/.1/1), top2greedy settings then
4beam+4MCTS grids each. Details frozen in protocol/configs. Selection100-user
sample differs from1000-user MF sample; validate more broadly in followup.

Kuai GTS200-user target coverage:17.44%pairs in available trained catalog,
36.5%users have noavailable target, attainable mean Recall ceiling.139814.
Alltargets remain denominator. No new planner grid onYAM/VK in this series;
only learning curves there. Next useful direction: validate one-step matched
transition onlarger validation/fresh temporal holdout, keeping dot/popularity.

## Official-source continuation completed; verified 2026-12-17

Owner requested proper official datasets to reproduce arXiv:2607.02115v2.
All70 new tasks completed with exit0:36 source comparisons,6 YAM repeat-policy,
6 YAM daily-boundary,16 ML validation-only fits,6 selected-profile comparisons.
No running research jobs remain from these queues. No GRPO/H14 jobs started.
Code commit ecffdc2 on h9/self-loop-transitions. Report:
research/official_data/findings_ru.md; full tables and aggregate CSVs alongside.
Server /root/work/mf-mdp-official-data, .venv and vendor_archive symlink to the
previous archive-comparison project. Raw evidence in outputs/main_20261216,
repeats_20261216,yambda_daily_20261216,ml_validation_grid_20261216,
ml_selected_20261216. Downloaded JSON/JSONL: outputs/official_data/server/.

Official VK revision084a18386e149a454dd6dbe0123478e75c6b09ce,55 upstream LFS
SHA256s checked. Complete ur0.01_ip0.01 -> VK_IP:191625941raw/78957721positive
rows,98585positive users,196265items. Complete up0.01_ir0.01 -> VK_UP:
38404921raw/12207489positive rows,100000users,121789items. Positive watch>=.8,
duration>0,no dislike; uint8-safe integer comparison. Weeks0-24/25/26 forGTS,
original row ordinal retained before filtering. Exact author slices unconfirmed.
GTS eligible users64421/87366, replacing previous IP8/UP93 test-population limits.
Training uses full prepared data, evaluation still fixed150test/50valid users,
three seeds, original counted iALS d48/alpha40/reg.1/10iterations. Main runner
and archive source unchanged. Candidate pool5000, full-catalog precision.

Both KuaiRec CSVs exactly match official Zenodo18164998 ZIP: small4.68M/big12.53M.
Predeclared2x2 small/big x watch>=.8/>2, keep milliseconds, drop undated rows.
Primary small/>2 chosen from documentation before results, not test closeness.
Primary MCTS LLN .03822/.02818;GTS .00778/.00431; article .1107/.0800 and
.0288/.0328. Big/>2 LLN .01700/.01175; more data did not recover publication.
Preserving milliseconds leaves small/>=.8 aggregate metrics unchanged.
Native archive sorts NaN time last;46.8-48.4% targets in its sampled Kuai cohorts
are undated. This is an archive issue, NOT established article behavior.

YAMBDA was already complete official50M listens:46467212raw->27575850positive
at80%,9198users/610922items. Official benchmark allows prior tracks; article
section2.1 explicitly permits only UNCONSUMED actions. Allow-repeat diagnostic
is a DIFFERENT protocol, never count numerical closeness as reproduction.
Same saved factors/cohorts: LLN MCTS .01856/.01304 versus prior 0.00556/0.00495;
article .0179/.0148. Ordinary cosine also .01856/.01303 under allow-repeat.
Daily official boundaries retain80% threshold and our fixed-before-validation
factors; no benchmark50%/binary-train/final-refit substitution. GTS MCTS:
exclude .00153864/.00670748; allow 0.01065415/0.02640252. Original GTS
exclude .0057/.0507;allow .0094/.1106;article .0256/.0628. None recovers both.

ML grid8 profiles/protocol: d64/128,alpha10/40,reg.1/1,20iterations,seed0,
up to1000valid users; choose Static-dot validation nDCG. LLN winner128/10/1;
GTS64/10/.1. Reuse chosen seed0 factors, train seeds1/2, same150test users.
Selected LLN dot .06756/.05167,cos .05600/.04213,tree .05600/.04200.
Selected GTS dot .04419/.13208,cos .02670/.10498,tree .02695/.10437.
Old profiles remain visible; dot-optimal settings did not recover planner gain.

Official VK MCTS: IP LLN .00222/.00174,GTS .00109/.00284;
UP LLN .00844/.00608,GTS .00695/.00584. Baseline already below publication.
Only13.33% of IP LLN target pairs and4.80% of GTS target pairs are in the pool.
All20 MCTS-vs-cosine paired CI95s in the primary10conditions include0 (both
metrics). Average seeds per user before10000user bootstrap; no equivalence claim.
Actual searched length10 on VK; UP LLN97.8% same sets as cosine,83.8% same order.

Verified159090ranking rows (108000new plus previous),11904MF-validation rows,
652transferred artifact hashes,713source records and70prepared input manifests.
21local math/metrics/reproduction tests+9remote data/integration tests passed.
Default evaluate_profile parity matches prior smoke rankings/metrics exactly.
Source auditor records one non-runtime change: daily boundary test added after
main launch. No unresolved runtime-source hashes. No raw datasets/factors/user
predictions committed. Exact article result remains UNREPRODUCED; missing author
splits/MF settings/target filtering/validation grids are documented, not guessed.

## Actual archive versus article-formula benchmark series completed — 2026-12-16

Owner requested execution of the supplied archive AND article-formula code on
all five benchmarks, compared with each other and arXiv:2607.02115v2 tables.
Completed 43 main jobs: native13 + matched30, both queues exit0. Separate
NumPy1.26 ML100k diagnostic also completed. No GRPO/H14 jobs started.

Server project: /root/work/mf-mdp-archive-v-paper, isolated .venv Python3.11.18,
NumPy2.2.6/SciPy1.15.3/pandas2.2.3/FAISS1.10.0, single BLAS thread per worker.
Outputs: native_20261216 and matched_20261216 under outputs/. Original source
and bundled data: vendor_archive/. Guard checks all11 original Python hashes.
Small evidence downloaded to local ignored outputs/archive_comparison/server/.
Full factors/data stay on server. Current code/report: experiments/archive_comparison
and research/archive_comparison. Findings: research/archive_comparison/findings_ru.md.

Native track calls actual mctsals.experiment.run, no source changes, original
loaders/filtering/last5/150-user seed-dependent cohorts. Static/greedy/MCTS only;
no CatBoost/session-rollout extension. ML100k d32 seed0 notebook control; ML1M,
KuaiRec,YAMBDA-likes,VK-archive d48 x seeds0/1/2. alpha40,reg.1,10 ALS iterations;
MCTS400,width40,horizon10,gamma.95,c_uct.3,posterior-dot+.1 alignment,blend_beta.4.
KuaiRec and VK-archive seed0 exactly recover saved CSV metrics rounded4dp for
all3 methods. YAMBDA-likes and ML100k do not recover their saved outputs.

Matched track: ML1M,KuaiRec,YAMBDA,VK_IP approx,VK_UP approx x LLN/GTS x3 seeds.
Both families share original archive counted iALS training factors, histories,
action pools, users, targets/denominators. Article state full Gram + counted
confidence c=1+40*count; archive state original history-only unit event weights.
Article transition is unit additive from paper, NOT new C3 confidence replacement.
Ten methods include original archive static/greedy/MCTS and paper static dot/cos,
Plan1 pre/post dot/cos, paper MCTS. Archive Greedy is NOT Plan1.
Fixed cohort seed20261216: up to50valid/150test per protocol across all methods
and factor seeds. Validation chooses eta{.1,1} and paper c_uct{.3,1}; no test tuning.
MCTS400/40/10,.95; one-step leaf and normalized reward are documented assumptions.
Short Q path completed greedily; actual tree/tail saved. Equal simulation counts
are NOT equal computation: original expands all children, paper creates lazily.

Common data: ML rating>=4; Kuai watch>=.8 (unknown paper threshold), drop65874
positive missing-time rows, retain2152850; complete official50m YAMBDA listens
source46467212 rows ->27575850 positives at>=80%,9198users/610922items, NOT old
86-user pilot or archive likes. All catalog factors retained; YAM/VK action pool
top5000 by train count. LLN5valid+5test; stable ties. GTS80/90% global positive
timestamps, whole ties; VK official weeks0-24/25/26, not wall-clock timestamps.
Test history includes validation; factors train only. Recall uses ALL distinct
heldout positives, including seen/out-of-pool; recommendation excludes seen.

Critical scope limits: VK_IP GTS only2valid/8test users, 160catalog items;
VK_UP100 users (GTS93test). YAM LLN fixed test cohort56.34% targets already seen,
43.37% in pool, mean attainable Recall ceiling .14144. Kuai GTS17.67% targets
in train pool. These conditions do not establish exact article comparability.

Main ML LLN: archive static Recall .0578, MCTS .0596; paper static-dot .0600,
static-cos/Plan1/tree all round .0684. Article tree .0764. Paper ML GTS tree
Recall .0441 vs article .0429, but nDCG .1236 vs .1484. No MCTS-vs-static-cos
paired95% interval excludes zero on any of10 dataset/protocol conditions for
either metric. Mean user differences average seeds first then10000 bootstrap
resamples. Exploratory and conditional on selected cohorts/models, not proof
that planning never works. Exact published gains remain unreproduced.

Verification:56940 ranking rows independently recomputed,275 transferred hashes
checked; server verifies factors too. 6 integration/math tests passed remotely,
21 relevant local math/metrics/reproduction tests passed with PYTHONPATH=src.
Source audit412 current records and explicit preserved historical prepare.py;
no unresolved source hashes. Isolated NP1.26 probe changes8/150 ML100k target
sets; all exchanges share tied timestamps (archive unstable sort). MCTS
NP2.2.6=.1210/.1040, NP1.26=.1290/.1150, saved notebook=.1380/.1150.
Do not choose environment based on closeness to saved test. Main env unchanged.

## Article source audit and ML-1M diagnostics completed — 2026-12-16

Owner supplied PlanMCTSALS 9.zip and asked to reproduce the original paper.
Explicit clarification: target is arXiv:2607.02115v2 Tables 1/2, not the archive's
38-page ALSPlanningTS.pdf. Downloaded and read the exact six-page PDF and its
public TeX source. No experiment configs/code in the arXiv source. Verified all
200 numerical table cells against research/reproduction/paper_targets.csv.
Archive official provenance is unconfirmed; its ML example is ML-100k, not1M.

Archive differs in history-only unit ridge state (article eq2 is all catalog),
posterior-dot reward, mean-score backprop and blended root readout; LLN5 only,
150 sampled users, YAMBDA likes, Kuai watch>=2, one VK slice. CatBoost branch
trains on full interactions, including heldout. Do not silently adopt as article.
Original150MB archive and extracted data/code stay ignored under outputs/.

Completed30 new jobs, both queues exit0, no research jobs left running:
- /root/work/mf-mdp-paper-reproduction, Python /root/work/mf-mdp/.venv/bin/python.
- outputs/ml1m_batch_20261216:18 jobs, two frozen factor profiles x LLN1/LLN5/GTS
  x seeds0/1/2. Every job compares article vs archive-history state, Static dot/
  cosine and Plan1 pre/post dot/cosine. Eta {.1,1} selected on validation nDCG.
- outputs/ml1m_tree_20261216:12 matched256-user jobs, two profiles x LLN5/GTS
  x3seeds.128 simulations,width20,horizon10,gamma.95,c_uct.3,Q trajectory;
  article unit transition, pre-cos reward, cosine-prior UCT, return-to-go.
  One-step leaf is an explicit assumption; terminal leaf zero. Typical searched
  path for primary legacy-profile paper-state runs:7 items, then3 greedy steps.
  Budget128 is diagnostic, not validation-optimized or recovered from article.
- LLN5=5valid+5test; GTS global positive-event timestamp80/90% quantiles, whole
  ties; factors train only on train, test roots include observed validation.
  Primary factor profile d64/alpha40/lam1/20iters, alternate d48/40/.1/10iters.
  Full native catalog of active factors; cold targets stay in Recall denominator.

Independent verification:2,512,608 metric rows, all manifests;150 downloaded
artifact hashes and272 aggregate mean/SD conditions recomputed.143 local tests
passed,2 optional-dependency skips. Remote env lacks pytest; independent output
verification ran there successfully. Seeds use sample SD; paired95% bootstrap
intervals average each user over3seeds before resampling users5000times.

Primary full-cohort paper-state results, Recall/nDCG:
- LLN1 Static .07834/.03821 (6034users).
- LLN5 Static-dot .064174/.051576; Static-cos .067781/.056668;
  Plan1-pre-cos .067723/.056674 (5804users). Article Static .0694/.0567,
  Plan1 .0762/.0612. Plan1-minus-cos Recall -.000057, CI[-.000207,+.000092].
- GTS Static-dot .038658/.120270; Static-cos .039802/.136586;
  Plan1-pre-cos .039908/.136795 (980users). Article Static .0429/.1446.
- Matched256 LLN5 tree Recall .065365 vs Plan1 .066667;
  GTS tree .038758 vs Plan1 .038895. These are subset comparisons, not full means.
- Archive-profile history-state Plan1 LLN5 .069527/.056847: still below paper
  Plan1; ordinary cosine is .069584/.056921. Do not relabel to match Static target.

Report: research/reproduction/findings_ru.md; complete tables/contrasts/provenance
in same directory, protocol PROTOCOL.md; scripts experiments/paper_reproduction.
Core isolated in src/mf_mdp/reproduction.py. Old code/results unchanged; old
REPRODUCTION.md incorrect 'Static reproduced' label and per-item leverage claim
corrected. Old Recall helper caps denominator atK; new runner uses full targets.
For same GTS Static rankings old capped value would be .124656, not .038658.

Other benchmarks not run in this batch. Full public YAMBDA listens source already
available:46,467,212 rows,369MB, study1/data/public/yambda/flat/50m/listens.parquet;
old study pilot had86users. VK_IP approx has160items; VK_UP approx100users;
ordinal week/row is not real timestampGTS. Details DATA_STATUS.md. Remaining exact
replication gaps: author split/cohort/factor/search configs, leaf value; neither
PDF, public TeX nor supplied archive resolves these. Next diagnostics should
address actual depth/budget, factor/refit protocol and other dataset definitions;
never tune on proximity to reported test numbers. No new GRPO/H14 jobs started.

## Direct tree/GRPO comparison completed — 2026-12-16

Owner asked why the GRPO table omitted tree search. Corrected the missing
comparison by evaluating C3 Plan1 and PlanK-study on the exact saved GRPO GTS
roots, pools and targets: ML-1M 481 users; KuaiRec 1,000. Fixed factor seed 17;
existing depth 3, 128 paths, width 20, gamma .95, eta .1, root-top-K readout.
No tuning or test evaluation. Deterministic baselines evaluated once. All static
rankings match all three policy seeds exactly. Model rewards still differ:
tree uses the iALS heuristic, GRPO uses logged LIST rewards; no GRPO-SIM claim.

Run: outputs/study/tree_grpo_matched_20261216 (local and compute server), source
snapshot preserved there. Both full jobs and queue exit 0, elapsed 308 seconds.
Independent verification: 5,924 metric rows, max error 4.45e-16; 22 output hashes
checked after download. Two ten-user smoke runs passed; 24 local kernel/planner
tests passed. New runner and stdlib exporter are in experiments/study/.

Recall x100: ML iALS-dot 5.723, tree 4.007, SFT 3.331, GRPO-Recall 4.189;
KuaiRec iALS-dot 1.400, tree .624, SFT 2.661, GRPO-Recall 2.729.
GRPO-Recall minus tree, paired 95% CI in raw metric units:
- ML Recall +.001819 [-.010611, .014003]: no established advantage.
- ML nDCG +.023575 [.011388, .036320]. iALS-dot still exceeds both methods.
- Kuai Recall +.021047 [.020183, .021906]; nDCG +.324070 [.310649, .337963].
Most Kuai gain over the tree is already present in SFT.

Added the matched baselines to report tables 15/16; results/protocol in
research/TREE_GRPO_COMPARISON.md and research/report/tree_grpo/. Report remains
9 pages/18 tables; 30 source hashes and 634 numeric tokens verified, 8 new tree
cells and 24 contrast means checked; no clipping or overfull boxes. New PDF SHA:
802f83ceb817ac590a5d2998d6b778f269c3b105d22667b62413adc336adc3ca.
Previous committed report: 86c9438; prior PDF retained in document_checks/
report_before_tree_comparison. Current renders/audit: document_checks/tree_comparison.

## Repository publication preflight — 2026-12-16

Owner explicitly authorized committing and pushing all project changes, and
asked where GRPO participated. Confirmed in run_grpo.py: fixed iALS factors and
top-100 pools -> SFT list-policy initialization -> eight sampled top-10 lists per
training root -> GRPO updates to policy weights using logged Recall/nDCG rewards.
Only GRPO-LIST has run; no response/world model supplies these rewards, no iALS
fold-in is simulated during list construction, and GRPO-SIM remains pending.
The deployed policy consumes root features and the selected prefix, then selects
greedily at evaluation. Report tables 15/16 show the expanded comparisons.
Preflight: 132 local tests passed, 2 skipped for missing optional Torch/SciPy;
29 changed Python files parsed, shell scripts passed syntax checks. Origin was
fetched and the existing h9/self-loop-transitions branch had no divergence.

## Paper-style benchmark report — 2026-12-16

Owner requested a clear document with paper-style benchmark tables and hypotheses
explained in simple terms. Created a separate Russian report, without changing
the historical article: research/paper/benchmark_report_ru.pdf (9 pages, 18 tables),
with complete Markdown/LaTeX versions. Editable prose: manuscript_ru.md; layout:
preamble.tex; rebuild: bash research/paper/build.sh. Generator:
experiments/study/build_benchmark_report.py (stdlib only).

Tables derive from verified stage1 and stage2 CSV/JSON; means±sampleSD across3seeds,
separate paired bootstrap CIs; ranking metrics ×100. Clearly distinguishes
fixed-factor fold-in, factor versus model seeds, outcomes LIST versus GRPO-SIM,
the one-user H07/LLN limitation, primary judge failure and validation-only scope.
Owner then requested explicit baselines and simpler explanations of tables 9/11;
confirmed that already measured baselines are enough (no new BPR/SASRec runs).
Revised all confidence tables to include popularity within the common personal
pool, iALS-dot and iALS-cosine; separated baseline rows in other comparisons.
Important corrected conclusion: ordinary iALS-dot has the highest GTS Recall on
ML-1M and KuaiRec in this confidence comparison. C1 beats C0 at fixed cosine,
not the strongest baseline. Popularity is conditional on C3's personal top-100.
Table 9 now explains inputs, training on logged KuaiRec shows, and the >=80%
watch target. Table 11 explicitly shows profile before show + item + outcome
-> profile after show, and explains third-item prediction with four branches.
Suppressed unusable LLN dynamics numbers (2 windows, 1 user). Technical details
are in the appendix. Narrative reduced from 2740 to 1541 words (44%).
Report audit: 27 source hashes, 300 aggregate rows recomputed (max error 5.55e-17),
60 baseline metric cells checked, 606 numeric tokens checked in their own PDF
table sections, 15 embedded fonts, no clipping/missing glyphs/overfull boxes.
All pages visually inspected, tables 3-5 and 9-12 at full resolution. Evidence in
outputs/study/document_checks/verification.json. PDF SHA256:
a9c17f98434c223c831400bd5d90424f4c0d4de505d9e5bc245d27c5f64d7a6f.
Previous report preserved in document_checks/report_before_clarity_revision/;
current renders in document_checks/clarity_revision/. No new experiments started.

## Stage2 completed — inspected 2026-12-16 12:27 Moscow

All18/18 stage2_20261216 jobs completed and independently verified; queue exit0
at10:41:27 Moscow, elapsed99.5min. At12:27 there were no research Python processes;
GPU0%,0MiB; H14 remains stopped. Local report and raw non-weight artifacts synced.
Report: research/report/stage2/findings.md and interpretation.md. Weights stay on
server. No further batch was started during this status check.

Three model/sampling seeds at fixed factor seed17, validation only:
- GRPO-R6 minus SFT Recall: ML+.008578 CI[.004579,.012957], n481;
  KuaiRec+.000682 [.000456,.000907], n1000. Still below ML Static-dot by.015336.
  GRPO has2 optimizer passes/collection versus REINFORCE1; not step-matched.
- GTS GRU minus Set20 user-macro LogLoss -.004059 [-.006707,-.001384]; minus
  B-shuffle -.002928 [-.004732,-.001186], n256. LLN intervals include0, n91.
- X1 minus X0 GTS LogLoss+.004733 [.002547,.006971]: leverage did not help here.
- Binary minus optimistic GTS Recall+.000025 [-.000068,.000124]; no clear gain.
- J0 ECE~.073 GTS/~.10 LLN fails all6; secondary J1 passes onlyGTS. No SIM claim.
- H07 GTS223windows/125users; LLN2windows/1user. Suppressed the degenerate
  single-user bootstrap CI in updated reporter; raw scientific artifacts and
  frozen source remain intact. Analytic calibrated versus neural uncalibrated
  probabilities limit H07 interpretation; no noninferiority verdict.
- Actual policy training roots1277 ML/834Kuai; unreachable target roots27.1%/50.4%.

## Stage2 first verified result — 2026-12-16 09:05 Moscow

Batch stage2_20261216 now has 1/18 verified runs; driver PID11525 moved to
grpo_ML-1M_GTS_17 (child11757). World KuaiRec GTS17 completed in141 seconds:
114921 prediction rows verified across models; main cohort9521 events;
223 V third-step windows (up from19). Set20/GRU parameter ratio1.00003.
Event LogLoss X1 .546394, GRU .520368, Set20 .525570; one seed only, use
user-macro paired three-seed report before interpreting. J0 ECE .072947 fails
.05; J1 ECE .039433 passes but must not replace J0 post hoc. No SIM claim.
Server report refreshes in batch/report; local snapshot in research/report/stage2.

## H14 stopped; expanded study running — 2026-12-16 09:02 Moscow

Owner explicitly requested stopping H14 and continuing the new experiments.
Stopped 14 H14 Python processes with SIGTERM and closed h14/h14_gru tmux sessions
at 08:50:43 Moscow; no forced kills, no remaining H14 Python processes. Preserve
old outputs. Reusing the h14 virtualenv for dependencies is still intentional.

New persistent queue PID 11525, batch /root/work/mf-mdp-study-v1/outputs/study/stage2_20261216,
started 09:02 Moscow, first child world_KuaiRec_GTS_17 PID 11526. 18 jobs: six
world runs (KuaiRec LLN/GTS × seeds17/41/97, 256 world +128 judge users, 512 events,
20 epochs), six GRPO runs (ML-1M/KuaiRec GTS ×3 seeds, 200 collections, max2048
train/1000 validation roots), six dependent planning runs (256 roots).
Fixed factor seed17; training/sampling seeds vary. This is validation only.
Sources frozen inside batch/source; edits in the main checkout do not affect it.
Queue heartbeat/child exits/verification failures are explicit; live report in
batch/report/findings.md. Local monitor: bash scripts/check_study_stage2.sh.

World v2 separates fit/early stopping/calibration 70/15/15 with complete time
groups; latest L events, full prefix replay; affine positive-slope calibration.
Independent J0 logistic and J1 small MLP, each with judge-only normalizers.
Set20 matches GRU parameter count (width193), adds A-wide and B-shuffle.
GRPO has same-cohort static controls and checkpoints every25 collections.
31 relevant server tests passed. Smoke world/GRPO/planning independently verified
16245 predictions /224 metric rows /42 metric rows. No full stage2 result yet at
launch; check live status before making claims. Details: research/STAGE2.md.

## Overnight server inspection — 2026-12-16 08:31 Moscow

Read-only check requested by owner. New study v1 remains completed: 30 confidence
runs, all launcher exits 0, no active study process and no new results since the
last report. Earlier H14 queues started at 01:16 Moscow in tmux h14/h14_gru:
main MF, MF-GRU, MF-fatigue PlanK are still evaluating (parents 9199/9198/9251).
Seven hours of active worker CPU; py-spy shows catalog scoring inside MCTS.
No intermediate progress/checkpoints, so no reliable percent or ETA.
H14 MF-recency Plan1 failed at 01:18 Moscow: float32 category features versus
float64 category coefficients in evaluate.py:79, g @ c3. Grid driver ignores
child exit codes. No H14 result JSON completed overnight. No process or remote
code was modified. See research/report/status_2026-12-16.md for evidence.

## Study v1 validation — 2026-12-16

User requested new exact iALS formulas, C0–C4 confidence, outcomes, A/B/C world
models and offline GRPO, following ials_fold_in.pdf, mf_mdp_plan.pdf and all 19
new_experiment files. Explicitly authorized public YAMBDA and approximate VK
slices. Preserve old reproduction; new code is src/mf_mdp/study and experiments/study.

- Server /root/work/mf-mdp-study-v1; read-only reuse of h14 Python3.14/torch2.14.1
  CUDA environment plus isolated deps. Local development Python3.11.
- Completed/independently verified 30 confidence VALIDATION runs: five dataset
  labels × LLN/GTS × seeds17,41,97. Initial four under
  outputs/study/pilot_20261215T210158Z; remaining26 under confidence_three_seeds_v1.
- Additional completed pilots: world_KuaiRec_GTS_17, grpo_ML-1M_GTS_17,
  planning_KuaiRec_GTS_17. All under outputs/study. Scientific artifact hashes
  verified; status-only manifest ordering defect repaired with originals saved.
- New Recall denominator is all eligible targets. Counted ALS aggregates repeats
  before adding the RHS baseline. First positive C3 update is delta=alpha,
  kappa=1+alpha. Old additive transitions and old metric helper remain intact.
- Kernel audits kernel_v1/v2: 10,500 regular replacements agree with dense solves
  to <7e-15. Ill-conditioned drift in v1 prompted full-solve fallback (cond>=1e8)
  in v2; stress differences then zero against the reference, with 1,000 rebuilds.
  The ill-conditioned direct solve itself has finite-precision limitations.
- Full server suite 134 passed; local suite 130 passed/1 torch skip before the
  added ill-conditioning regression, then all 24 targeted kernel/planner tests passed.
- Interim report research/report/findings.md; all 230 cells retained in registry.
  69 pilot conditions, 56 structurally unavailable, 4 blocked by J0, 101 pending.
  No T metrics, no Holm-confirmatory claims, no H12 serving-speed claim.
- ML GTS C1−C0 Static-cos Recall +.027531 CI[.016213,.038788], n481; KuaiRec
  +.002401 [.002060,.002746], n1000. Three-seed descriptive validation effects.
- GRPO−SFT +.008081 [-.001775,.025347], n128; no proven gain. GRPO−REINFORCE
  -.000518 [-.003120,.001768]. Matched Static-dot stronger at this short budget.
- Binary−optimistic LIST Recall -.000234 [-.000708,.000219], n64. No gain shown.
- User-macro LOG: X1 .617037, GRU .613602, Set20 .612385. No order advantage
  established. H07 has19 windows/11 users. J0 ECE .0884 fails .05 gate; no SIM claim.
- YAMBDA is 86 raw users sampled by deterministic 1% user hash from official 50M.
  VK v2 approximations: top 1% items/users on first 60% official train events inside
  up0.001_ip0.001. VK_IP GTS has only 2 eligible validation users. Do not generalize.
- Remaining: expanded/replicated models, confidence sensitivities/shuffled control,
  better VK temporal coverage, calibrated judge, three-class VK, GRPO-SIM,
  stochastic depth interaction, full-request latency, final frozen test evaluation.
  No commit/push/publication. No persistent job is promised after this turn.

## Article author/header correction — 2026-12-10

User requested removal of the running Scientific Studio/version/date banner and
confirmed the author's affiliation as Central University. Updated article.tex,
article.pdf, document check, and current v3.1 source ZIP. Header text and horizontal
rule are suppressed; page numbers remain. Author: Arina Romashkina, Central University.

## Article v3.1 illustration update — 2026-12-10

User approved the article and requested more graphs/illustrations. Added three vector
figures via paper/make_visuals.py: overview_v3_1, transfer_v3_1, aliasing_v3_1.
Six figures total, four in main text. Main text now 9 pages; total 20 (3 references,
8 appendix pages). The 41 sources, title, conclusions, and H14 caveats are retained.
The old main replay table moved to appendix A; empirical plot uses portable
paper/evidence/replay_report_summary.json (report-level H6/H11/H12 at cdc7992).
The aliasing example is explicitly illustrative, with identical MF states but
counts (.5,1) and (1,.5); it is not new empirical evidence or a regret claim.
PDF: paper/article.pdf. Source ZIP: outputs/article_v3_1/mf_mdp_article_v3_1_sources.zip.
Earlier source ZIP remains under outputs/article_v3/; no new experiments launched.

## Article v3 update — 2026-12-10

User pulled new branches and requested a reread and rewritten Scientific Studio article.
Deliverable: paper/article.pdf + article.tex; title **Beyond Predictive Accuracy:
Evaluating Planning over Matrix-Factorization States**. 41 cited sources, abstract
223 words, 8 main pages + 3 references + 8 appendices. See paper/ARTICLE.md.

Inspected fetched cdc7992 (H6/H11–H13), 3d11423 (H14), 233cf02 (H1–H4).
Working branch remains b2dca0e H9. New evidence is on remote refs, not merged.
Downloaded 7 cluster + 10 scale H13 JSONs and 40 H14 summaries; manifest in
paper/evidence/input_manifest.json. Recomputed primary LLN K50 cluster-MCTS minus
cluster-static +.017044 [+.009909,+.024729], actual n128 users/619 seed-user pairs.
Matched item-static is much stronger: delta -.162852 [-.187202,-.139815].
H13 normalized imagined centroids vs raw observed centroids and reusable clusters
confound a pure leverage/depth interpretation. Scale effects are not monotone.

CRITICAL H14 AUDIT: evaluation replaces learned wm.E by simulator env.V, but
fmap.E32 retains learned factors; reproduced p_catalog vs p_items max error .584.
KuaiRec script divides already-converted day gaps by 86400, tunes LLN decay on
test, loses bootstrap multiplicities through isin, reverses recency weighting,
and uses all-event popularity. Near twins match only direction(u), not full
state. H14 results excluded from confirmatory conclusions; no corrected rerun
was launched. Remote/local key source hashes match. Details in
paper/NEW_EVIDENCE_AUDIT.txt. Do not revive the draft's broad sufficiency claim.
H13 tests:119 pass/1 skip; H14:13 pass/1 skip. Existing tests miss the factor defect.

No experiment source was modified, no branch switch/merge/commit/push/submission.
The article is a complete local deliverable; H14 research repairs remain future work.
Older interpretations below are historical and superseded where they conflict.

# MEMORY.md

## Scientific Studio article v2 (2026-12-09)

- User deadline: December 10, 2026; peer review December 11. At least 25 sources
  and consistent terminology are mandatory. Requirements read from SC_STUDIO_INFO.
- Current manuscript: paper/article.tex and paper/article.pdf, official ICLR 2026
  template with a course header. English; 9 main-text + 3 references + 4 appendix
  pages. 41 cited sources, 25 dated 2021–2026; 229-word abstract.
- paper/ARTICLE.md now points to the authoritative LaTeX/PDF instead of retaining a
  divergent Markdown draft. README reflects the corrected conclusions.
- Corrected the old representation-bottleneck claim: historical Env-C used invalid
  negative precision updates and cannot isolate a state-representation effect.
  The December H9 MF experiment is primary evidence. d/N is a catalog-average
  leverage bound, not a per-item bound. Static recall proximity is not full
  reproduction (nDCG differs); historical Plan-1 post-transition values are labeled.
- Re-ran Env-S with 5 seeds / 4000 rollouts, reproducing delta +0.122457 and its CI.
  Verified 570 MF return-array means / 72 contrasts, and independently rechecked
  1920 H10 policy tables / 23 source files. Current suite: 107 passed.
- Build: bash paper/build.sh. Check: .venv/bin/python paper/check_article.py.
  Figures/tables from saved data: paper/make_artifacts.py. Article build needs
  no raw datasets. Local supporting files: literature_review.csv,
  mf_contrasts.csv, SUBMISSION_CHECKLIST.txt.
- Historical MovieLens/KuaiRand raw outputs were not regenerated; source records
  are explicitly identified. No real-user benefit, MF scheduler transfer, or
  speedup claim. H5–H8 cross-branch results are not pooled into the primary evidence.
- Public repository URL was checked without authentication (HTTP 200). Article
  changes remain local; no commit/push or group-table submission was requested.
  Existing presentation slides still reflect the earlier research story.

## Repository publication scope (2026-12-02)

The owner requested committing and pushing all H9/H10 code, tests, documentation
and conclusions on `h9/self-loop-transitions`. Final local suite: 107 passed.
Raw datasets, checkpoints, outputs and logs remain git-ignored; checked numerical
summaries and limitations are in the execution documents and hypothesis report.
The uncommitted/base-revision notes below describe launch-time snapshots; use Git
history for the subsequent publication commit.

## Current objective

H10 budget-aware adaptive MCTS COMPLETE on adrianna. User requested implementing
the ReCache-inspired multi-budget scheduler and launching it on the server.

- Run `run_20261202T104657Z`, started 2026-12-02 13:46:57 Europe/Moscow.
- Separate source/environment: `/root/work/mf-mdp-h10`; tmux
  `h10_run_20261202T104657Z`; two workers, one BLAS thread each.
- Status `outputs/h10/run_20261202T104657Z/experiment/status.json`; log
  `logs/run_20261202T104657Z.log`; launcher writes run-root `exit_code`.
- Protocol `docs/H10_BUDGET_ADAPTIVE_MCTS.md`, execution `docs/H10_EXECUTION.md`.
- One budget-conditioned scheduler per seed, REINFORCE with leave-one-out
  baseline, sequential Gumbel-Top-1 action/cutoff selection. Frozen learned
  V_logging leaf. Budget counts ALL transition calls, including revisits;
  unique nodes and overhead reported separately. No free rollouts.
- 5 seeds; 64 train / 3 validation / 8 unseen test catalogs; budgets 8,16,24,32,
  48,64 (24/48 unseen in training). UCT, uniform, budget-blind, untrained controls,
  exact DP oracle and high-budget UCT. Known-model Env-S only, not MF/real users.
- Local and remote full suites: 107 passed, including 30 new H10 tests.
  Server 6-budget x 8-policy smoke completed, exit 0; artifacts and hashes verified.
- Completed 5/5 seeds in 472.53 s, launcher exit 0. All artifacts downloaded.
  Recomputed 1,920 policy tables; source hashes, budget counters, returns,
  checkpoints and bootstrap aggregate verified (`verification.json` in run root).
- Verdict: INCONCLUSIVE. Primary learned-minus-UCT J +0.006793, CI95
  [-0.022069, +0.035826]. Budget-blind contrast +0.008364 [-0.004179,+0.022768];
  untrained contrast +0.007173 [-0.007644,+0.022897]. No proven benefit.
- B=8 trend +0.037421; B=32/64 mean differences negative; all per-budget CIs
  include zero. Scheduler allocates deeper but costs 1.8-2.2x mean latency in
  this cheap simulator. Greedy J=.790382, high-UCT=.924086, DP=.981084.
- Preserve the negative/inconclusive finding; do not claim MF transfer or speedup.
  Local artifacts: `outputs/h10/run_20261202T104657Z/`.
- Original H9 working-tree edits preserved. No commit/push. Base ec35fb1;
  actual Python hashes saved in run config, protocol snapshot in run root.

## Previous H9 MF objective (last detailed record)

H9 learned-MF ablation COMPLETE on branch `h9/self-loop-transitions`.
Started on adrianna at 2026-12-02 13:22:12 Europe/Moscow (10:22:12 UTC).

- Run: `run_20261202T102212Z`; tmux: `h9_mf_run_20261202T102212Z`.
- Server directory: `/root/work/mf-mdp-h9` (isolated Python 3.11.18 venv).
- Status: `outputs/h9_mf/run_20261202T102212Z/ablation/status.json`.
- Completion verified: 30/30 cells in 1,123.1 s (18 min 43 s), exit code 0.
  Downloaded all results; checked 570 return arrays and recomputed all 72
  contrast means. Source and launch-time protocol hashes match.
- Log: `logs/h9_mf_run_20261202T102212Z.log`; per-cell statuses and checkpoints
  live under the ablation directory. Final `planning_results.json` and `REPORT.md`
  are produced only after all cells finish; launcher writes `exit_code` on exit.
- 30 cells: 5 seeds x 3 true Env-C skip regimes x 2 response offsets. Each cell
  trains iALS on 2,000 users, validates on 400 and evaluates on 200 paired users.
- 19 policies/cell: 4 transition arms x {exact depth2, MCTS depth2 200 sims} x
  {logged quality proxy, privileged true item quality}, two greedy references,
  and a privileged true-model depth2 reference (not full-horizon optimum).
- Important audit: raw historical skip `alpha_w=-0.5*alpha` yields indefinite
  precision for ~99% of inspected proposals. It is not a valid primary baseline.
  The new S0 adds positive precision for negative feedback; S1 is identity, S2
  is an explicit MF-space decay heuristic, plus positive-on-skip control.
  All arms share one real-history observer, learned heads, reward and candidates.
- All 77 tests passed. A 3-regime x 19-policy smoke passed; finite returns,
  zero repeats and all output files checked. Restored source data modules from
  the server and anchored data ignore/sync rules; previous import blocker fixed.
- Frozen protocol: `docs/H9_MF_EXECUTION.md`; a launch-time copy is saved as
  `outputs/h9_mf/run_20261202T102212Z/PROTOCOL.md`. Source changes uncommitted,
  SHA256s stored in config. Four worker processes, one BLAS thread each.
- No real-data OPE or cooldown claim. Check status and exit code before reporting
  other runs as complete; this run has been verified.
- MF result: no demonstrated advantage of S1 identity over the repaired negative
  baseline: all 24 paired CI95s include zero (point estimates -0.00330 to +0.00261).
  S1 beats positive-on-skip control in 18/24 unadjusted CI95 comparisons; the other
  6 intervals include zero. The MF decay heuristic has 0/24 nonzero CI95s.
  Conclusion: distinguishing skips from clicks helps versus a misspecified
  control; extra benefit of identity over valid negative evidence is unproven.
  These are exploratory synthetic depth-2 results, not equivalence proof.
- The historical precision problem reproduced in the full run: 92.24%-99.90%
  invalid raw skip proposals across training cells. Do not equate the repaired
  baseline with the old implementation or attribute its bug to H9's benefit.

## Previous objective (completed H9 Env-S)

H9 controlled Env-S mechanism ablation COMPLETE on branch `h9/self-loop-transitions`.
Started on adrianna at 2026-12-02 12:37:55 Europe/Moscow (09:37:55 UTC).

- Run: `run_20261202T093755Z`; tmux: `h9_run_20261202T093755Z`.
- Server directory: `/root/work/mf-mdp-h9` (isolated Python 3.11.18 venv).
- Status: `outputs/h9/run_20261202T093755Z/ablation/status.json`.
- Completed: 30/30 cells in 279.6 s, launcher exit code 0; downloaded and verified.
- Log: `logs/run_20261202T093755Z.log`; final report:
  `outputs/h9/run_20261202T093755Z/ablation/REPORT.md`.
- 30 cells: 5 seeds x 3 response offsets x 2 drift regimes; 1,000 MCTS
  simulations per decision, 2,000 paired users per seed, 4 workers.
- Gate A passed: identity skip already exists in Env-S. S0=S1; compare a
  transition-only forced-positive control, time drift and exact DP oracle.
  Learned MF generalization and cooldown S3 are not evaluated by this run.
- Result: already implemented in Env-S, not a new improvement over S0. At low
  response/no drift, S1 minus forced-positive control is +0.10883, paired CI95
  [0.08763, 0.12882]; exact policy-value delta +0.10591. At default response,
  modeling true drift at the fixed MCTS budget lowers J vs S0 by -0.02886,
  CI95 [-0.04408, -0.01477]. Cause not isolated; do not claim drift is useless.
  These are exploratory synthetic comparisons, without multiplicity adjustment.
- Preflight: 34 targeted tests passed; end-to-end smoke completed (2 cells).
  Full suite blocked by pre-existing missing `src/mf_mdp/data` package.
- Protocol: `docs/H9_EXECUTION.md`. Source changes are uncommitted; run config
  records SHA256 source hashes. Base revision: `ec35fb158547234f9e1e80778d9a6988045ac54f`.
- SSH works with BatchMode key authentication. The old unreachable note below
  is historical. This run's completed status and zero exit code were checked.

## Previous objective (historical Phase 5 context)

Phase 5 (stochastic world model for sequential recommendation) on branch
`phase5/stochastic-world-model`. Prompt: `../Phase5.md`. Hypotheses/plan:
`docs/PHASE5_HYPOTHESES.md`, `docs/PHASE5_EXPERIMENT_PLAN.md` (frozen protocol).

## Status (updated 2026-11-12)

- Gate A done: audit + literature review + hypotheses + formal problem + positioning.
- Gate B done: Env-S (12-state discrete, exact DP oracle); greedy != DP; MCTS converges
  (residual = near-ties). DP oracle bug (assimilation failure) found via MCTS, fixed.
- Gate C/D done for Env-S: response model AUC 0.75; **H1 SUPPORTED in Env-S**:
  stochastic-optimistic = +0.122 CI95 [0.115, 0.129]; oracle regret 0.006. H3: only
  full-horizon planning reaches oracle; model accuracy not binding (250-3000 traj).
- Env-C (MF-flavored) done: **H1 NOT supported there** — stochastic ≈ optimistic
  (-0.004); planning > greedy_mf by +0.041 (underpowered); all MF planners far below
  true-θ greedy (0.685) — representation-bound. Contrast isolates state quality as the
  binding requirement.
- Gate E (KuaiRand-1K) first part done: loader + sessionization (30-min gap, documented),
  chronological split, response models. wr80-on-clicks AUC 0.839/ECE 0.043 (transfers to
  randomized exposure: 0.826); click AUC 0.607 but ECE 0.234 (temporal drift) and random-
  subset AUC 0.515 (policy-bound). Selection bias in standard logs confirmed by random file.
- Server NOT needed so far (all CPU-scale); KuaiRand full-scale work may need it.
  NOTE: server SSH unreachable from the Mac since ~14:00 (user informed).

## Next steps

1. KuaiRand-1K inspection (fields, exposure semantics, splits) when download completes.
2. Env-S harder response regime (observation noise) for the error-vs-depth curve (H3).
3. PHASE5_RESULTS.md after Gate E; studio deliverables only after all gates.

## Open questions

- Whether any MF-posterior regime can make stochastic planning matter (Env-C says no at
  alignment 0.6 — test with stronger iALS training, e.g., 2000+ users).
- H3 error-vs-depth interaction needs a regime where the response model is
  genuinely hard to learn.
