<!-- Valid for the working tree of 2026-11-30 (anchors in README.md and docs/threat-model.md updated after the Wave 1 merge). Line numbers refer to the files as they are today; if a file changes, re-check the anchor. -->
# خطة مذاكرة المشروع (Study Guide) + شغلي الموازي

## Context
اليوزر لازم **يفهم كل سطر مهم في الـ code** (من الناحية الأكاديمية) قبل الـ defense. طلب: (1) الملفات بالترتيب،
(2) أهم السطور والـ concepts اللي يدوّر عليها، (3) اسم الـ protocol بالظبط، (4) خطة مذاكرة قوية، (5) لو الملف فيه
جزء بسيط وجزء متقدم أقوله "اقرأ لحد سطر كذا، روح ملف كذا، وارجع". **من غير الـ front-end** (`src/app_server.py`،
`src/web/index.html`، `src/visualize_encoding.py` بره الخطة). وأكمل شغلي بالتوازي وهو بيذاكر.

أرقام السطور اتحققت من الملفات الحالية في الـ working tree (2026-11-30). وعد: **مش هعدّل أي ملف في مسار المذاكرة**
(الجدول اللي تحت) عشان الأرقام تفضل صح؛ شغلي الجديد بيروح في ملفات جديدة. الاستثناء الوحيد `README.md` (الدمج).

---

## 1. الـ protocol اللي بنستعمله (ده اللي تدوّر عليه)

**Replicated secret sharing over the ring Z_(2^64)، 3 parties، honest majority (t = 1)، semi-honest (passive)**
— في MP-SPDZ اسمها الـ binary `replicated-ring-party.x` (بنشغّلها بـ `Scripts/ring.sh`).
ده **candidate** لحد ما الـ supervisor يوافق. مفيش malicious security، ومفيش حماية من طرفين متواطئين (threat-model §3.2).

| Concept (ابحث بالإنجليزي) | فين تشوفه في الـ repo | المصدر الأكاديمي (افتح وتأكد قبل ما تستشهد) |
|---|---|---|
| Additive secret sharing mod 2^k, two's complement | `mpc_sim.py:9-16, 137-176` | Evans–Kolesnikov–Rosulek, *A Pragmatic Introduction to Secure MPC* (2018, مجاني) |
| **Replicated** secret sharing (كل party معاه share-ين) + zero-sharing من PRF keys | `mpc_sim.py:114-135, 199-215` | Araki, Furukawa, Lindell, Nof, Ohara, *High-Throughput Semi-Honest Secure Three-Party Computation with an Honest Majority*, CCS 2016 |
| Multiplication = local product + zero-sum mask + message واحدة | `mpc_sim.py:217-282`؛ التنفيذ الحقيقي `MP-SPDZ/Protocols/Replicated.hpp:238-310` (`prepare_mul`, `exchange`) | نفس الورقة |
| Semi-honest security + simulation paradigm | threat-model §3 | Lindell, *How to Simulate It* (2017) |
| Boolean sharing (XOR) + comparison عن طريق sign bit (carry-save + prefix) | `mpc_sim.py:311-478` (**نموذج تعليمي** لنفس الفكرة؛ الـ MP-SPDZ الحقيقي بيعمل حاجة تانية، شوف الملاحظة تحت) | Catrina & de Hoogh, *Improved Primitives for Secure Multiparty Integer Computation*, SCN 2010 |
| **المقارنة الحقيقية في MP-SPDZ** (ring) | `MP-SPDZ/Compiler/comparison.py:109-130` (`LtzRingRaw`): masking bits في الـ ring، reveal لـ `a − r'`، وبعدين `CarryOutRaw` (carry-out على bits) | MP-SPDZ نفسه بيذكر `DEK20-pre`، Paragraph III.D.8 = Dalskov–Escudero–Keller, *Secure Evaluation of Quantized Neural Networks* (ePrint 2019/131) |
| Fixed-point (sfix) + **truncation** (probabilistic vs round-to-nearest) | `secure_lif.mpc:17`, `mpc_ann.py:88-110` (`FixedMLP.trunc`) | Catrina & Saxena, *Secure Computation with Fixed-Point Numbers*, FC 2010؛ Catrina & de Hoogh (MP-SPDZ docs بتشاور عليه في `Compiler/types.py:5118-5132`) |
| تحذير "leaks some information" | يطلع وقت الـ compile؛ threat-model L7 | ePrint **2024/1127** (MP-SPDZ نفسه هو اللي بيذكرها: اقرأ العنوان والـ abstract بنفسك) |
| MP-SPDZ كـ framework | `mpc_real.py`, `.mpc` files | Keller, *MP-SPDZ*, CCS 2020 |
| ML تحت MPC (ReLU، softmax، SGD) | `secure_ann.mpc`, `secure_readout.mpc` | Mohassel & Zhang, *SecureML*, IEEE S&P 2017؛ Mohassel & Rindal, *ABY3*, CCS 2018 |
| Quantized NN على rings | الـ truncation والمقارنة في `Compiler/comparison.py` | Dalskov, Escudero, Keller (ePrint 2019/131، الـ PoPETs 2020 version: تأكد من الـ venue) |
| الـ protocol نفسه حسب MP-SPDZ | `MP-SPDZ/Compiler/papers.py:57-58`: `'replicated': 'AFLNO16'` و`'^ring': ('Keller25', 'AFLNO16')` | AFLNO16 = Araki et al. (ePrint 2016/768)؛ Keller25 = ePrint 2025/919 (مش عارف العنوان: افتحه) |
| SNN / LIF / STDP | `lif_model.py`, `stdp.py` | Gerstner et al., *Neuronal Dynamics* (مجاني)؛ Diehl & Cook 2015 |

> **اتحققت من الـ source (2026-11-30):** المقارنة الحقيقية في `replicated-ring-party.x` مش carry-save + Kogge–Stone زي ما `mpc_sim.py` بيعلّم.
> الافتراضي (من غير `use_split`) في `LtzRingRaw`: يجيب random masking bits في الـ ring (preprocessing)، يعمل reveal لـ `a − r'`،
> وبعدها `CarryOutRaw` على الـ bits (parallel prefix). الـ source بيقول إن تحويل arithmetic→binary في الحالات التانية
> الافتراضي بتاعه **edaBits** (`Compiler/program.py:734-775`)؛ ماجرّبتش أشوف هل المقارنة بتعدّي عليه فعلاً، فاعتبرها نقطة للتأكد.
> يعني `mpc_sim.py` نموذج **تعليمي** لفكرة "المقارنة = sign bit بعمليات bit"، وأرقام التكلفة الحقيقية جاية من القياس في MP-SPDZ مش من الـ sim.
> أهم نقطة للـ defense: ماتقولش إن الـ sim هو الـ protocol الحقيقي.

---

## 2. مهارة قراءة أساسية قبل أي ملف `.mpc` (أكتر حاجة بتلخبط)
ملفات `.mpc` بتتكتب بـ syntax بايثون **بس بتتنفذ مرتين**:
- **compile-time**: سطور بايثون عادية (`for j in range(H)`, `if mode == 'x'`, `program.args`) بتتنفذ وقت الـ compile و"بتتفرد" (unroll).
- **run-time**: `@for_range(T)`، `.reveal()`، `print_ln`، والـ `sint/sfix` نفسهم. دي اللي بتشتغل على الـ shares.
- مفيش `if` على قيمة secret. بنستبدلها بـ **mux**: `b + keep*(a-b)` (شوف `secure_stdp.mpc:59`).
- `sint.Matrix` اللي فيها **raw fixed-point integers** (القيمة × 2^16). `sfix._new(v)` بتلبّس الـ raw كـ fixed، و`.v` بتطلعه.

---

## 3. ترتيب المذاكرة (10 جلسات، حوالي 2-4 ساعات لكل جلسة؛ ممكن تتضغط لـ 6)

**الملفات اللي بتزورها أكتر من مرة** (الترتيب جوه الجلسات):

| الملف | الزيارات |
|---|---|
| `src/mpc_sim.py` (595) | S2 على 5 مرات (A–E)، وS4 مرة تانية (431-458) |
| `src/lif_model.py` (103) | S1 (1-80)، S4 (48-53)، S8 (82-103) |
| `src/stdp.py` (58) | S1، وS4 (كـ "الخريطة" اللي بتقارن بيها) |
| `mpc/secure_stdp.mpc` (274) | S4 (1-182)، S5 (183-274)، S6 للمقارنة |
| `src/mpc_real.py` (155) | S2 (43-67، 104-125)، S3 (إعادة) |
| `src/ann_model.py` (90) | S1 (16-66)، S7 (مقارنة) |
| `src/readout.py` (54) | S1 (13-43)، S8 (46-54 + الـ features) |

### S0 — الخريطة (30 دقيقة)
- `docs/methodology.md` (62 سطر، كله): research design + الـ 6 stages.
- `README.md:24-37` (السؤال البحثي) و`README.md:117-195` (أرقام Phase 6-7)، وبعدها `README.md:196-263` (الـ chain والـ ANN والـ readout والمقارنة؛ اقراه في S6-S8).
- **افهم**: ليه "sparse ≠ cheaper under MPC" هو سؤال الـ thesis، وليه النتيجة السلبية valid.

### S1 — الـ plaintext SNN (3 ساعات) — من غير أي MPC
1. `configs/experiment_config.yaml` (كله، 68 سطر): T=25 (سطر 17)، β=0.9 (44)، threshold 50 (neuron) و15 (learning, سطر 52)، lr 0.02، trace_decay 0.8، x_target 2، w_max 1، theta_plus 0.5، w_norm 78.4. **كل رقم هتشوفه بعد كده جاي من هنا.**
2. `src/data.py:16-27` (split بـ seed). تخطّى `config_loader.py` (تافه).
3. `src/encoding.py:24` و`:30` — دول الـ rate encoding كله (سطرين).
4. `src/lif_model.py`: `33-38` (init + w_norm) ← `40-55` (`step`: **44** current، **45** leak+integrate، **46-47** threshold، **48-53** winner-take-all) ← `57-80` (`run`: **73-78** الـ reset). **قِف هنا، متقراش `82-103` دلوقتي.**
5. `src/stdp.py:38-58` — **قلب الـ thesis**: **47** trace، **48** step بـ wta، **52-54** تحديث عمود الـ winner، **55** theta، **56** reset، **57** normalization. بعدين **ارجع** لـ `lif_model.py:48-53` (اختيار الـ winner = argmax من اللي عدّوا الـ threshold): ده أول حاجة هتتكتب تاني بـ MPC.
6. `src/readout.py:13-43` (softmax readout).
7. `src/ann_model.py:16-24` و`34-66` (سطر 56 = backprop).
8. التست كـ spec: `tests/test_lif.py`, `tests/test_stdp.py` (أسماء الـ tests بتشرح القواعد). شغّلهم: `.venv/bin/python -m unittest tests.test_stdp -v`.

**Concepts**: leaky integrate-and-fire، rate coding، STDP (trace-based، soft bound)، winner-take-all/lateral inhibition، adaptive threshold (homeostasis)، weight normalization، Adam/backprop.
**اختبر نفسك**: ليه الـ normalization بعد كل صورة؟ ليه T ثابت؟ إيه اللي بيمنع كل الـ neurons تتعلم نفس الرقم؟

### S2 — Secret sharing من الصفر (3-4 ساعات) — **الجلسة الأهم أكاديمياً**
**أولاً** اقرأ مصدر (Evans et al. الفصل الأول، أو أول 4 صفحات من Araki) عشان الكلام يبقى مألوف.
`src/mpc_sim.py` **5 مرّات**، كل مرة مقصودة. تخطّى النصوص الطويلة داخل `_step(...)` (دي للـ front-end)؛ ركّز على الحسابات:
- **A (الجمع)**: `1-52` (الـ header + `Shared` + `MPC.__init__`)، `137-145` (`share_input`: share-ين من PRF keys والتالت بالفرق)، **`180`** (الجمع كله سطر واحد: ليه free؟).
- **B (الضرب)**: `199-215` (`_prod`: **204-208** الـ local product z_i، **209-211** الـ mask α = r_i − r_(i+1) مجموعها صفر) ← `217-282` (`mul`). **السطر 270-274**: كل party بيبعت share واحد = round واحدة، 3 رسايل.
- **C (الـ reveal)**: `284-308`. ده اللحظة الوحيدة اللي secret بيبقى public.
- **D (المقارنة)**: `311-316` (XOR/shift) ← `318-353` (`_and_round`: AND = نفس خدعة الضرب بس بـ XOR) ← `355-478` (`compare_lt`): C1 فرق مجاني (362-377)، C2 تحويل لـ boolean (379-399)، C3 carry-save (401-417)، C4 generate/propagate (419-429)، **C5 الـ prefix loop (431-458)**: log₂ rounds، C6 الـ sign bit (460-478). بعدين `481-495` (`cost_mul`/`cost_compare`).
- **E (الخصوصية والتقدير)**: `545-562` (`secrecy_demo`: ليه view طرف واحد uniform) و`565-595` (`snn_preview`: **تقديرات** مش قياسات).
- شغّل: `tests/test_mpc_sim.py` (الأسطر 20-60 الصحة، 77-103 التكلفة، 123-143 السرية).
- بعدها `mpc/hello_mpc.mpc` (10 سطور) و`mpc/ops_demo.mpc` (21 سطر): نفس العمليات على MP-SPDZ الحقيقي. وبعدين `src/mpc_real.py:43-53` (`parse_costs`)، `65-67` (`sh`)، `73-80` (`ensure_ssl`)، **`104-125`** (`run_all`: السطور **119-123** = طريقة القياس: `cost(op) = cost(mode) − cost(base)`).
- **قارن** مع `MP-SPDZ/Protocols/Replicated.hpp:238-310` (نفس فكرة الضرب بـ C++).

**اختبر نفسك**: ليه الضرب محتاج round والجمع لأ؟ ليه الـ masks مجموعها صفر؟ ليه المقارنة بتكلّف حوالي 11 ضعف الضرب (شوف `tests/test_mpc_sim.py:95`)؟ إيه اللي طرف واحد بيشوفه؟

### S3 — أول برنامج MPC حقيقي + fixed-point (3-4 ساعات)
- **Concepts**: fixed-point (scale 2^16)، ليه بعد ضرب 2 قيمة لازم truncation، probabilistic truncation (Catrina–de Hoogh)، `sfix.set_precision(16, 31)` يعني إيه وليه الحد الأقصى 2^15.
- `mpc/secure_lif.mpc`: `13-17` (args + precision) ← `19-26` (مين بيدّي إيه) ← **`29-35` (`one_step`: ده الموديل كله)** قارنه سطر بسطر بـ `lif_model.py:44-47` و`73-78` ← `38-50` (`@for_range(T)`: loop عام) ← `53-101` (الـ modes: `full` بتفتح كل حاجة للتحقق بس، `run` بتفتح رقم واحد، والباقي عملية واحدة).
- `src/mpc_lif.py`: `26-32` (PARTS) ← `39-47` (compile) ← `50-57` (ملفات الـ input) ← `60-68` (run) ← `85-95` (`compare`: secure مقابل plaintext) ← `102-162` (`run_secure_lif`): **117-124** (النسخة الـ plaintext + حد 2^15)، **132-136** (الـ validation run)، **138-151** (التكلفة = mode − base).
- ارجع لـ `mpc_real.py:43-67` وانت فاهم السياق دلوقتي.
- `tests/test_mpc_lif.py`.
- **اختبر نفسك**: ليه `run` و`full` مش نفس الـ run؟ ليه بنقيس rounds وbytes مش وقت؟

### S4 — الـ STDP الآمن (Phase 7) وعمليات من غير `if` (4 ساعات) — **الجلسة الأصعب**
**Concept**: oblivious control flow وmux. المفتاح: الـ winner secret، فمينفعش `W[:, j]`. بنعمل **gather** (W × one-hot) و**scatter** (outer product).
`mpc/secure_stdp.mpc` (ابدأ من `1-182`):
- `19-32` args و`rn` (round-to-nearest مقابل الـ default اللي بيـ"leak") ← `34-48` الـ inputs.
- **`52-65` `max_tree`** (سطور 57-59: نصّ الـ vector، مقارنة، mux) ← **`68-83` `first_one`** (ties: Kogge–Stone على (1−bit)؛ **قارنه بـ `mpc_sim.py:431-458`** نفس فكرة مضاعفة المسافة) ← **`86-97` `winner_one_hot`**: **88** max، **89** `any_fired = m >= 0`، **91** `ge` (بتساوي الـ max)، **94** `first_one`، **96** تضرب في `any_fired` (لو محدش عدّى الـ threshold).
- **ارجع لـ `stdp.py:47-57` و`lif_model.py:48-53`** وطابق: `argmax` ↔ `max_tree`+`first_one`، `if s.any()` ↔ `any_fired`.
- `100-104` clamp (مقارنتين) ← `111-128` (`gather`, `delta_of`, `scatter`) ← **`131-148` `one_step`**: 134 trace، 135 current (integer × raw: **من غير truncation**)، 136 leak، 137 margin، 140 WTA، 141 gather، 142 clamp على عمود الـ winner بس، 143 scatter، **144 θ += θ_plus·onehot (local)**، 145 reset ← `151-164` `normalize` (**159: قسمة آمنة**، غالية) ← `167-180`.
- `src/mpc_stdp.py`: `30-43` (جدول الـ 12 عملية) ← `68-95` (`plain_image` = `stdp.py:38-58` بس بترجّع المسار) ← `148-226`: 165-170 حدود المدى، 172-177 اختيار خطوة مرجعية، 188-191 الـ validation، 193-209 جدول التكلفة.
- **Concept للـ thesis**: التكلفة ثابتة مهما كانت الصورة لأن كل loop حدوده public وكل عملية بتلمس كل الـ neurons → "الـ sparsity مبتوفّرش في الـ secure".
- **اختبر نفسك**: ليه الـ clamp على عمود الـ winner بس (3.39 MB مقابل 338.8 MB لكل خطوة)؟ ليه θ += … local؟ إيه اللي بيحصل لو اتنين اتساووا في الـ max؟

### S5 — قراءة التكلفة والـ truncation والـ leakage (3 ساعات)
- `secure_stdp.mpc:183-274` (الـ modes): قارن **`current` (227-228)** بـ `current_trunc` (229-234) ← optimisation #1، و**`clamp` (248-249)** بـ `clamp_all` (250-255) ← optimisation #2.
- `README.md:117-195` (الأرقام) و`docs/threat-model.md`: §3 (119-143)، §4 leakage inventory (144-170)، §5 (171-193)، §6 (194-225).
- مصدر MP-SPDZ نفسه: `Compiler/types.py:5118-5132` (التوثيق: probabilistic truncation + `round_nearest`)، `Compiler/comparison.py:142-260` (`Trunc`, `TruncRing`, `TruncLeakyInRing`, `TruncRoundNearest`)، وابحث في `Compiler/types.py` عن `use_trunc_pr` (حوالي 5496).
- اقرأ **abstract** بتاع ePrint 2024/1127 (اللي المحذّر بيشاور عليه).
- **اختبر نفسك**: يعني إيه "leaks some information" في semi-honest model؟ وليه `use_trunc_pr` مش حل؟ (threat-model: هو برضه probabilistic.)

### S6 — سلسلة صور STDP (2 ساعة)
- `mpc/secure_stdp_multi.mpc`: `17-25`، `33-38` (stream من NI×T صف)، **`113-130` `one_step`** (قارنه بـ `secure_stdp.mpc:131-148`: نفسه بس `row` index والحالة in-place)، `133-146` normalize، `149-154` `winner_code` (bit × public integer = local)، **`162-187` `chain`**: **167-168** u وtrace بيتصفّروا لكل صورة، **W وTH مش بيتلمسوا**.
- `src/mpc_train.py:62-105` (`plain_chain`) و`182-250` (`train_secure_stdp`).
- `experiments/secure_chain/run.py` (86 سطر) و`analyze.py` (56): ليه خطأ fixed-point صغير ممكن يقلب winner؟ (decision gap).
- **حالة الشغل**: النتايج موجودة في `results/experiments/secure_chain/` (N=1,2,5,20,100) بس التقرير `docs/reports/secure_chain.md` لسه مكتبش (الـ agent اتوقف) — هكمّله بالتوازي.

### S7 — الـ ANN الآمن (Stage 2) (4 ساعات)
- `mpc/secure_ann.mpc`: **`1-33`** (الرياضة + ليه squared error بدل softmax) ← `46-52` `trunc` (47 bit) ← `103-160` (forward/backward) ← **`147-159` `train_step`** ← `162-175` `argmax_rows` ← `200-279` modes (للتكلفة؛ 254-276 بيقيسوا بدايل softmax).
- **`src/mpc_ann.py:88-160` `FixedMLP`**: ده أحسن مكان تفهم فيه أنواع الـ truncation (`prob`/`nearest`/`floor`) لأنه نفس الحساب بالـ plaintext integers. بعدها `44-60` (PARTS) و`393-437` (`operation_counts`, `epoch_estimate`, `step_cost`).
- ارجع لـ `ann_model.py:16-66` وقارن (Adam+softmax مقابل SGD+squared error).
- `experiments/secure_ann/study.py:1-24` (تكلفة الـ MPC-friendly choices في الـ accuracy).
- **Concepts**: ReLU تحت MPC = مقارنة + ضرب، ليه Adam غالي (sqrt + قسمة لكل parameter)، softmax تحت MPC (exp + division)، ضرب matrices (مفيهوش truncation لو أحد الطرفين integer).
- **حالة الشغل**: النتايج في `results/experiments/secure_ann/`، والتقرير `docs/reports/secure_ann.md` لسه.

### S8 — الـ readout الآمن (3 ساعات)
- `src/readout.py:46-54` (metrics) + `lif_model.py:82-103` (`spike_counts`: ده اللي بيطلّع الـ features).
- `mpc/secure_readout.mpc`: `1-36` (algos) ← `85-97` `class_max` ← `108-119` (`exp_exact` / `exp_poly`) ← **`122-134` `softmax_error`** ← `137-142` hardsig ← `145-176` argmax/perceptron ← **`205-217`** (`weight_change` + `train_step`: خدعة `K·E·X` ثم truncation واحدة).
- `src/mpc_readout.py:95-225` (emulation) ثم `227-362` (الـ runner).
- **Concept**: trade-off table: accuracy مقابل rounds/bytes لكل تقريب للـ softmax.
- التقرير `docs/reports/secure_readout.md` لسه (الـ agent اتوقف).

### S9 — التجارب والـ thesis (3 ساعات)
`experiments/plaintext/run_all.py` (48) → `pipeline.py` (226) → `fixedpoint.py` (135) → `run_puzzle.py` (لغز 55.68%: ده **صدفة**) → `docs/reports/plaintext.md` (الأرقام النهائية: ANN 93.11±0.38، SNN 81.36±1.24، control 54.81±1.00). بعدها `docs/threat-model.md` (كله) و`docs/supervisor-questions.md` و`thesis/03-methodology.md` و`04-implementation.md`.

### S10 — تدريب الـ defense (2 ساعة)
أجاوب بصوت عالي (من غير ما أبص): الـ protocol وليه 3 parties؟ الجمع/الضرب/المقارنة وتكلفتهم؟ إيه اللي بيتفتح وإيه اللي لأ؟ ليه التكلفة مبتعتمدش على الـ input؟ الـ truncation والـ leakage؟ ليه الـ SNN أغلى من المتوقع؟ إيه اللي ينفع نقوله وإيه اللي لأ (threat-model §6)؟

---

