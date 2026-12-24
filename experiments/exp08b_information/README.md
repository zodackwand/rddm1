# Exp 08b: сколько информации об ECG несёт PPG и что из неё сохраняют методы

Доступная информация = средний `log2 p(ответ | PPG) / p(ответ без PPG)` на тестовых людях
(среднее по людям, 95% t-интервал по людям). Отрицательные значения не обрезаются.

Данные и разбиение берутся из Exp 08 (`../exp08_flow_uncertainty/work/records.pkl`, `test_windows.csv`), только чтение:
PTT-PPG + CapnoBase, test = Exp 06 (PTT-PPG s4, s6, s9, s18, s19, s20, s22) + 9 людей CapnoBase (seed 31),
validation = правило `train.py` Exp 08 (seed 7; 3 PTT-PPG, 6 CapnoBase). BIDMC здесь не используется
(другое отведение ECG, R-пики нашего детектора). DaLiA, WESAD не используются.

## Цели (ответы)
- **Время**: фаза центра окна (t = 2 с) внутри его истинного RR-интервала, круговая. Без PPG: равномерно (0 бит).
- **Форма**: удар ECG (окно z-score, как у генераторов), вырезанный по истинному R, ближайшему к центру:
  P (−0.25…−0.06 с), QRS (−0.06…0.06), ST-T (0.06…0.45). Каждый участок: PCA до 3 чисел, PCA только по train.

## Оценщики
- **(a) Гауссов.** Время: B2 (апстроуки PPG − популяционная задержка) + ошибка ~ обёрнутая гауссиана (с) +
  равномерная доля на пропущенные удары; μ, σ, π по train. Форма: ridge (α по val) + гауссов остаток (ковариация по val)
  против гауссианы train-людей.
- **(b) MMG** (Yu et al., arXiv 2509.20609): `I = ½ ∫ dγ (mmse_x(γ) − mmse_x|y(γ))`. Одна сеть, условие выкидывается с p = 0.5.
  Путь flow `z_t = (1−t)x + tε`, γ = ((1−t)/t)²; в терминах flow-лосса `I = ∫ (1−t)/t (L_uncond − L_cond) dt`.
  Интеграл по λ = log γ ∈ [−8, 14], 64 узла (средние точки), 8 шумов на окно.
  `mmg_lossdiff` = разность лоссов (может быть < 0: ложная уверенность), `mmg_orth` = ‖x̂_c − x̂_u‖² (eq. 12, ≥ 0).
  Время подаётся как ρ(cos 2πφ, sin 2πφ), ρ ~ U(0.5, 1.5) независимо: I не меняется, но у x есть 2-D плотность
  (на голой окружности γ·mmse не стремится к 0 и малые ошибки денойзера дают большой сдвиг).
- **Этап 3 (сэмплы генераторов)**: KDE по 50 сэмплам (время: обёрнутая гауссиана; форма: гауссово KDE в PCA) + доля
  априорного распределения; ширины и доля по val.

## Этапы
| | что | где |
|---|---|---|
| 0 | синтетика с известной информацией; (a), (b); контроли E (PPG независим) и F (перемешанные пары) | `stage0.py`, CPU |
| 1 | время, PTT-PPG (+ CapnoBase рядом), сдвиг PPG SD 0/30/60/120 мс, сидя/ходьба/бег, теория log2(RR/4.13 SD) | `stage1.py`, CPU |
| 2 | время/P/QRS/ST-T при условиях hr, raw (4 с), raw10 (10 с), PaPaGei, AnyPPG (до и после усреднения по времени) | `features.py` GPU, `stage2.py` GPU |
| 3 | то же по сэмплам генераторов + F1 50/150, r, ошибка ЧСС, шаги | `stage3.py`, CPU |

Этап 0: истина двух видов — аналитическое ожидание (`truth`) и истинный log-ratio генератора на тех же тестовых окнах
(`truth_sample`); критерий ≤ 0.2 бита считается против `truth_sample`. Локально ~70 мин на CPU ноутбука.

Решения:
- Foundation-модели получают 10 с PPG вокруг центра окна (±5 с), z-score, 128 → 125 Гц (так они обучены). Это больше
  контекста, чем 4 с у генераторов, поэтому есть контроль `raw10` (тот же маленький энкодер на 10 с).
- Признаки до усреднения: PaPaGei — выход `final_relu` (512 × 3 по времени), AnyPPG — выход последней стадии (512 × 10).
  После: выпущенный эмбеддинг (PaPaGei `out[0]`, AnyPPG выход энкодера), 512.
- Голова одна для всех условий: вектор → Linear; последовательность → 1×1 conv + average pool до 8 позиций + Linear.
  `raw`/`raw10`: перед ней 4 conv-слоя (маленький энкодер).
- Датасет (one-hot) подаётся и в условную, и в безусловную модель: биты = информация сверх знания датасета
  (иначе признаки, узнающие датчик PPG, «предсказывали» бы отведение ECG).
- В предобучении: PaPaGei — VitalDB, MIMIC-III, MESA; AnyPPG — MC-MED, PulseDB (MIMIC-III + VitalDB), MESA, HSP, CFS.
  PTT-PPG и CapnoBase в статьях не упоминаются. BIDMC (из MIMIC-II) мог пересекаться с MIMIC-III по пациентам — не
  проверить, но BIDMC здесь не используется.
- ЧСС для условия `hr` считается по апстроукам PPG в окне (±0.5 с), то есть это «PPG → ЧСС».

## Запуск (из корня репозитория на кластере)
```
bash experiments/exp08b_information/run.sh stage0     # или локально: python stage0.py
bash experiments/exp08b_information/run.sh stage1
bash experiments/exp08b_information/run.sh download   # login-нода (сеть)
bash experiments/exp08b_information/run.sh features
bash experiments/exp08b_information/run.sh stage2
.venv/bin/python experiments/exp08b_information/stage3.py --work experiments/exp08_flow_uncertainty/work \
    --windows-only --out experiments/exp08b_information/results/stage3   # окна для генераторов
bash experiments/exp08b_information/run.sh stage3 a.npz,b.npz
```
Локальная проверка кода на фальшивых записях: `python smoke_records.py --out .smoke/work --results .smoke/res`,
затем скрипты с `--work .smoke/work` (`stage2.py --quick`, `stage3.py --fake`).

Результаты: `results/bits.csv` (все этапы), `results/stage0/fig1_synthetic.png`, `results/stage1/fig2_time_vs_shift.png`,
`results/stage2/fig3_conditions.png`, `results/stage2/over_hr.csv` (сколько PPG даёт сверх ЧСС, парно по людям).
