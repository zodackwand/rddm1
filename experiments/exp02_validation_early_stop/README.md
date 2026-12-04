# Exp 02: валидация по людям и ранняя остановка

## Зачем

`rddm_v1` и `rddm_v2` запоминают обучающих людей: на train-людях пульс 1.3–2.0 уд/мин, на test-людях WESAD и DALIA 7–15. У весов авторов разрыва нет (по всем 15 людям 1.1–4.9).
Во время обучения мы никак не видели, когда модель начинает запоминать людей, и брали последнюю эпоху. Лучший test-пульс у v1/v2 был уже около эпохи 100, дальше только хуже, а lr падал до нуля.

Здесь мы:
- откладываем часть **людей из train** в валидацию (модель на них не учится) и каждые 10 эпох считаем на них пульс и RMSE;
- останавливаемся, когда валидационный пульс перестал улучшаться, и берём **лучшую эпоху**, а не последнюю;
- пробуем два способа мешать запоминанию людей. Тестовые люди не трогаются, итоговая цифра честная.

## Запуски

Все запуски: 1 GPU, батч 128, cosine на 1000 эпох (как в коде авторов, lr остаётся высоким), до 300 эпох, валидация каждые 10 эпох, остановка после 6 валидаций без улучшения (60 эпох).

| Запуск | Флаги | Что проверяет | Чекпойнты |
|---|---|---|---|
| `A` | (база) | только валидация, ранняя остановка и lr как у авторов | `runs/exp02_A` |
| `B` | `--stretch 0.25 --ppg-noise 0.05` | A + аугментация: у половины окон ECG, PPG и маска ROI растягиваются на одинаковый коэффициент до 25% (пульс ниже), в PPG добавляется шум | `runs/exp02_B` |
| `C` | `--weight-decay 0.1` | A + weight decay 0.1 вместо 0.01 | `runs/exp02_C` |

Валидация: около 10% людей каждого датасета из train (не меньше одного, всего ~12 человек, список в `results/<запуск>/val_subjects.json`, одинаковый во всех запусках), по 100 окон по 8 с на датасет. В обучении этих людей нет. Метрика остановки: MAE пульса, как в статье.

Время: эпоха 6.3 мин, плюс 1–3 мин на каждую валидацию. Верхний предел 300 эпох около 35 часов, при остановке около 100–150 эпох это 12–18 часов.

## Запуск на Avon

Из корня репозитория:

```bash
git pull
bash experiments/exp02_validation_early_stop/submit.sh
squeue --me
```

`submit.sh` ставит в очередь:
1. `preprocess.py --ids-only` (CPU), только если файлов `datasets/*/subj_train_{4,8}sec.npy` ещё нет (их же пишет Exp 01). Если задача Exp 01 уже стоит в очереди: `IDS_JOB=<jobid> bash experiments/exp02_validation_early_stop/submit.sh`.
2. Три обучения (A, B, C), стартуют после шага 1.
3. После каждого обучения `eval_best.slurm`: RMSE, FD и пульс лучшей эпохи на всём тесте и на первых 2000 окнах train (как для v1 и v2).

Лимит 3 GPU на пользователя: если Exp 01 уже занимает GPU, часть задач подождёт в очереди.
Логи: `experiments/exp02_validation_early_stop/logs/`. Результаты: `experiments/exp02_validation_early_stop/results/<запуск>/`.

### Если обучение упёрлось в лимит 48 ч

Оценка не стартует (зависимость не выполнится). Нужно убрать её и продолжить с `last.pt` тем же путём (валидационный лучший результат тоже сохранён в нём):

```bash
squeue --me   # exp02-eval-* в состоянии DependencyNeverSatisfied
scancel <id eval>
EXP=experiments/exp02_validation_early_stop
sbatch --output=$EXP/logs/train_A_%j.log $EXP/train.slurm --path runs/exp02_A --results $EXP/results/A
```

После остановки (в `results/<запуск>/` появится `stopped.flag`) оценку запустить руками:

```bash
sbatch --output=$EXP/logs/eval_A_%j.log $EXP/eval_best.slurm A
```

### Проверка по ходу

```bash
tail -n 4 experiments/exp02_validation_early_stop/logs/train_*.log
grep -h "validation" experiments/exp02_validation_early_stop/logs/train_*.log
```

В начале лога: `train windows ..., validation subjects ..., validation windows ...`. Строка `validation epoch N hr X rmse Y BEST` показывает прогресс. Если пульс на валидации вообще не падает ниже ~8, регуляризатор не помогает.

## Что забрать на ноутбук

Результаты (`best.json`, `val_log.jsonl`, `eval_test/metrics.json`, `eval_train/metrics.json`, `.npz` и картинки) и логи. Чекпойнты не нужны.
Команды запускать **на ноутбуке**, `AVON` — твой логин на кластере:

```bash
export AVON=<логин>@avon.scrtp.warwick.ac.uk
REMOTE='~/research/theoretical_signals/rddm1/experiments/exp02_validation_early_stop'
LOCAL=~/research/theoretical_signals/local_results/exp02
mkdir -p $LOCAL
rsync -avz "$AVON:$REMOTE/results/" $LOCAL/results/
rsync -avz "$AVON:$REMOTE/logs/" $LOCAL/logs/
```

Только цифры, без `.npz`:

```bash
rsync -avz --include='*/' --include='*.json' --include='*.jsonl' --include='*.png' --include='*.log' --exclude='*' \
  "$AVON:$REMOTE/" $LOCAL/
```

## Как читать результат

Главная метрика: MAE пульса на **test** WESAD и DALIA (`results/<запуск>/eval_test/metrics.json`, поле `mae_hr`). У v1: 9.31 и 9.76, у весов авторов 1.99 и 2.57, в статье 1.40 и 4.49.
- **Test-MAE падает до 5 и ниже:** найден способ получить обобщающую модель. Сравнить A, B и C: что именно помогло, и по `val_log.jsonl`, на какой эпохе остановились.
- **A лучше v1, но B и C не лучше A:** помогает сама остановка по валидации и lr, а не регуляризаторы.
- **Все три остаются на 8–10:** запоминание людей этими средствами не лечится, значит, у авторов другие данные или обучение, которые мы не знаем.
- Валидационные люди (~12) и их пульс шумные, кривая `val_log.jsonl` может прыгать. Важно сравнить с test: совпадает ли лучшая эпоха на валидации с лучшей на test (для этого есть `diag2_epoch_curve.py` на сохранённых чекпойнтах, но в Exp 02 сохраняется только лучший).
- Сравнить также train-пульс (`eval_train`): если он вырос относительно v1 (1.4), а test упал, регуляризатор работает как задумано.
