# Exp 03: пульс по каждому человеку для моделей Exp 02

## Зачем

В Exp 02 ранняя остановка убрала запоминание (train-пульс 1.3 → 6.4), но test остался 9–10 (v1: 9.3 и 9.8). Валидационный пульс при этом 4.2–4.5. Неясно почему, потому что:
- val считается по ~12 людям из **пяти** датасетов (из WESAD и DALIA в val по одному человеку: S16 и S14), а test-цифры только по WESAD и DALIA;
- test состоит из 6 людей, и один трудный человек сильно двигает среднее.

Здесь считаем MAE пульса по каждому из 15 людей WESAD и DALIA (6 test, 2 val, 22 train-человека без val) для лучшей эпохи каждого запуска Exp 02. Все модели смотрят на одни и те же окна (до 300 окон по 8 с на человека).

## Что читать из результата

- val-человек и test-человек у одной модели: оба не участвовали в обучении. Если val-люди тоже 8–10, то дело в модели, а не в «трудных» test-людях.
- Если у val ~4 при тех же датасетах, а у test 9–10, то test-люди выбраны неудачно.
- Сравнение с весами авторов и v1/v2 по тем же людям: `local_results/d5_all_*.json` (те же люди и окна, 300 на человека).

## Запуск на Avon

Нужны готовые `results/<запуск>/best.json`, `val_subjects.json` и чекпойнты `runs/exp02_<запуск>` (запуск без них пропускается). Из корня репозитория:

```bash
mkdir -p experiments/exp03_per_subject_exp02/logs
sbatch experiments/exp03_per_subject_exp02/run.slurm           # все готовые из A B C
sbatch experiments/exp03_per_subject_exp02/run.slurm --runs B C
# только запуск A, в отдельный файл (иначе перезапишется per_subject.json с B и C):
sbatch experiments/exp03_per_subject_exp02/run.slurm --runs A --out experiments/exp03_per_subject_exp02/results/per_subject_A.json
```

Один GPU, до 6 часов. Результат: `experiments/exp03_per_subject_exp02/results/per_subject.json` (ключ `датасет/человек/роль/запуск`: `mae_hr`, `hr_corr`, `hr_real_mean`, `hr_fake_mean`, `frac_err_over_10`, `rmse`), в конце лога сводка по ролям.

## Что забрать на ноутбук

```bash
rsync -av avon:<путь>/experiments/exp03_per_subject_exp02/results/ local_results/exp03/
rsync -av avon:<путь>/experiments/exp03_per_subject_exp02/logs/ local_results/exp03/logs/
```
