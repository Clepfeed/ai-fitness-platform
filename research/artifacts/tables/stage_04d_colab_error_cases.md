# Stage 4D — ошибки лучшего Colab-запуска

| row_idx | Title | has_desc | True Labels | Pred Labels | Возможная причина |
|---|---|---|---|---|---|
| 2168 | Slow Jog | False | carry_locomotion | knee_dominant, explosive_plyometric | нет исходного Desc: решение только по Title и метаданным; ложная плиометрика: модель переоценила взрывной темп; редкий класс carry_locomotion: мало положительных примеров |
| 1038 | FYR2 Push-Up-Breakdancer-Shoulder-Tap Complex | False | horizontal_push, core_anti_movement, rotation_spiral | core_anti_movement | нет исходного Desc: решение только по Title и метаданным; сложный multi-label случай (3+ паттерна); пропущена ротационная компонента (поворот описан неявно) |
| 31 | Holman Kettlebell Up to Elbow Down | False | core_anti_movement | hip_dominant, explosive_plyometric | нет исходного Desc: решение только по Title и метаданным; ложная плиометрика: модель переоценила взрывной темп; core_anti_movement: вероятность 0.44 чуть ниже порога 0.57 |
| 1959 | Holman Weighted Burpee to Triceps Press | False | knee_dominant, explosive_plyometric, local_isolation | knee_dominant, horizontal_push, core_anti_movement, explosive_plyometric | нет исходного Desc: решение только по Title и метаданным; сложный multi-label случай (3+ паттерна); односуставная изоляция спутана с многосуставным push/pull |
| 587 | MetaBurn Scorpion | False | rotation_spiral, mobility_stretch | core_flexion_ext | нет исходного Desc: решение только по Title и метаданным; пропущена ротационная компонента (поворот описан неявно); растяжка/мобильность спутана с силовым паттерном |
| 672 | Windmills | False | rotation_spiral, mobility_stretch | hip_dominant | нет исходного Desc: решение только по Title и метаданным; пропущена ротационная компонента (поворот описан неявно); растяжка/мобильность спутана с силовым паттерном |
| 1873 | Kettlebell thruster progression | True | knee_dominant, vertical_push, local_isolation | knee_dominant, hip_dominant, vertical_push, explosive_plyometric | сложный multi-label случай (3+ паттерна); ложная плиометрика: модель переоценила взрывной темп; hip_dominant: вероятность 0.62 чуть выше порога 0.54 |
| 1752 | Standing dumbbell upright row | True | local_isolation | horizontal_pull | односуставная изоляция спутана с многосуставным push/pull; local_isolation: вероятность 0.51 чуть ниже порога 0.63 |
| 2449 | Barbell upright row | True | local_isolation | horizontal_pull | односуставная изоляция спутана с многосуставным push/pull; local_isolation: вероятность 0.49 чуть ниже порога 0.63 |
| 2469 | AM Upright Row | True | local_isolation | horizontal_pull | односуставная изоляция спутана с многосуставным push/pull; local_isolation: вероятность 0.49 чуть ниже порога 0.63 |
| 2024 | Plate push | True | carry_locomotion | core_anti_movement | редкий класс carry_locomotion: мало положительных примеров; core_anti_movement: вероятность 0.61 чуть выше порога 0.57 |
| 2169 | High knees | True | carry_locomotion | knee_dominant | редкий класс carry_locomotion: мало положительных примеров; knee_dominant: вероятность 0.42 чуть выше порога 0.42 |
