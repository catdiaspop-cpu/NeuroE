# NeuralEngineDemo (Swift + Metal)

Прототип сверхлёгкого 3D-рендера на основе инстансинга нейро-патчей (микро-MLP в регистрах FP16) с остро-гладкой активацией `sharp_smooth` и живым обучением на GPU (Metal Compute).

## Как собрать `.ipa` через GitHub Actions (без Mac)
1. Создай новый репозиторий на GitHub и залей в него все файлы из этого архива (сохраняя структуру папок, включая `.github/workflows/build.yml`).
2. Перейди во вкладку **Actions** -> **Build Unsigned IPA** -> **Run workflow**.
3. После завершения сборки (1–2 минуты) скачай артефакт **`NeuralEngineDemo-IPA`** внизу страницы запуска.
4. Установи `NeuralEngineDemo.ipa` на iPhone через **SideStore** или **LiveContainer**.
