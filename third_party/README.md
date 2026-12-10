# Сторонние библиотеки

## stb (nothings/stb)

- `stb/stb_image.h` — v2.34, загрузка изображений (PNG, JPEG, TGA, BMP, ...).
- `stb/stb_image_write.h` — запись изображений (используется в автотестах `--texture-test`).

Обе библиотеки распространяются как public domain (Unlicense) / MIT на выбор автора —
см. шапки самих файлов. Компилируются ровно один раз, в `src/stb_image_impl.cpp`;
прикладной код подключает их как обычные заголовки (include-путь добавляется в CMake).

Обновление: просто замените файлы новыми версиями с https://github.com/nothings/stb.
