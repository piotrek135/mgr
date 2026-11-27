# Dane i modele

## Zbiory

- [DAIR-V2X: oficjalne repozytorium i pobieranie](https://github.com/AIR-THU/DAIR-V2X).
- [V2X-Seq: oficjalne repozytorium i pobieranie SPD](https://github.com/AIR-THU/DAIR-V2X-Seq).

Warunki dostępu i adresy archiwów określają autorzy zbiorów.

Pełne zbiory podlinkowano w [Public-V2X-Datasets](https://drive.google.com/drive/folders/1gnrw5llXAIxuB9sEKKCm6xTaJ5HQAw2e). Wybierz DAIR-V2X-I (`single-infrastructure-side`) oraz V2X-Seq-SPD (`infrastructure-side`).

Najpierw skonfiguruj workspace: `python scripts/configure_workspace.py`. Układ poniżej jest względny wobec wybranego workspace, domyślnie `workspace/`.

Umieść dane w workspace:

```text
data/raw/dair_i/single-infrastructure-side/
data/raw/V2X-Seq-SPD/infrastructure-side/
```

Każdy katalog musi zawierać `data_info.json`, obrazy, etykiety kamerowe i kalibrację. Dla obu zbiorów należy zachować pliki kalibracji wskazane w `data_info.json`.

## Odtworzenie formatów wejściowych

```bash
python scripts/prepare_data.py --dataset dair --execute
python scripts/prepare_data.py --dataset spd --execute
```

Konwersję DAIR realizuje własny kod przekształcania adnotacji i kalibracji. Wymiary zapisuje w kolejności `h,w,l`, a etykiety w pomocniczym, wypoziomowanym układzie współrzędnych; rzeczywistą projekcję zachowuje w macierzy P2. Pliki informacyjne tworzy przy użyciu narzędzi MMDetection3D. Konwersja tworzy dowiązania do źródłowych obrazów, dlatego należy pozostawić je w pierwotnej lokalizacji.

Podziały danych i kolejność klatek określają pliki w `results/splits/`. DAIR obejmuje 5042 klatki treningowe i 2016 klatek walidacyjnych. Zagnieżdżone podzbiory powstają z jednej permutacji Python `random.Random(2026)`: 50, 252, 504, 1260 i 5042 klatki.

Dla SPD zachowano 6759 klatek treningowych, 1075 kontrolnych i 3441 końcowych. Plik `spd_frame_manifest.csv` przechowuje kolejność i segmenty, a plik wyłączeń identyfikuje niejednoznaczną trajektorię GT; jej bryły pozostają w danych detekcyjnych.

## Wagi KITTI

Adresy i SHA-256 oryginalnych wag podaje `configs/source_models.json`. Pobieranie wymaga jawnego polecenia:

```bash
python scripts/download_source_models.py --execute
```

Skrypt weryfikuje SHA-256 i zachowuje zgodne pliki. Bez `--execute` wyświetla plan pobierania.

Skrypt pobiera oficjalne wagi ImVoxelNet z OpenMMLab. Lokalny plik użyty w pracy, pobrany w lipcu 2026 r., różni się od nich wartościami części wag. Przyczyny tej różnicy ani jej wpływu na wyniki ponownego treningu nie ustalono.

## Wagi dostrojone w pracy

Wagi modeli wytrenowanych w ramach pracy nie będą publikowane, ponieważ nie znaleziono jednoznacznych warunków zezwalających na ich redystrybucję. Można je odtworzyć przez trening zgodnie z udostępnionymi konfiguracjami i notebookami. Posiadane lokalnie checkpointy można wykorzystać przez import istniejącego workspace.

Podgląd tabel i wykresów referencyjnych nie wymaga wag modeli ani danych zbiorów. Wizualizacja prostopadłościanów na obrazach wymaga lokalnych obrazów, adnotacji i kalibracji oraz zapisanych wyników detekcji.
