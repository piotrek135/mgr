# Monokularna detekcja 3D w kamerach infrastrukturalnych

Reprodukcja eksperymentów z pracy magisterskiej: adaptacja SMOKE i ImVoxelNet do DAIR-V2X-I, wpływ kalibracji i geometrii jezdni oraz przetwarzanie detekcji przez SimpleTrack na V2X-Seq-SPD. Trzy notebooki obejmują przygotowanie danych, trening, inferencję, ewaluację i generowanie wykresów.

## Środowisko

Konfiguracja referencyjna: WSL2 / Ubuntu 24.04 x86_64, RTX 5070 Ti 16 GB, CUDA Toolkit 12.8, Python 3.10.20. Wymagane są narzędzia kompilacji C++, Git i `nvcc`.

Uruchomienie eksperymentów na innym sprzęcie, w szczególności z inną kartą graficzną, może wymagać dostosowania ustawień środowiska lub kodu. Dotyczy to m.in. architektury kompilacji CUDA (`TORCH_CUDA_ARCH_LIST`) i dostępnej pamięci GPU. Zmiany parametrów treningu mogą wpływać na uzyskane wyniki.

| Biblioteka | Wersja |
|---|---|
| PyTorch / torchvision | 2.7.1+cu128 / 0.22.1+cu128 |
| MMCV / MMEngine | 2.1.0 / 0.10.7 |
| MMDetection / MMDetection3D | 3.3.0 / 1.4.0 |
| SimpleTrack | commit [`05c96bb`](https://github.com/tusen-ai/SimpleTrack/tree/05c96bb7ed98fc179856f327544612a66c839b5e) |

Polecenia wykonuj z katalogu głównego repozytorium w WSL. `THESIS3D_PYTHON` wskazuje interpreter w wersji 3.10.20:

```bash
export CUDA_HOME=/usr/local/cuda-12.8
export PATH="$CUDA_HOME/bin:$PATH"
export LD_LIBRARY_PATH="$CUDA_HOME/lib64:${LD_LIBRARY_PATH:-}"
export TORCH_CUDA_ARCH_LIST=12.0
export TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1

THESIS3D_PYTHON=python3.10 bash environment/setup_wsl.sh research
source .venv-research/bin/activate
python scripts/configure_workspace.py
python scripts/check_environment.py
```

Instalator przypina wersje zależności, kompiluje MMCV, stosuje poprawki MMDetection3D i rejestruje kernel **Praca 3D (research)**. Pozostałe zależności: `environment/requirements-*.txt`. Alternatywna instalacja Pythona i opcje konfiguracji: [instalacja.md](docs/instalacja.md).

Domyślny workspace to `workspace/`; inny katalog można wskazać przez `configure_workspace.py --workspace /sciezka`. Lokalne ścieżki zapisują się w `local/paths.json`.

## Dane i wagi źródłowe

Wymagane są pełne dane **DAIR-V2X-I** (`single-infrastructure-side`) oraz infrastrukturalna część **V2X-Seq-SPD** (`infrastructure-side`), obejmująca oficjalny trening i walidację. Zbiory są dostępne przez [DAIR-V2X](https://github.com/AIR-THU/DAIR-V2X#dataset-download), [V2X-Seq](https://github.com/AIR-THU/DAIR-V2X-Seq) i podlinkowany przez autorów folder [Public-V2X-Datasets](https://drive.google.com/drive/folders/1gnrw5llXAIxuB9sEKKCm6xTaJ5HQAw2e).

Układ względem workspace:

```text
data/raw/dair_i/single-infrastructure-side/
data/raw/V2X-Seq-SPD/infrastructure-side/
```

Oba katalogi muszą zawierać `data_info.json`, `image/`, `label/` i `calib/`; SPD wymaga również transformacji wirtualnego LiDAR-u do świata. Konwersja korzysta z etykiet dopasowanych do czasu obrazu. Chmury punktów nie są wymagane. Szczegóły formatów i podziałów: [dane_i_modele.md](docs/dane_i_modele.md).

```bash
python scripts/download_source_models.py --execute
python scripts/prepare_data.py --dataset dair --execute
python scripts/prepare_data.py --dataset spd --execute
```

Skrypt pobiera wagi KITTI z OpenMMLab i sprawdza ich SHA-256 według `configs/source_models.json`. Konwersja odtwarza podziały z `results/splits/` i zapisuje przetworzone dane w katalogu roboczym eksperymentów, domyślnie w `workspace/data/processed/`.

Wagi modeli wytrenowanych w ramach pracy nie będą publikowane, ponieważ nie znaleziono jednoznacznych warunków zezwalających na ich redystrybucję. Notebooki umożliwiają ich odtworzenie przez trening zgodnie z udostępnionymi konfiguracjami.

## Uruchomienie eksperymentów

Otwórz notebooki w narzędziu obsługującym format Jupyter i wybierz kernel **Praca 3D (research)**, korzystający z interpretera `.venv-research/bin/python`. Uruchom notebooki w podanej kolejności, w każdym wykonując wszystkie komórki od początku.

| Notebook | Zakres | Wyniki |
|---|---|---|
| [01_transfer_i_adaptacja](notebooks/01_transfer_i_adaptacja.ipynb) | transfer, podzbiory, inicjalizacja, strategie dostrajania — rozdział 5 | `outputs/reproduction/ch05/` |
| [02_kalibracja_i_geometria](notebooks/02_kalibracja_i_geometria.ipynb) | kalibracja, homografia, zakres przestrzenny — rozdział 6 | `outputs/reproduction/ch06/` |
| [03_simpletrack_i_informacja_czasowa](notebooks/03_simpletrack_i_informacja_czasowa.ipynb) | dostrajanie SPD, SimpleTrack, AP40 i SI — rozdział 7 | `outputs/reproduction/ch07/` |

`WORKSPACE = None` odczytuje konfigurację z `local/paths.json`. W pustym workspace notebooki wykonują wszystkie brakujące treningi, inferencje i oceny. Zgodne ukończone etapy są wczytywane; przerwane treningi wznawiane z checkpointów. Po przerwaniu można ponownie wykonać notebook od pierwszej komórki. Pełne badania mogą trwać kilka dni.

Tabele trafiają do `results/`, wykresy do `figures/` w katalogach podanych wyżej. Logi: `outputs/reproduction/logs/`.

Polecenia pojedynczych etapów i szczegóły protokołu: [reprodukcja.md](docs/reprodukcja.md).

Końcowe komórki porównują obliczone metryki z `results/reference/`. Dla tych samych predykcji oczekujemy zgodności do dokładności raportowania; ponowny trening może dać różnice wynikające z niedeterministycznych obliczeń GPU. Różnicę między oficjalnym checkpointem źródłowym ImVoxelNet a lokalnym plikiem użytym w pracy opisuje [dane_i_modele.md](docs/dane_i_modele.md).

Sam podgląd referencyjnych wykresów: `python scripts/reproduce_figures.py` w środowisku analitycznym opisanym w [instalacja.md](docs/instalacja.md).

## Autorstwo i zależności

Autorem własnego kodu projektu jest Piotr Szczerba. Kod jest udostępniany na licencji [Apache-2.0](LICENSE); zakres opisuje [LICENSE-NOTICE.md](LICENSE-NOTICE.md).

SMOKE, ImVoxelNet, MMDetection3D, SimpleTrack i Stability Index pochodzą od autorów tych projektów. Kod własny obejmuje przygotowanie danych, konfiguracje, adaptery, analizę i prezentację wyników. Wersje i licencje zależności: [THIRD_PARTY.md](THIRD_PARTY.md).
