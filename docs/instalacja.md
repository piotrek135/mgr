# Instalacja i konfiguracja

Podstawowe polecenia instalacji środowiska badawczego zawiera [README](../README.md). Poniżej warianty konfiguracji i środowisko analityczne. Polecenia wykonuj z katalogu głównego repozytorium.

## Interpreter Python

Instalator wymaga Pythona 3.10.20 wskazanego przez `THESIS3D_PYTHON`. Opcjonalny bootstrap przez uv:

```bash
python3 -m venv .venv-bootstrap
.venv-bootstrap/bin/python -m pip install uv==0.11.33
.venv-bootstrap/bin/uv python install 3.10.20
THESIS3D_PYTHON="$(.venv-bootstrap/bin/uv python find 3.10.20)" bash environment/setup_wsl.sh research
source .venv-research/bin/activate
```

Wymagane zależności systemowe Ubuntu: `build-essential`, `git`, `ninja-build`, `python3-venv`, `python3-dev`, `libgl1`, `libglib2.0-0` oraz CUDA Toolkit 12.8. Instalację CUDA w WSL opisuje [dokumentacja NVIDIA](https://docs.nvidia.com/cuda/archive/12.8.1/wsl-user-guide/index.html).

## Parametry instalatora

- `THESIS3D_ENVIRONMENT`: katalog środowiska, domyślnie `.venv-research`.
- `CUDA_HOME`: katalog toolkitu, domyślnie `/usr/local/cuda-12.8`.
- `TORCH_CUDA_ARCH_LIST`: architektura GPU, dla RTX 5070 Ti `12.0`.
- `MAX_JOBS`: równoległość kompilacji MMCV, domyślnie `8`.

`python scripts/configure_workspace.py --workspace /sciezka` zapisuje absolutne ścieżki danych i bibliotek w `local/paths.json`. `python scripts/check_environment.py` sprawdza referencyjne wersje, operatory GPU i import SimpleTrack. Testy automatyczne uruchom w aktywnym środowisku badawczym:

```bash
python -m unittest discover -s tests -v
```

## Środowisko analityczne

Podgląd tabel i generowanie wykresów z referencji, Python 3.10–3.12:

```bash
python3 -m venv .venv-analysis
source .venv-analysis/bin/activate
python -m pip install -r environment/requirements-analysis.txt
python -m pip install --no-deps -e .
python scripts/reproduce_figures.py
```

Notebooki eksperymentalne wymagają środowiska badawczego.