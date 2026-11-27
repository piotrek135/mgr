# Odtwarzanie wyników

Konfigurację środowiska, danych i wag opisuje [README](../README.md). Poniżej polecenia poszczególnych etapów reprodukcji oraz wariant z importem istniejącego archiwum badań.

## 1. Najprościej: Run All w notebookach

Wybierz kernel środowiska badawczego w WSL. Uruchom notebook 01, 02 lub 03 od pierwszej komórki. Kolejne komórki jawnie pokazują przygotowanie danych, warianty treningu, inferencję, ocenę i generowanie wykresów.

- Ukończone, zgodne treningi i inferencje są wczytywane z dysku.
- Brakujący etap zostaje uruchomiony. Przerwany trening z checkpointem jest wznawiany.
- Brakujące metryki i tabele są odtwarzane z predykcji; wykresy korzystają z uzyskanych tabel.
- `results/reference/` jest używany dopiero do porównania wyników na końcu. Jego brak nie blokuje badań.

Ustaw `WORKSPACE` w komórce początkowej albo skonfiguruj `local/paths.json`. Potrzebne są zbiory opisane w `dane_i_modele.md`; notebooki nie pobierają dużych archiwów zbiorów. Źródłowe wagi KITTI pobierają się automatycznie przy pierwszym potrzebnym uruchomieniu modelu.

Nowe wyniki notebooków trafiają do `outputs/reproduction/ch05/results`, `ch06/results`, `ch07/results`, a wykresy do sąsiednich katalogów `figures`. Logi są w `outputs/reproduction/logs`. Bez ukończonych modeli Run All może oznaczać wielogodzinne treningi.

Do samego podglądu referencji, bez eksperymentów, służy `python scripts/reproduce_figures.py` i lekkie środowisko analityczne.

Poniżej opisano także ręczne wykonywanie pojedynczych etapów. CLI domyślnie zapisuje pomocnicze wyniki w `outputs/`; przełącznik `--output-dir outputs/reproduction` wybiera ten sam katalog roboczy co notebooki.

## 2. Korzystanie z ukończonych badań autora

W katalogu repozytorium:

```bash
python scripts/import_existing_results.py /sciezka/do/projektu-z-wynikami
```

Następnie wykonaj trzy notebooki. Notebooki generują wyniki w `outputs/`, nie modyfikują tabel referencyjnych ani pracy. Ponowne wywołanie zgodnego, zaimportowanego treningu zwraca jego istniejący artefakt i kończy działanie bez wykonania epok.

Niekompletny artefakt nie jest automatycznie zastępowany treningiem. Jeśli konfiguracja zmieniła się po imporcie, program nie uznaje starego wyniku za zgodny. Po celowej zmianie protokołu korzystaj z nowego workspace.

## 3. Rozpoczęcie od surowych danych

Przygotuj środowisko i `local/paths.json`, wskazując nowy workspace oraz biblioteki. Zachowaj osobny katalog źródłowego archiwum badań.

```bash
python scripts/download_source_models.py --execute
python scripts/prepare_data.py --dataset dair --execute
python scripts/prepare_data.py --dataset spd --execute
```

Istniejące indeksy nie są nadpisywane. Aby przeliczyć je od nowa, wybierz nowy workspace.

## 4. Rozdział 5 — DAIR

Listy dostępnych identyfikatorów:

```bash
python scripts/run_experiment.py --stage training
python scripts/run_experiment.py --stage inference
python scripts/run_experiment.py --stage evaluation
```

Główne treningi:

```bash
python scripts/run_experiment.py --stage training --id dair/smoke/finetune_full/100pct/seed2026 --execute
python scripts/run_experiment.py --stage training --id dair/imvoxelnet/finetune_full/100pct/seed2026 --execute
```

Dla mniejszych podzbiorów zamień `100pct` na `001pct`, `005pct`, `010pct` albo `025pct`. Pozostałe przebiegi z pracy to `scratch_control` obu modeli oraz `finetune_partial` ImVoxelNet. Każdy wariant pełnego dostrajania rozpoczyna się od wag KITTI, nie od wyniku mniejszego podzbioru.

Po treningu uruchom inferencję i ocenę osobno:

```bash
python scripts/run_experiment.py --stage inference --id adaptation/imvoxelnet/validation/finetune_full_100pct --execute
python scripts/run_experiment.py --stage evaluation --id adaptation/imvoxelnet/validation/finetune_full_100pct --execute
```

Analogicznie postępuj dla SMOKE, pozostałych podzbiorów i kontroli. Ocena bez adaptacji ma identyfikator `adaptation/<model>/validation/zero_shot_000pct`.

Wznowienie przerwanego treningu:

```bash
python scripts/run_experiment.py --stage training --id dair/imvoxelnet/finetune_full/100pct/seed2026 --resume --execute
```

Program nie rozpoczyna ponownie ukończonego przebiegu. W katalogu niekompletnego treningu wymaga jawnego `--resume`. Po przygotowaniu końcowych predykcji pomocniczą analizę klas mniejszościowych odtwarza:

```bash
python scripts/run_experiment.py --stage minority --execute
```

To odczyt zapisanych predykcji, bez uczenia i inferencji. Końcowe tabele tej analizy są również dołączone w `results/reference/minority/`.

## 5. Rozdział 6 — geometria

Najpierw wymagane są pełne predykcje G0 z DAIR. Następnie:

```bash
python scripts/run_experiment.py --stage geometry --execute
```

Etap przygotowuje warianty G1/G2, parametry nominalne, płaszczyzny, analizy G3/G4 i brakujące pliki skorygowanych predykcji. Zachowuje istniejące predykcje. Nie uruchamia detektora ani AP.

Dla każdej pozycji `calibration/...` uruchom osobno inferencję i ocenę, np.:

```bash
python scripts/run_experiment.py --stage inference --id calibration/imvoxelnet/validation/g2_focal_0p99 --execute
python scripts/run_experiment.py --stage evaluation --id calibration/imvoxelnet/validation/g2_focal_0p99 --execute
```

Dokładne identyfikatory wypisuje program bez `--id`. Dla korekcji G3 wystarcza etap `evaluation` na zapisanych predykcjach. Historycznych ocen AP osobno dla kamer i starej twardej korekcji do poziomu z0 nie włączono do publikacji, ponieważ nie są podstawą tabel i wykresów końcowego rozdziału.

Współczynnik korekcji był dobierany eksploracyjnie na walidacji. Repozytorium zachowuje ten fakt i nie zmienia go w niezależny test.

### Dodatkowa kontrola poziomej jezdni

Sekcja 8 notebooka 02 dodaje wariant `g3a_horizontal_ray_a025`: poziomą płaszczyznę
`z=z0` i promieniową korekcję o sile `alpha=0.25`. Zestawia go z G0 oraz istniejącą
korekcją RANSAC przy tym samym alpha. Poziomy kamer pochodzą wyłącznie z części
treningowej, z tego samego odpornego dopasowania mediany co w etapie geometrii.

Po wykonaniu sekcji 1–3 można uruchomić samą sekcję 8. Korzysta ona z zapisanych
predykcji; nie wywołuje treningu ani inferencji. Zapisuje predykcje obu modeli,
audyty, metryki AP40, `comparison_ap40.csv` dla wszystkich klas oraz `protocol.json`
w `outputs/reproduction/geometry/horizontal_control_a025_v1/`. Podkatalog każdego
modelu zawiera `g3a_horizontal_ray_a025/predictions.pkl` i `evaluation/metrics.json`.
Ukończone obliczenia są wczytywane po sprawdzeniu wejść i zapisanych plików.
Dotychczasowe wyniki i tabele referencyjne pozostają niezmienione. Zestawienie ma
charakter dodatkowej analizy walidacyjnej; nie dobiera ponownie alpha ani z0 pod AP.

## 6. Rozdział 7 — SPD i SimpleTrack

### Początkowe dostrajanie oraz kontynuacja

Punktem wyjścia są wagi DAIR z ósmej epoki. Osobno dla każdego modelu:

```bash
python scripts/run_experiment.py --stage training --id spd/smoke/initial --execute
python scripts/run_experiment.py --stage training --id spd/smoke/continued --execute
```

Dla ImVoxelNet zamień `smoke` na `imvoxelnet`. Początkowy etap trwa cztery epoki. **Kontynuacja odtwarza stan optymalizatora z epoki 3**, wykonuje epoki 4–8 i zastępuje wcześniejszy harmonogram: bazowy LR do epoki 6, spadek od epoki 7. Nie jest to trening od losowych wag ani zwykłe wznowienie starego harmonogramu kończącego się w epoce 4.

Kontynuacja zapisuje kontrolne wyniki epok 4–8. Sprawdź oceny wszystkich kandydatów; istniejące wyniki zostaną wczytane:

```bash
for candidate in old_epoch3 old_epoch4 continued_epoch4 continued_epoch5 continued_epoch6 continued_epoch7 continued_epoch8; do
  python scripts/run_experiment.py --stage candidate --model smoke --id "$candidate" --execute
done
python scripts/run_experiment.py --stage select-spd --model smoke --execute
```

Jeśli po przerwaniu istnieją wagi epoki kontynuowanej, a brakuje jej oceny, uruchom odpowiadającą inferencję `spd/<model>/continued_epochN`. Nie wykonuj ponownie treningu tej epoki. Wybór wag korzysta wyłącznie z kontrolnego Car 3D AP40; nie z oceny końcowej. Historycznie wybrano SMOKE 8 i ImVoxelNet 7.

### Końcowe detekcje i śledzenie

```bash
python scripts/run_experiment.py --stage inference --id spd/smoke/evaluation --execute
python scripts/run_experiment.py --stage track --model smoke --execute
python scripts/run_experiment.py --stage temporal-ap --model smoke --variant T0 --scope full --execute
python scripts/run_experiment.py --stage temporal-ap --model smoke --variant ST --scope full --execute
python scripts/run_experiment.py --stage temporal-ap --model smoke --variant T0 --scope near50 --execute
python scripts/run_experiment.py --stage temporal-ap --model smoke --variant ST --scope near50 --execute
python scripts/run_experiment.py --stage diagnostics --model smoke --execute
python scripts/run_experiment.py --stage stability --model smoke --execute
```

Powtórz dla ImVoxelNet. Kontrole do tabeli wpływu dostrajania wymagają również:

```bash
python scripts/run_experiment.py --stage inference --id spd/smoke/transfer_control --execute
python scripts/run_experiment.py --stage inference --id spd/smoke/initial_evaluation --execute
python scripts/run_experiment.py --stage spd-control --model smoke --id transfer_control --execute
python scripts/run_experiment.py --stage spd-control --model smoke --id initial_evaluation --execute
```

Powtórz dla ImVoxelNet. `initial_evaluation` ocenia wagi po czterech epokach na części końcowej, niezależnie od wyboru późniejszych wag.

Tracker korzysta z oryginalnego kodu autorów, ustalonej konfiguracji oraz kalibracji/timestampów. Adnotacje GT nie są przekazywane do śledzenia. Wykorzystuje się je dopiero w AP, SI i pomocniczej ocenie parametrów. Ukończone oceny AP, SI i błędów parametrów są wczytywane po sprawdzeniu zapisanych wejść i wyników. Zmienione wejście powoduje komunikat zamiast użycia starej oceny.

## 7. Wyniki nowego wykonania a wyniki referencyjne

`results/reference/` to zamrożone końcowe wyniki pracy. Notebooki obliczeniowe nie używają ich do tworzenia własnych wyników. Nowe obliczenia zapisują wyniki do workspace lub `outputs/` i **nie zastępują automatycznie referencji**.

Po odtworzeniu etapów zbierz ukończone metryki i wygeneruj wykresy z obliczeń:

```bash
python scripts/collect_results.py
python scripts/reproduce_figures.py --tables outputs/recomputed
```

Można ograniczyć oba polecenia przez `--chapter 5`, `--chapter 6` albo `--chapter 7`. Zbieranie nie oblicza brakujących metryk: przy braku wejścia podaje błąd. Nie kopiuje liczb AP/SI z tabel referencyjnych. Dla zaimportowanego archiwum może wczytać ukończone, poprawione oceny historyczne; pochodzą one z tych samych zapisanych predykcji.

Notebooki samodzielnie zbierają wyniki do swoich katalogów i przekazują je funkcjom rysującym. Nie trzeba ręcznie zmieniać źródła tabel. Nie należy mieszać nowych wag z historycznymi predykcjami.

Dokładne odtworzenie tabel z zapisanych wejść jest innym sprawdzeniem niż ponowny trening. Trening GPU może wykazywać niewielkie różnice numeryczne między środowiskami; nie obiecujemy identycznych wartości dla dowolnej karty i bibliotek.
