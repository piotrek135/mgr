# Autorstwo i zależności

| Projekt | Wersja używana | Rola | Licencja kodu / warunki udostępniania |
|---|---|---|---|
| [MMDetection3D](https://github.com/open-mmlab/mmdetection3d) | 1.4.0, commit `fe25f7a51d36e3702f961e198894580d83c4387b` | SMOKE, ImVoxelNet, dane i AP | Apache-2.0 |
| [MMCV](https://github.com/open-mmlab/mmcv) | 2.1.0 | Operatory CUDA/CPU | Apache-2.0 |
| [MMDetection](https://github.com/open-mmlab/mmdetection) | 3.3.0 | Komponenty detektorów | Apache-2.0 |
| [MMEngine](https://github.com/open-mmlab/mmengine) | 0.10.7 | Trening i konfiguracje | Apache-2.0 |
| [SimpleTrack](https://github.com/tusen-ai/SimpleTrack) | commit `05c96bb7ed98fc179856f327544612a66c839b5e` | Oficjalny tracker `mot_3d` | MIT |
| [StabilityIndex](https://github.com/jbwang1997/StabilityIndex) | commit `be6460dc212c8c7a87e4f7869f51bbf780f3f015` | Główna miara stabilności SI | Apache-2.0 |
| [DAIR-V2X](https://github.com/AIR-THU/DAIR-V2X) | dane infrastrukturalne DAIR-V2X-I | Zbiór i opis formatu | Dane według warunków ich autorów |
| [V2X-Seq](https://github.com/AIR-THU/DAIR-V2X-Seq) | SPD, infrastructure-side | Dane sekwencyjne | Dane według warunków ich autorów |

Biblioteki pobiera się z repozytoriów autorów. Nie dołączono całych ich źródeł do własnego pakietu. Konfiguracje modeli bazują na ustawieniach MMDetection3D; poprawki w `patches/` dotyczą plików tego projektu i podlegają jego licencji.

Repozytorium zawiera plik `waymo_stability_index.py` z oficjalnej implementacji Stability Index, udostępnionej na licencji Apache-2.0. Tekst licencji znajduje się w [LICENSES/StabilityIndex-LICENSE](LICENSES/StabilityIndex-LICENSE). Wykorzystano pięć oryginalnych funkcji numerycznych autorów. Adapter dostosowuje je do danych SPD i korzysta z operatorów przecięcia brył z MMCV, dzięki czemu instalacja OpenPCDet nie jest wymagana.

Warunki licencji bibliotek nie określają automatycznie praw do rozpowszechniania obrazów, adnotacji i wag. Te pliki pobiera się oddzielnie; repozytorium ich nie redystrybuuje. Tabele zbiorczych wyników są wynikiem własnych eksperymentów.
