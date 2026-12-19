# RIVO Smart Price AI

**Disciplina:** Matematici fundamentale pentru inteligență artificială I  
**Student:** David Bianca  
**Profesor:** Covei Dragoș Pătru

## Problema reală

O agenție imobiliară din Satu Mare (RIVO Imobiliare) trebuie să stabilească prețul corect de vânzare al unui apartament. Dacă prețul e prea mare, apartamentul nu se vinde. Dacă e prea mic, proprietarul pierde bani.

Programul este un **AI care învață din exemple**: primește 80 de apartamente cu prețul cunoscut, învață din ele și apoi estimează prețul pentru 20 de apartamente noi.

## Datele

Datele sunt scrise direct în program, în două dicționare Python:

- `antrenare`: 80 de apartamente (A01–A80) folosite pentru învățare
- `test`: 20 de apartamente noi (T01–T20) folosite doar pentru verificare

Fiecare apartament are 4 atribute și prețul:

```python
"A01": {"suprafata": 71, "camere": 3, "vechime": 22, "distanta": 1.9, "pret": 85400}
```

- `suprafata` – metri pătrați
- `camere` – numărul de camere
- `vechime` – vârsta blocului în ani
- `distanta` – distanța până la centru, în km
- `pret` – prețul în euro

## Cele 3 metode (tipuri de AI)

1. **AI bazat pe reguli**: o regulă simplă, preț = suprafață × prețul mediu pe m².
2. **AI bazat pe exemple, k-NN (k cei mai apropiați vecini)**: pentru un apartament nou caută cele mai asemănătoare 5 apartamente din antrenare, folosind distanța euclidiană:

   d(a, b) = √( Σ ((aᵢ − bᵢ) / maxᵢ)² )

   apoi folosește prețul lor mediu pe m².
3. **Regresie liniară, metoda celor mai mici pătrate**:

   preț = b₀ + b₁·suprafață + b₂·camere + b₃·vechime + b₄·distanță

   Scris matricial y = X·b. Căutăm b care minimizează ‖X·b − y‖². Soluția verifică ecuațiile normale (Xᵀ X) b = Xᵀ y, care au soluție unică pentru că det(Xᵀ X) ≠ 0.

## Rezultate pe cele 20 de apartamente de test

| Metoda | Eroare medie |
|---|---|
| Regula (preț mediu pe m²) | 6.099 € (9,1%) |
| k-NN (AI bazat pe exemple) | 5.466 € (7,6%) |
| Regresie liniară | 4.589 € (6,7%) |

Ce a învățat regresia: fiecare m² adaugă aproximativ 1.106 €, iar fiecare km față de centru scade prețul cu aproximativ 2.330 €.

## Rulare

```bash
pip install -r requirements.txt
python main.py
```

Programul afișează prețul estimat pentru fiecare apartament de test, eroarea fiecărei metode și salvează graficul `grafic_test.png`.
