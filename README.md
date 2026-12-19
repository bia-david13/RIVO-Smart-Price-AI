# RIVO Smart Price AI

**Disciplina:** Matematici fundamentale pentru inteligență artificială I  
**Student:** David Bianca  
**Profesor:** Covei Dragoș Pătru

## Problema reală

Agenția RIVO Imobiliare din Satu Mare trebuie să stabilească prețul corect de vânzare al unui apartament. Dacă prețul e prea mare, apartamentul stă luni întregi pe piață. Dacă e prea mic, proprietarul pierde bani.

Programul este un AI care **învață din 80 de vânzări** cum depinde prețul de caracteristicile apartamentului. Apoi estimează prețul pentru **20 de apartamente noi**.

## Datele

Datele sunt scrise direct în program, în două dicționare Python:

- `antrenare`: 80 de apartamente (A01–A80), cu prețul cunoscut
- `test`: 20 de apartamente noi (T01–T20); prețul lor real se folosește doar la final, pentru verificare

```python
"A01": {"suprafata": 71, "camere": 3, "vechime": 22, "distanta": 1.9, "pret": 85400}
```

## Modelul matematic: o problemă de optimizare

preț = w₀ + w₁·suprafață + w₂·camere + w₃·vechime + w₄·distanță

Datele de antrenare formează matricea A (80 × 5) și vectorul prețurilor b. AI-ul caută ponderile w care fac eroarea cât mai mică:

**min E(w) = ‖A w − b‖²**

| Pas | Concept din curs | Ce face în program |
|---|---|---|
| 1 | Matricea de date, rang (Curs 1) | rang(A) = 5, coloanele sunt liniar independente |
| 2 | Metoda celor mai mici pătrate (Curs 6) | ∇E(w) = 0 ⇒ ecuațiile normale AᵀA w = Aᵀb |
| 3 | Funcționale pătratice, criteriul lui Sylvester (Curs 7) | toți minorii lui AᵀA sunt > 0 ⇒ AᵀA pozitiv definită ⇒ minimul există și este unic |
| 4 | Factorizarea Cholesky (Curs 10) | AᵀA = L Lᵀ, apoi L y = Aᵀb și Lᵀ w = y prin substituție |
| 5 | Pseudoinversa Moore–Penrose (Curs 9) | verificare: w = A⁺b dă aceleași ponderi |
| 6 | Aplicare | prețul estimat pentru fiecare din cele 20 de apartamente de test |

## Ce a învățat programul

| Pondere | Valoare |
|---|---|
| preț de bază w₀ | 12.776 € |
| fiecare m² | +1.106 € |
| fiecare cameră | +1.477 € |
| fiecare an de vechime | −177 € |
| fiecare km față de centru | −2.330 € |

Pe cele 20 de apartamente de test, eroarea medie este **4.589 € (6,7%)**.

## Rulare

```bash
pip install -r requirements.txt
python main.py
```

Programul afișează toți pașii, prețul estimat pentru fiecare apartament de test și salvează graficul `grafic_test.png`.
