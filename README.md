# RIVO Smart Price AI

**Disciplina:** Matematici fundamentale pentru inteligență artificială I (ASE)  
**Student:** David Bianca  
**Profesor:** Covei Dragoș Pătru

Estimarea prețului unui apartament cu **metoda celor mai mici pătrate**: programul învață din 80 de apartamente vândute și estimează prețul pentru 20 de apartamente noi.

---

## 1. Problema reală

O agenție imobiliară din Satu Mare (RIVO Imobiliare) trebuie să aleagă prețul la care pune în vânzare un apartament:

- dacă prețul este **prea mare**, apartamentul stă luni întregi pe piață;
- dacă prețul este **prea mic**, proprietarul pierde bani.

De obicei prețul se alege comparând „după ochi” cu alte anunțuri. În acest proiect, programul învață din apartamente deja vândute cât contează fiecare caracteristică și apoi estimează un preț corect pentru apartamente noi.

## 2. Datele

Datele sunt **simulate** (generate de mine, cu valori apropiate de prețurile din Satu Mare; nu sunt vânzări reale). Sunt scrise direct în `main.py`, în două dicționare Python, ca la seminar:

| Dicționar | Câte apartamente | La ce folosește |
|---|---|---|
| `antrenare` | 80 (A01–A80) | programul învață din ele (prețul este cunoscut) |
| `test` | 20 (T01–T20) | verificăm estimările; prețul real se folosește doar la final |

Fiecare apartament are 4 atribute și prețul:

```python
"A01": {"suprafata": 71, "camere": 3, "vechime": 22, "distanta": 1.9, "pret": 85400}
```

| Atribut | Ce înseamnă |
|---|---|
| `suprafata` | suprafața în m² |
| `camere` | numărul de camere |
| `vechime` | vârsta blocului, în ani |
| `distanta` | distanța până la centru, în km |
| `pret` | prețul de vânzare, în euro |

## 3. Modelul matematic

Presupunem că prețul se calculează cu formula:

```
pret = w0 + w1·suprafata + w2·camere + w3·vechime + w4·distanta
```

Numerele `w0, ..., w4` se numesc **ponderi**. Nu le știm dinainte; programul trebuie să le găsească din date.

**Scrierea cu matrice.** Fiecare apartament de antrenare devine o linie a matricei `A` (cu un 1 la început, pentru `w0`), iar prețurile formează vectorul `b`:

```
     | 1   71   3   22   1.9 |          | 85400 |
A =  | 1   61   2   16   4.8 |     b =  | 66600 |
     | ...                   |          |  ...  |
         (80 linii, 5 coloane)            (80 de prețuri)
```

Ar trebui ca `A·w = b`, dar avem **80 de ecuații și doar 5 necunoscute**, deci sistemul nu are soluție exactă. De aceea căutăm ponderile `w` pentru care **eroarea este cât mai mică**:

```
minimizăm  E(w) = ||A·w − b||²  = suma pătratelor diferențelor dintre prețul prezis și prețul real
```

Aceasta este **metoda celor mai mici pătrate** (Cursul 6). Soluția se obține rezolvând sistemul (ecuațiile normale):

```
(Aᵀ·A)·w = Aᵀ·b
```

Acesta are doar 5 ecuații și 5 necunoscute, iar în Python se rezolvă cu `np.linalg.solve`.

## 4. Cum funcționează codul (`main.py`)

| Pas | Ce face | Cod |
|---|---|---|
| 1 | Datele de antrenare și de test, în dicționare | `antrenare = {...}`, `test = {...}` |
| 2 | Construiește matricea `A` și vectorul `b` | funcția `matricea_de_date(date)` |
| 3 | Rezolvă sistemul `(AᵀA)·w = Aᵀb` și găsește ponderile | `w = np.linalg.solve(A.T @ A, A.T @ b)` |
| 4 | Calculează prețul estimat pentru un apartament | funcția `estimeaza(apartament, w)` |
| 5 | Pentru fiecare apartament de test afișează prețul estimat, prețul real și eroarea | bucla `for cod in test:` |
| 6 | Calculează eroarea medie și desenează graficul | `eroare_medie`, `plt.savefig("grafic_test.png")` |

Eroarea pentru un apartament este: `|estimat − real| / real · 100%`.

## 5. Rezultate

### Ce a învățat programul

| Pondere | Valoare | Ce înseamnă |
|---|---|---|
| w0 | 12.776 € | preț de bază |
| w1 | +1.106 € | pentru fiecare m² în plus |
| w2 | +1.477 € | pentru fiecare cameră în plus |
| w3 | −177 € | pentru fiecare an de vechime |
| w4 | −2.330 € | pentru fiecare km mai departe de centru |

Rezultatele au sens: apartamentele mai mari sunt mai scumpe, iar cele mai vechi sau mai departe de centru sunt mai ieftine.

### Prețul estimat pentru cele 20 de apartamente de test

| Cod | m² | Camere | Vechime | Distanță (km) | Estimat | Real | Eroare |
|---|---|---|---|---|---|---|---|
| T01 | 32 | 2 | 47 | 5,2 | 30.655 € | 26.400 € | 16,1% |
| T02 | 99 | 4 | 43 | 4,8 | 109.319 € | 102.000 € | 7,2% |
| T03 | 39 | 1 | 44 | 2,3 | 44.205 € | 48.400 € | 8,7% |
| T04 | 48 | 2 | 38 | 4,6 | 51.337 € | 62.800 € | 18,3% |
| T05 | 84 | 4 | 23 | 2,3 | 102.109 € | 95.400 € | 7,0% |
| T06 | 82 | 4 | 42 | 1,1 | 99.323 € | 97.400 € | 2,0% |
| T07 | 82 | 3 | 28 | 3,7 | 94.272 € | 91.400 € | 3,1% |
| T08 | 92 | 4 | 33 | 2,1 | 109.645 € | 110.200 € | 0,5% |
| T09 | 67 | 2 | 28 | 1,8 | 80.639 € | 79.600 € | 1,3% |
| T10 | 65 | 3 | 30 | 0,6 | 82.346 € | 87.600 € | 6,0% |
| T11 | 86 | 2 | 43 | 0,9 | 101.079 € | 94.700 € | 6,7% |
| T12 | 40 | 2 | 23 | 3,7 | 47.251 € | 57.600 € | 18,0% |
| T13 | 68 | 3 | 39 | 1,9 | 81.037 € | 83.900 € | 3,4% |
| T14 | 64 | 3 | 12 | 1,8 | 81.637 € | 79.000 € | 3,3% |
| T15 | 61 | 2 | 26 | 1,4 | 75.292 € | 69.400 € | 8,5% |
| T16 | 80 | 3 | 3 | 0,8 | 103.251 € | 103.900 € | 0,6% |
| T17 | 90 | 3 | 42 | 2,9 | 102.497 € | 95.000 € | 7,9% |
| T18 | 71 | 3 | 24 | 4,1 | 81.889 € | 78.500 € | 4,3% |
| T19 | 95 | 4 | 37 | 3,2 | 109.689 € | 109.400 € | 0,3% |
| T20 | 38 | 2 | 16 | 3,2 | 47.446 € | 53.700 € | 11,6% |

**Eroarea medie: 6,7%** (aproximativ 4.589 € pe apartament). La T08, T16 și T19 eroarea este sub 1%; cele mai mari erori sunt la apartamentele mici (T01, T04, T12), unde câteva mii de euro înseamnă un procent mare.

![Pret real vs pret estimat](rezultate/grafic_test.png)

*Cu cât punctele sunt mai aproape de linia punctată, cu atât estimarea este mai bună.*

## 6. Concluzii

- Problema reală (ce preț să ceară agenția) a fost scrisă ca o problemă de optimizare: găsirea ponderilor care fac eroarea `||A·w − b||²` minimă.
- Programul învață din 80 de exemple și estimează prețul unor apartamente noi cu o eroare medie de 6,7%.
- **Limite:** modelul este liniar, are doar 4 atribute și datele sunt simulate. Cu date reale și cu mai multe atribute (etaj, cartier, starea apartamentului) estimările ar putea fi mai bune.

## 7. Rulare

```bash
pip install -r requirements.txt
python main.py
```

Programul afișează ponderile, prețul estimat pentru fiecare apartament de test, eroarea medie și salvează graficul `grafic_test.png`.

## Bibliografie

- D. P. Covei, *Algebră liniară și metode matriceale pentru inteligență artificială*, note de curs (Cursurile 1–10), ASE București, 2026.
