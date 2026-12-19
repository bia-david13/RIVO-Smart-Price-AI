# RIVO Smart Price AI

Estimarea prețului apartamentelor și recomandarea prețului optim de listare prin metode de algebră liniară și inteligență artificială

**Universitate:** Academia de Studii Economice din București (ASE)  
**Facultate:** Cibernetică, Statistică și Informatică Economică (CSIE)  
**Disciplina:** Matematici fundamentale pentru inteligență artificială I (Anul I)  
**Student:** David Bianca  
**Profesor coordonator:** Covei Dragoș Pătru

## Descrierea proiectului

Acest depozit conține implementarea în Python a unui model care estimează prețul unui apartament din Satu Mare pe baza caracteristicilor lui (suprafață, număr de camere, etaj, vechime, distanța față de centru, renovare) și recomandă agenției imobiliare (studiu de caz: RIVO Imobiliare) prețul optim de listare.

Problema reală: un apartament listat prea scump stă luni de zile pe piață, iar unul listat prea ieftin pierde bani proprietarului. Modelul dă un preț estimat, cu o marjă de eroare, și calculează cu cât trebuie listat peste acest preț.

Datele sunt 100 de apartamente simulate după modelul anunțurilor reale (fișierul `apartamente_satu_mare.csv` este generat de program).

## Metode matematice utilizate

- **Algebră liniară:** matricea de proiectare X, matricea Gram G = XᵀX, determinant, numărul de condiționare (cond(G) = cond(X)²).
- **Metoda celor mai mici pătrate**, rezolvată în trei moduri care dau aceiași coeficienți:
  1. ecuațiile normale XᵀX β = Xᵀy;
  2. pseudoinversa Moore–Penrose β = X⁺y, calculată cu SVD, cu verificarea celor 4 condiții Penrose (Cursul 9);
  3. factorizarea QR, R β = Qᵀy, cu substituție inversă implementată manual (Cursul 10).
- **Evaluarea modelului:** împărțire antrenare/testare (80/20), MAE, RMSE și R².
- **PCA** (analiza componentelor principale) prin SVD pe datele standardizate: arată că suprafața și numărul de camere poartă aproape aceeași informație.
- **Optimizare:** prețul de listare care maximizează valoarea așteptată a vânzării, găsit cu derivata întâi (punct critic) și derivata a doua (maxim).

## Rezultate principale

| Indicator | Valoare |
|---|---|
| R² pe datele de test | 0,968 |
| Eroare medie (MAE) pe test | 3.950 € (5,5%) |
| Diferența între pseudoinversă și QR | 1,1 · 10⁻¹¹ |
| Preț recomandat de listare | +3,5% peste prețul estimat |

## Cum se rulează codul

Instalează bibliotecile necesare:

```
pip install -r requirements.txt
```

Rulează programul:

```
python main.py
```

Programul afișează rezultatele în consolă și salvează datele (`apartamente_satu_mare.csv`) și trei grafice (`grafic_predictie.png`, `grafic_pca.png`, `grafic_pret_optim.png`).
