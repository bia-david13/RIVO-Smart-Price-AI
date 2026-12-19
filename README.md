# RIVO Smart Price AI

**Disciplina:** Matematici fundamentale pentru inteligență artificială I  
**Student:** David Bianca  
**Profesor:** Covei Dragoș Pătru

## Problema

O agenție imobiliară din Satu Mare trebuie să aleagă prețul de vânzare al unui apartament. Programul învață din 80 de apartamente vândute și apoi estimează prețul pentru 20 de apartamente noi.

## Datele

Datele (simulate) sunt scrise în program în două dicționare:

- `antrenare`: 80 de apartamente cu prețul cunoscut
- `test`: 20 de apartamente noi, pentru verificare

```python
"A01": {"suprafata": 71, "camere": 3, "vechime": 22, "distanta": 1.9, "pret": 85400}
```

## Metoda

Modelul: preț = w0 + w1·suprafață + w2·camere + w3·vechime + w4·distanță

Datele de antrenare formează matricea A și vectorul de prețuri b. Căutăm ponderile w pentru care eroarea ‖A·w − b‖² este cât mai mică (metoda celor mai mici pătrate). Asta înseamnă să rezolvăm sistemul:

(Aᵀ·A)·w = Aᵀ·b

## Rezultate

Programul a învățat că fiecare m² adaugă aproximativ 1.106 €, iar fiecare km față de centru scade prețul cu aproximativ 2.330 €. Pe cele 20 de apartamente de test, eroarea medie este **6,7%**.

## Rulare

```bash
pip install -r requirements.txt
python main.py
```

Programul afișează prețul estimat pentru fiecare apartament de test și salvează graficul `grafic_test.png`.
