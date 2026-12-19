# Estimarea pretului de vanzare al apartamentelor din Satu Mare
# Un AI care invata din exemple (invatare supervizata)
#
# Disciplina: Matematici fundamentale pentru inteligenta artificiala I (ASE)
# Student: David Bianca
#
# Ideea: programul primeste 80 de apartamente pentru care stie pretul (datele de antrenare),
# invata din ele, apoi estimeaza pretul pentru 20 de apartamente noi (datele de test).
# Comparam 3 tipuri de AI:
#   1) AI bazat pe reguli:   o regula simpla, pretul mediu pe metru patrat
#   2) AI bazat pe exemple:  k cei mai apropiati vecini (k-NN)
#   3) AI care invata ponderi: regresie liniara, metoda celor mai mici patrate
#
# Rulare: python main.py

import numpy as np
import matplotlib.pyplot as plt

# ------------------------------------------------------------
# 1. Datele de antrenare: 80 de apartamente cu pretul cunoscut (euro)
#    suprafata = metri patrati, vechime = ani, distanta = km pana la centru
# ------------------------------------------------------------
antrenare = {
    "A01": {"suprafata": 71, "camere": 3, "vechime": 22, "distanta": 1.9, "pret": 85400},
    "A02": {"suprafata": 61, "camere": 2, "vechime": 16, "distanta": 4.8, "pret": 66600},
    "A03": {"suprafata": 90, "camere": 3, "vechime": 16, "distanta": 5.6, "pret": 101900},
    "A04": {"suprafata": 85, "camere": 3, "vechime": 21, "distanta": 4.4, "pret": 99800},
    "A05": {"suprafata": 89, "camere": 3, "vechime": 22, "distanta": 4.0, "pret": 102800},
    "A06": {"suprafata": 47, "camere": 2, "vechime": 3, "distanta": 4.6, "pret": 53800},
    "A07": {"suprafata": 70, "camere": 3, "vechime": 39, "distanta": 2.9, "pret": 77600},
    "A08": {"suprafata": 89, "camere": 3, "vechime": 19, "distanta": 3.4, "pret": 98500},
    "A09": {"suprafata": 66, "camere": 2, "vechime": 9, "distanta": 3.3, "pret": 77200},
    "A10": {"suprafata": 42, "camere": 1, "vechime": 23, "distanta": 5.2, "pret": 45200},
    "A11": {"suprafata": 59, "camere": 3, "vechime": 7, "distanta": 3.1, "pret": 79700},
    "A12": {"suprafata": 71, "camere": 3, "vechime": 26, "distanta": 3.2, "pret": 90000},
    "A13": {"suprafata": 95, "camere": 4, "vechime": 4, "distanta": 1.1, "pret": 111800},
    "A14": {"suprafata": 32, "camere": 1, "vechime": 22, "distanta": 3.2, "pret": 40400},
    "A15": {"suprafata": 69, "camere": 3, "vechime": 4, "distanta": 0.9, "pret": 88800},
    "A16": {"suprafata": 63, "camere": 3, "vechime": 3, "distanta": 5.7, "pret": 75600},
    "A17": {"suprafata": 98, "camere": 3, "vechime": 1, "distanta": 3.0, "pret": 120100},
    "A18": {"suprafata": 87, "camere": 3, "vechime": 6, "distanta": 5.6, "pret": 102900},
    "A19": {"suprafata": 92, "camere": 4, "vechime": 48, "distanta": 5.1, "pret": 103100},
    "A20": {"suprafata": 57, "camere": 2, "vechime": 20, "distanta": 5.0, "pret": 70500},
    "A21": {"suprafata": 68, "camere": 2, "vechime": 37, "distanta": 2.8, "pret": 74300},
    "A22": {"suprafata": 76, "camere": 3, "vechime": 25, "distanta": 3.1, "pret": 90000},
    "A23": {"suprafata": 62, "camere": 3, "vechime": 50, "distanta": 4.4, "pret": 69300},
    "A24": {"suprafata": 43, "camere": 2, "vechime": 44, "distanta": 0.5, "pret": 57800},
    "A25": {"suprafata": 49, "camere": 1, "vechime": 40, "distanta": 5.8, "pret": 43700},
    "A26": {"suprafata": 63, "camere": 2, "vechime": 16, "distanta": 4.3, "pret": 74600},
    "A27": {"suprafata": 79, "camere": 3, "vechime": 5, "distanta": 2.2, "pret": 92000},
    "A28": {"suprafata": 82, "camere": 2, "vechime": 26, "distanta": 4.1, "pret": 94800},
    "A29": {"suprafata": 50, "camere": 2, "vechime": 49, "distanta": 1.5, "pret": 61100},
    "A30": {"suprafata": 47, "camere": 1, "vechime": 36, "distanta": 5.2, "pret": 46400},
    "A31": {"suprafata": 85, "camere": 3, "vechime": 41, "distanta": 4.9, "pret": 93800},
    "A32": {"suprafata": 61, "camere": 2, "vechime": 44, "distanta": 1.4, "pret": 67700},
    "A33": {"suprafata": 56, "camere": 3, "vechime": 11, "distanta": 2.1, "pret": 67900},
    "A34": {"suprafata": 62, "camere": 2, "vechime": 45, "distanta": 2.7, "pret": 64300},
    "A35": {"suprafata": 86, "camere": 3, "vechime": 33, "distanta": 1.1, "pret": 107100},
    "A36": {"suprafata": 69, "camere": 3, "vechime": 31, "distanta": 0.4, "pret": 86900},
    "A37": {"suprafata": 40, "camere": 1, "vechime": 17, "distanta": 0.8, "pret": 57700},
    "A38": {"suprafata": 46, "camere": 2, "vechime": 29, "distanta": 0.9, "pret": 64200},
    "A39": {"suprafata": 96, "camere": 3, "vechime": 10, "distanta": 3.2, "pret": 118300},
    "A40": {"suprafata": 100, "camere": 4, "vechime": 34, "distanta": 2.5, "pret": 118100},
    "A41": {"suprafata": 42, "camere": 2, "vechime": 34, "distanta": 1.8, "pret": 52800},
    "A42": {"suprafata": 63, "camere": 3, "vechime": 15, "distanta": 2.6, "pret": 80900},
    "A43": {"suprafata": 46, "camere": 1, "vechime": 14, "distanta": 4.6, "pret": 53700},
    "A44": {"suprafata": 99, "camere": 4, "vechime": 46, "distanta": 4.3, "pret": 104100},
    "A45": {"suprafata": 98, "camere": 4, "vechime": 2, "distanta": 0.4, "pret": 126300},
    "A46": {"suprafata": 40, "camere": 2, "vechime": 7, "distanta": 1.2, "pret": 53000},
    "A47": {"suprafata": 100, "camere": 4, "vechime": 29, "distanta": 5.5, "pret": 111400},
    "A48": {"suprafata": 81, "camere": 3, "vechime": 49, "distanta": 5.3, "pret": 89900},
    "A49": {"suprafata": 60, "camere": 2, "vechime": 32, "distanta": 4.7, "pret": 63900},
    "A50": {"suprafata": 45, "camere": 2, "vechime": 42, "distanta": 4.5, "pret": 45800},
    "A51": {"suprafata": 46, "camere": 2, "vechime": 19, "distanta": 1.9, "pret": 58900},
    "A52": {"suprafata": 50, "camere": 2, "vechime": 46, "distanta": 0.4, "pret": 65500},
    "A53": {"suprafata": 33, "camere": 1, "vechime": 25, "distanta": 1.6, "pret": 44200},
    "A54": {"suprafata": 38, "camere": 1, "vechime": 7, "distanta": 1.5, "pret": 54300},
    "A55": {"suprafata": 46, "camere": 2, "vechime": 11, "distanta": 1.2, "pret": 68600},
    "A56": {"suprafata": 51, "camere": 2, "vechime": 3, "distanta": 3.6, "pret": 61100},
    "A57": {"suprafata": 86, "camere": 3, "vechime": 37, "distanta": 2.0, "pret": 98500},
    "A58": {"suprafata": 44, "camere": 2, "vechime": 35, "distanta": 1.2, "pret": 54800},
    "A59": {"suprafata": 100, "camere": 4, "vechime": 28, "distanta": 1.5, "pret": 121300},
    "A60": {"suprafata": 65, "camere": 2, "vechime": 1, "distanta": 1.1, "pret": 85200},
    "A61": {"suprafata": 41, "camere": 1, "vechime": 34, "distanta": 5.7, "pret": 36100},
    "A62": {"suprafata": 79, "camere": 3, "vechime": 49, "distanta": 5.9, "pret": 82200},
    "A63": {"suprafata": 46, "camere": 2, "vechime": 47, "distanta": 4.8, "pret": 44500},
    "A64": {"suprafata": 65, "camere": 3, "vechime": 33, "distanta": 1.8, "pret": 83100},
    "A65": {"suprafata": 85, "camere": 3, "vechime": 42, "distanta": 2.4, "pret": 100100},
    "A66": {"suprafata": 43, "camere": 2, "vechime": 6, "distanta": 3.8, "pret": 54700},
    "A67": {"suprafata": 90, "camere": 4, "vechime": 33, "distanta": 4.1, "pret": 99200},
    "A68": {"suprafata": 58, "camere": 2, "vechime": 24, "distanta": 3.5, "pret": 69700},
    "A69": {"suprafata": 73, "camere": 2, "vechime": 22, "distanta": 1.3, "pret": 93800},
    "A70": {"suprafata": 40, "camere": 2, "vechime": 18, "distanta": 3.6, "pret": 51900},
    "A71": {"suprafata": 46, "camere": 1, "vechime": 19, "distanta": 1.2, "pret": 59400},
    "A72": {"suprafata": 39, "camere": 1, "vechime": 32, "distanta": 3.2, "pret": 38200},
    "A73": {"suprafata": 30, "camere": 1, "vechime": 43, "distanta": 5.1, "pret": 23000},
    "A74": {"suprafata": 60, "camere": 2, "vechime": 20, "distanta": 3.1, "pret": 71200},
    "A75": {"suprafata": 42, "camere": 2, "vechime": 42, "distanta": 1.0, "pret": 53000},
    "A76": {"suprafata": 99, "camere": 4, "vechime": 48, "distanta": 0.6, "pret": 117100},
    "A77": {"suprafata": 75, "camere": 3, "vechime": 24, "distanta": 3.3, "pret": 92200},
    "A78": {"suprafata": 87, "camere": 3, "vechime": 2, "distanta": 2.4, "pret": 102300},
    "A79": {"suprafata": 40, "camere": 2, "vechime": 1, "distanta": 1.3, "pret": 47300},
    "A80": {"suprafata": 42, "camere": 2, "vechime": 35, "distanta": 1.4, "pret": 48400},
}

# ------------------------------------------------------------
# 2. Datele de test: 20 de apartamente noi
#    Pretul real NU este folosit la invatare, doar la final, ca sa verificam estimarea.
# ------------------------------------------------------------
test = {
    "T01": {"suprafata": 32, "camere": 2, "vechime": 47, "distanta": 5.2, "pret": 26400},
    "T02": {"suprafata": 99, "camere": 4, "vechime": 43, "distanta": 4.8, "pret": 102000},
    "T03": {"suprafata": 39, "camere": 1, "vechime": 44, "distanta": 2.3, "pret": 48400},
    "T04": {"suprafata": 48, "camere": 2, "vechime": 38, "distanta": 4.6, "pret": 62800},
    "T05": {"suprafata": 84, "camere": 4, "vechime": 23, "distanta": 2.3, "pret": 95400},
    "T06": {"suprafata": 82, "camere": 4, "vechime": 42, "distanta": 1.1, "pret": 97400},
    "T07": {"suprafata": 82, "camere": 3, "vechime": 28, "distanta": 3.7, "pret": 91400},
    "T08": {"suprafata": 92, "camere": 4, "vechime": 33, "distanta": 2.1, "pret": 110200},
    "T09": {"suprafata": 67, "camere": 2, "vechime": 28, "distanta": 1.8, "pret": 79600},
    "T10": {"suprafata": 65, "camere": 3, "vechime": 30, "distanta": 0.6, "pret": 87600},
    "T11": {"suprafata": 86, "camere": 2, "vechime": 43, "distanta": 0.9, "pret": 94700},
    "T12": {"suprafata": 40, "camere": 2, "vechime": 23, "distanta": 3.7, "pret": 57600},
    "T13": {"suprafata": 68, "camere": 3, "vechime": 39, "distanta": 1.9, "pret": 83900},
    "T14": {"suprafata": 64, "camere": 3, "vechime": 12, "distanta": 1.8, "pret": 79000},
    "T15": {"suprafata": 61, "camere": 2, "vechime": 26, "distanta": 1.4, "pret": 69400},
    "T16": {"suprafata": 80, "camere": 3, "vechime": 3, "distanta": 0.8, "pret": 103900},
    "T17": {"suprafata": 90, "camere": 3, "vechime": 42, "distanta": 2.9, "pret": 95000},
    "T18": {"suprafata": 71, "camere": 3, "vechime": 24, "distanta": 4.1, "pret": 78500},
    "T19": {"suprafata": 95, "camere": 4, "vechime": 37, "distanta": 3.2, "pret": 109400},
    "T20": {"suprafata": 38, "camere": 2, "vechime": 16, "distanta": 3.2, "pret": 53700},
}

ATRIBUTE = ["suprafata", "camere", "vechime", "distanta"]


# ------------------------------------------------------------
# Metoda 1: AI bazat pe reguli
# Regula: pret = suprafata * (pretul mediu pe m2 din datele de antrenare)
# ------------------------------------------------------------
def pret_mediu_pe_m2(date):
    total_pret = 0
    total_suprafata = 0
    for cod in date:
        total_pret = total_pret + date[cod]["pret"]
        total_suprafata = total_suprafata + date[cod]["suprafata"]
    return total_pret / total_suprafata


def estimeaza_regula(apartament, pret_m2):
    return apartament["suprafata"] * pret_m2


# ------------------------------------------------------------
# Metoda 2: AI bazat pe exemple - k cei mai apropiati vecini (k-NN)
# Cautam cele mai asemanatoare k apartamente din antrenare (distanta euclidiana)
# si folosim pretul lor mediu pe m2.
# ------------------------------------------------------------
def valori_maxime(date):
    maxime = {}
    for a in ATRIBUTE:
        maxime[a] = max(date[cod][a] for cod in date)
    return maxime


def distanta_euclidiana(ap1, ap2, maxime):
    # fiecare atribut este impartit la maximul lui, ca toate sa aiba aceeasi importanta
    suma = 0
    for a in ATRIBUTE:
        diferenta = (ap1[a] - ap2[a]) / maxime[a]
        suma = suma + diferenta ** 2
    return np.sqrt(suma)


def estimeaza_knn(apartament, date, maxime, k=5):
    distante = []
    for cod in date:
        d = distanta_euclidiana(apartament, date[cod], maxime)
        distante.append((d, cod))
    distante.sort()                          # cele mai mici distante primele
    vecini = distante[:k]
    pret_m2 = 0
    for d, cod in vecini:
        pret_m2 = pret_m2 + date[cod]["pret"] / date[cod]["suprafata"]
    pret_m2 = pret_m2 / k
    return apartament["suprafata"] * pret_m2, [cod for d, cod in vecini]


# ------------------------------------------------------------
# Metoda 3: regresie liniara (metoda celor mai mici patrate)
# Modelul: pret = b0 + b1*suprafata + b2*camere + b3*vechime + b4*distanta
# Scris cu matrice: y = X * b. Cautam b care face eroarea ||X*b - y||^2 minima.
# Solutia: ecuatiile normale  (X^T X) b = X^T y
# ------------------------------------------------------------
def construieste_matrici(date):
    X = []
    y = []
    for cod in date:
        linie = [1]                          # 1 pentru termenul liber b0
        for a in ATRIBUTE:
            linie.append(date[cod][a])
        X.append(linie)
        y.append(date[cod]["pret"])
    return np.array(X, dtype=float), np.array(y, dtype=float)


def antreneaza_regresie(date):
    X, y = construieste_matrici(date)
    G = X.T @ X                              # matricea Gram (5 x 5)
    print("Matricea X are", X.shape[0], "linii si", X.shape[1], "coloane")
    print("det(X^T X) =", "%.3e" % np.linalg.det(G), "-> diferit de 0, deci sistemul are solutie unica")
    b = np.linalg.solve(G, X.T @ y)          # rezolvam (X^T X) b = X^T y
    return b


def estimeaza_regresie(apartament, b):
    pret = b[0]
    for i in range(len(ATRIBUTE)):
        pret = pret + b[i + 1] * apartament[ATRIBUTE[i]]
    return pret


# ------------------------------------------------------------
# Evaluare: cat de mult greseste fiecare metoda pe datele de test
# ------------------------------------------------------------
def eroare_medie(reale, estimate):
    erori = [abs(r - e) for r, e in zip(reale, estimate)]
    procente = [abs(r - e) / r * 100 for r, e in zip(reale, estimate)]
    return sum(erori) / len(erori), sum(procente) / len(procente)


# ------------------------------------------------------------
# Programul principal
# ------------------------------------------------------------
def main():
    print("=== ANTRENARE ===")
    print("Apartamente de antrenare:", len(antrenare), "| apartamente de test:", len(test))

    # 1) regula
    pret_m2 = pret_mediu_pe_m2(antrenare)
    print("\n1) Regula: pretul mediu pe m2 este", round(pret_m2), "euro")

    # 2) k-NN nu are nevoie de antrenare: tine minte exemplele
    maxime = valori_maxime(antrenare)
    print("2) k-NN: memoreaza cele", len(antrenare), "de exemple (k = 5 vecini)")

    # 3) regresie
    print("3) Regresie liniara:")
    b = antreneaza_regresie(antrenare)
    print("   pret = %.0f + %.0f*suprafata + %.0f*camere + (%.0f)*vechime + (%.0f)*distanta"
          % (b[0], b[1], b[2], b[3], b[4]))
    print("   Ce a invatat: fiecare m2 adauga %.0f euro, fiecare km de centru scade pretul cu %.0f euro"
          % (b[1], -b[4]))

    print("\n=== TESTARE PE CELE 20 DE APARTAMENTE NOI ===")
    print("%-4s %6s %8s %10s %10s %10s" % ("cod", "m2", "real", "regula", "k-NN", "regresie"))
    reale, est_regula, est_knn, est_regresie = [], [], [], []
    for cod in test:
        ap = test[cod]
        r1 = estimeaza_regula(ap, pret_m2)
        r2, vecini = estimeaza_knn(ap, antrenare, maxime)
        r3 = estimeaza_regresie(ap, b)
        reale.append(ap["pret"])
        est_regula.append(r1)
        est_knn.append(r2)
        est_regresie.append(r3)
        print("%-4s %6d %8d %10.0f %10.0f %10.0f" % (cod, ap["suprafata"], ap["pret"], r1, r2, r3))

    print("\n=== REZULTATE ===")
    for nume, estimate in [("Regula", est_regula), ("k-NN", est_knn), ("Regresie", est_regresie)]:
        mae, procent = eroare_medie(reale, estimate)
        print("%-9s eroare medie: %6.0f euro (%.1f%%)" % (nume, mae, procent))

    # exemplu explicat pentru primul apartament de test
    ap = test["T01"]
    pret, vecini = estimeaza_knn(ap, antrenare, maxime)
    print("\nExemplu T01:", ap)
    print("Cele mai asemanatoare apartamente din antrenare:", vecini)

    # grafic: pret real vs pret estimat
    plt.figure(figsize=(6, 5))
    plt.scatter(np.array(reale) / 1000, np.array(est_regula) / 1000, label="regula", marker="x")
    plt.scatter(np.array(reale) / 1000, np.array(est_knn) / 1000, label="k-NN", marker="s")
    plt.scatter(np.array(reale) / 1000, np.array(est_regresie) / 1000, label="regresie", marker="o")
    plt.plot([20, 120], [20, 120], "k--", linewidth=1, label="estimare perfecta")
    plt.xlabel("pret real (mii euro)")
    plt.ylabel("pret estimat (mii euro)")
    plt.title("Apartamentele de test: real vs. estimat")
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig("grafic_test.png", dpi=150)
    print("\nAm salvat graficul in grafic_test.png")


main()
