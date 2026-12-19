# RIVO Smart Price AI
# Estimarea pretului corect de vanzare al unui apartament din Satu Mare
# printr-o problema de optimizare (metoda celor mai mici patrate)
#
# Disciplina: Matematici fundamentale pentru inteligenta artificiala I (ASE)
# Student: David Bianca
#
# Problema reala: agentia RIVO Imobiliare trebuie sa stabileasca pretul de listare.
# Un pret prea mare tine apartamentul luni pe piata, unul prea mic il face pe proprietar sa piarda bani.
#
# Modelul: pret = w0 + w1*suprafata + w2*camere + w3*vechime + w4*distanta
# AI-ul "invata" ponderile w din 80 de vanzari, rezolvand problema de optimizare
#       minimizeaza E(w) = ||A w - b||^2
# Concepte din curs folosite:
#   Curs 1  - matricea de date A (o linie = un apartament, o coloana = un atribut), rangul
#   Curs 6  - metoda celor mai mici patrate, ecuatiile normale A^T A w = A^T b
#   Curs 7  - functionala patratica, criteriul lui Sylvester (minimul exista si e unic)
#   Curs 9  - pseudoinversa Moore-Penrose, w = A+ b (verificare)
#   Curs 10 - factorizarea Cholesky A^T A = L L^T, rezolvarea prin substitutie
#
# Rulare: python main.py

import numpy as np
import matplotlib.pyplot as plt

# ------------------------------------------------------------
# 1. Datele de antrenare: 80 de apartamente vandute (pretul este cunoscut, in euro)
#    suprafata = m2, vechime = ani, distanta = km pana la centru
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
#    Pretul real NU este folosit la invatare, doar la final, pentru verificare.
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


def matricea_de_date(date):
    """Construieste matricea A (cu o coloana de 1 pentru w0) si vectorul b al preturilor."""
    A = []
    b = []
    for cod in date:
        linie = [1]
        for atribut in ATRIBUTE:
            linie.append(date[cod][atribut])
        A.append(linie)
        b.append(date[cod]["pret"])
    return np.array(A, dtype=float), np.array(b, dtype=float)


def criteriul_sylvester(G):
    """G e pozitiv definita daca toti minorii principali sunt > 0 (Curs 7)."""
    minori = []
    for k in range(1, len(G) + 1):
        minori.append(np.linalg.det(G[:k, :k]))
    return minori


def cholesky(G):
    """Factorizarea Cholesky G = L * L^T, cu L inferior triunghiulara (Curs 10)."""
    n = len(G)
    L = np.zeros((n, n))
    for i in range(n):
        for j in range(i + 1):
            suma = 0
            for k in range(j):
                suma = suma + L[i][k] * L[j][k]
            if i == j:
                L[i][i] = np.sqrt(G[i][i] - suma)
            else:
                L[i][j] = (G[i][j] - suma) / L[j][j]
    return L


def substitutie_inainte(L, c):
    """Rezolva L y = c (L inferior triunghiulara)."""
    n = len(c)
    y = np.zeros(n)
    for i in range(n):
        suma = 0
        for j in range(i):
            suma = suma + L[i][j] * y[j]
        y[i] = (c[i] - suma) / L[i][i]
    return y


def substitutie_inapoi(U, y):
    """Rezolva U w = y (U superior triunghiulara)."""
    n = len(y)
    w = np.zeros(n)
    for i in range(n - 1, -1, -1):
        suma = 0
        for j in range(i + 1, n):
            suma = suma + U[i][j] * w[j]
        w[i] = (y[i] - suma) / U[i][i]
    return w


def eroarea(A, b, w):
    """Functia pe care o minimizam: E(w) = ||A w - b||^2."""
    r = A @ w - b
    return r @ r


def estimeaza(apartament, w):
    pret = w[0]
    for i in range(len(ATRIBUTE)):
        pret = pret + w[i + 1] * apartament[ATRIBUTE[i]]
    return pret


def main():
    # --- Pasul 1: matricea de date ---
    A, b = matricea_de_date(antrenare)
    print("=== 1. MATRICEA DE DATE ===")
    print("A are", A.shape[0], "linii (apartamente) si", A.shape[1], "coloane")
    print("rang(A) =", np.linalg.matrix_rank(A), "-> coloanele sunt liniar independente")

    # --- Pasul 2: problema de optimizare si ecuatiile normale ---
    # E(w) = w^T (A^T A) w - 2 (A^T b)^T w + b^T b este o functionala patratica.
    # Gradientul este 2 (A^T A w - A^T b); punem gradientul = 0 => A^T A w = A^T b
    G = A.T @ A
    c = A.T @ b
    print("\n=== 2. OPTIMIZARE: min ||A w - b||^2 ===")
    print("Ecuatiile normale: (A^T A) w = A^T b, cu A^T A de", G.shape[0], "x", G.shape[1])

    # --- Pasul 3: criteriul lui Sylvester -> minimul exista si este unic ---
    minori = criteriul_sylvester(G)
    print("\n=== 3. CRITERIUL LUI SYLVESTER ===")
    for k in range(len(minori)):
        print("  minorul D%d = %.3e" % (k + 1, minori[k]))
    if all(m > 0 for m in minori):
        print("Toti minorii sunt > 0 -> A^T A este pozitiv definita -> E(w) are un minim unic")

    # --- Pasul 4: rezolvare prin Cholesky ---
    L = cholesky(G)
    y = substitutie_inainte(L, c)       # L y = A^T b
    w = substitutie_inapoi(L.T, y)      # L^T w = y
    print("\n=== 4. FACTORIZAREA CHOLESKY: A^T A = L L^T ===")
    print("Verificare ||L L^T - A^T A|| =", "%.1e" % np.linalg.norm(L @ L.T - G))
    print("Ponderile invatate:")
    print("  w0 (pret de baza)      = %8.0f euro" % w[0])
    print("  w1 (pe m2)             = %8.0f euro" % w[1])
    print("  w2 (pe camera)         = %8.0f euro" % w[2])
    print("  w3 (pe an de vechime)  = %8.0f euro" % w[3])
    print("  w4 (pe km de centru)   = %8.0f euro" % w[4])

    # --- Pasul 5: verificare cu pseudoinversa ---
    w_pinv = np.linalg.pinv(A) @ b
    print("\n=== 5. VERIFICARE CU PSEUDOINVERSA w = A+ b ===")
    print("Diferenta fata de Cholesky:", "%.1e" % np.linalg.norm(w - w_pinv))
    print("Eroarea minima E(w) = %.3e" % eroarea(A, b, w))
    print("O alta alegere, de ex. w + 1, da E =", "%.3e" % eroarea(A, b, w + 1), "(mai mare)")

    # --- Pasul 6: AI-ul aplica ce a invatat pe 20 de apartamente noi ---
    print("\n=== 6. PRETUL ESTIMAT PENTRU CELE 20 DE APARTAMENTE DE TEST ===")
    print("%-4s %5s %6s %7s %8s %10s %10s %7s" % ("cod", "m2", "camere", "vechime", "distanta",
                                                 "estimat", "real", "eroare"))
    reale = []
    estimate = []
    for cod in test:
        ap = test[cod]
        pret = estimeaza(ap, w)
        reale.append(ap["pret"])
        estimate.append(pret)
        eroare = abs(pret - ap["pret"]) / ap["pret"] * 100
        print("%-4s %5d %6d %7d %8.1f %10.0f %10d %6.1f%%" % (cod, ap["suprafata"], ap["camere"],
              ap["vechime"], ap["distanta"], pret, ap["pret"], eroare))

    mae = sum(abs(r - e) for r, e in zip(reale, estimate)) / len(reale)
    procent = sum(abs(r - e) / r for r, e in zip(reale, estimate)) / len(reale) * 100
    print("\nEroarea medie pe test: %.0f euro (%.1f%%)" % (mae, procent))

    # grafic: pret real vs pret estimat
    plt.figure(figsize=(6, 5))
    plt.scatter(np.array(reale) / 1000, np.array(estimate) / 1000, color="black")
    plt.plot([20, 120], [20, 120], "--", color="gray", label="estimare perfecta")
    plt.xlabel("pret real (mii euro)")
    plt.ylabel("pret estimat (mii euro)")
    plt.title("Apartamentele de test")
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig("grafic_test.png", dpi=150)
    print("Am salvat graficul in grafic_test.png")


main()
