# Estimarea pretului apartamentelor si recomandarea pretului de listare
# Studiu de caz: agentie imobiliara din Satu Mare (RIVO Imobiliare)
#
# Disciplina: Matematici fundamentale pentru inteligenta artificiala I (ASE)
# Student: Andrei Turcu
#
# Metode: metoda celor mai mici patrate rezolvata in 3 moduri
#   1) ecuatiile normale (matricea Gram G = X^T X)
#   2) pseudoinversa Moore-Penrose calculata cu SVD (Cursul 9)
#   3) factorizarea QR + substitutie inversa (Cursul 10)
# + PCA (analiza componentelor principale) si optimizarea pretului de listare.
#
# Rulare: python main.py

import numpy as np
import matplotlib.pyplot as plt

np.random.seed(2026)

NUME_VARIABILE = ["suprafata (m2)", "camere", "etaj", "vechime (ani)",
                  "distanta centru (km)", "renovat (0/1)"]


# ------------------------------------------------------------
# 1. Datele: 100 de apartamente simulate (pe modelul anunturilor reale)
# ------------------------------------------------------------
def genereaza_date(n=100):
    suprafata = np.random.uniform(30, 110, n).round()
    camere = np.clip(np.round(suprafata / 28 + np.random.normal(0, 0.4, n)), 1, 4)
    etaj = np.random.randint(0, 11, n)
    vechime = np.random.randint(1, 61, n)                 # 2026 - anul constructiei
    distanta = np.random.uniform(0.3, 6, n).round(1)
    renovat = np.random.randint(0, 2, n)

    # pretul "real" (euro) = combinatie liniara + negociere / factori nemasurati
    pret = (15000 + 1100 * suprafata + 2500 * camere - 700 * etaj
            - 250 * vechime - 4500 * distanta + 7000 * renovat
            + np.random.normal(0, 6000, n))
    pret = np.round(pret, -2)

    date = np.column_stack([suprafata, camere, etaj, vechime, distanta, renovat])
    return date, pret


def salveaza_csv(date, pret, fisier="apartamente_satu_mare.csv"):
    with open(fisier, "w", encoding="utf-8") as f:
        f.write("suprafata,camere,etaj,vechime,distanta_centru,renovat,pret_euro\n")
        for i in range(len(pret)):
            valori = [str(int(v)) if v == int(v) else str(v) for v in date[i]]
            f.write(",".join(valori) + "," + str(int(pret[i])) + "\n")


def matrice_proiectare(date):
    """X = [1 | caracteristici]: prima coloana de 1 pentru termenul liber."""
    return np.column_stack([np.ones(len(date)), date])


# ------------------------------------------------------------
# 2. Metoda celor mai mici patrate in 3 moduri
# ------------------------------------------------------------
def ecuatii_normale(X, y):
    G = X.T @ X                      # matricea Gram
    return np.linalg.solve(G, X.T @ y), G


def pseudoinversa_svd(X, y):
    """beta = X^+ y, unde X^+ = V * Sigma^+ * U^T."""
    U, s, VT = np.linalg.svd(X, full_matrices=False)
    s_plus = np.array([1 / v if v > 1e-10 * s[0] else 0 for v in s])
    X_plus = VT.T @ np.diag(s_plus) @ U.T
    return X_plus @ y, X_plus, s


def substitutie_inversa(R, b):
    """Rezolva R x = b cand R este superior triunghiulara."""
    n = len(b)
    x = np.zeros(n)
    for i in range(n - 1, -1, -1):
        x[i] = (b[i] - R[i, i + 1:] @ x[i + 1:]) / R[i, i]
    return x


def metoda_qr(X, y):
    Q, R = np.linalg.qr(X)           # X = Q R, Q are coloane ortonormale
    return substitutie_inversa(R, Q.T @ y)


# ------------------------------------------------------------
# 3. Evaluarea modelului
# ------------------------------------------------------------
def metrici(y_real, y_prezis):
    e = y_real - y_prezis
    mae = np.mean(np.abs(e))
    rmse = np.sqrt(np.mean(e ** 2))
    r2 = 1 - np.sum(e ** 2) / np.sum((y_real - np.mean(y_real)) ** 2)
    return mae, rmse, r2


# ------------------------------------------------------------
# 4. PCA pe datele standardizate
# ------------------------------------------------------------
def pca(date):
    Z = (date - date.mean(axis=0)) / date.std(axis=0)
    U, s, VT = np.linalg.svd(Z, full_matrices=False)
    varianta = s ** 2 / np.sum(s ** 2)
    return varianta, VT


# ------------------------------------------------------------
# 5. Pretul optim de listare
#    p = pretul cerut, p_est = pretul estimat de model, r = p / p_est
#    probabilitatea de vanzare in 30 de zile: q(r) = q0 - a (r - 1)
#    daca nu se vinde, apartamentul se vinde mai tarziu la p_est, cu un cost c
#    valoarea asteptata: V(r) = q(r) * r + (1 - q(r)) * (1 - c)   (in unitati de p_est)
#    V'(r) = 0  =>  r* = 1 + q0 / (2a) - c / 2
# ------------------------------------------------------------
Q0 = 0.80     # sansa de vanzare in 30 de zile la pretul corect
A = 8.0       # fiecare 1% peste pret scade sansa cu 8 puncte procentuale
C = 0.03      # costul asteptarii (rate, utilitati, negociere): 3% din pret


def valoare_asteptata(r):
    q = np.clip(Q0 - A * (r - 1), 0, 1)
    return q * r + (1 - q) * (1 - C)


def raport_optim():
    return 1 + Q0 / (2 * A) - C / 2


# ------------------------------------------------------------
# Programul principal
# ------------------------------------------------------------
def main():
    date, pret = genereaza_date()
    salveaza_csv(date, pret)

    # 80 de apartamente pentru antrenare, 20 pentru testare
    X = matrice_proiectare(date)
    X_antr, y_antr = X[:80], pret[:80]
    X_test, y_test = X[80:], pret[80:]

    print("=== 1. Datele ===")
    print(f"{len(pret)} apartamente, pret mediu {pret.mean():,.0f} euro, "
          f"pret mediu pe m2 {np.mean(pret / date[:, 0]):,.0f} euro")

    # --- cele trei metode ---
    beta_n, G = ecuatii_normale(X_antr, y_antr)
    beta_p, X_plus, s = pseudoinversa_svd(X_antr, y_antr)
    beta_q = metoda_qr(X_antr, y_antr)

    print("\n=== 2. Metoda celor mai mici patrate ===")
    print(f"det(G) = {np.linalg.det(G):.3e}  (diferit de 0, deci G este inversabila)")
    print(f"cond(X) = {s[0] / s[-1]:,.1f}")
    print(f"cond(G) = {np.linalg.cond(G):,.1f}   (= cond(X)^2 = {(s[0] / s[-1]) ** 2:,.1f})")
    print("\nCoeficienti (euro):")
    print(f"{'variabila':<22}{'ec. normale':>14}{'pseudoinversa':>15}{'QR':>14}")
    for nume, a, b, c in zip(["termen liber"] + NUME_VARIABILE, beta_n, beta_p, beta_q):
        print(f"{nume:<22}{a:>14,.1f}{b:>15,.1f}{c:>14,.1f}")
    print(f"\ndiferenta maxima pseudoinversa - QR: {np.max(np.abs(beta_p - beta_q)):.2e}")
    print(f"diferenta maxima ec. normale - QR:   {np.max(np.abs(beta_n - beta_q)):.2e}")

    # verificarea conditiilor Penrose pentru X^+
    print("\nConditiile Penrose pentru X^+ (eroare maxima):")
    print(f"  X X+ X = X        : {np.max(np.abs(X_antr @ X_plus @ X_antr - X_antr)):.1e}")
    print(f"  X+ X X+ = X+      : {np.max(np.abs(X_plus @ X_antr @ X_plus - X_plus)):.1e}")
    print(f"  (X X+)^T = X X+   : {np.max(np.abs((X_antr @ X_plus).T - X_antr @ X_plus)):.1e}")
    print(f"  (X+ X)^T = X+ X   : {np.max(np.abs((X_plus @ X_antr).T - X_plus @ X_antr)):.1e}")

    # --- evaluare ---
    mae_a, rmse_a, r2_a = metrici(y_antr, X_antr @ beta_q)
    mae_t, rmse_t, r2_t = metrici(y_test, X_test @ beta_q)
    print("\n=== 3. Evaluare ===")
    print(f"antrenare: MAE = {mae_a:,.0f} euro, RMSE = {rmse_a:,.0f} euro, R2 = {r2_a:.3f}")
    print(f"testare:   MAE = {mae_t:,.0f} euro, RMSE = {rmse_t:,.0f} euro, R2 = {r2_t:.3f}")
    print(f"eroare medie relativa pe test: {np.mean(np.abs(y_test - X_test @ beta_q) / y_test):.1%}")

    # --- PCA ---
    varianta, VT = pca(date)
    print("\n=== 4. PCA ===")
    for k in range(len(varianta)):
        print(f"PC{k + 1}: {varianta[k]:.1%} din varianta (cumulat {np.sum(varianta[:k + 1]):.1%})")
    print("Ponderile in PC1:")
    for nume, w in zip(NUME_VARIABILE, VT[0]):
        print(f"  {nume:<22}{w:+.3f}")
    print("Ponderile in PC6 (directia cu varianta cea mai mica):")
    for nume, w in zip(NUME_VARIABILE, VT[-1]):
        print(f"  {nume:<22}{w:+.3f}")
    print(f"corelatia suprafata - camere: {np.corrcoef(date[:, 0], date[:, 1])[0, 1]:.3f}")

    # --- pretul de listare pentru un apartament nou ---
    nou = np.array([1, 62, 2, 3, 35, 1.8, 1])      # 62 m2, 2 camere, etaj 3, 35 ani, 1.8 km, renovat
    p_est = nou @ beta_q
    r_opt = raport_optim()
    print("\n=== 5. Pretul optim de listare ===")
    print("Apartament: 62 m2, 2 camere, etaj 3, vechime 35 ani, 1.8 km de centru, renovat")
    print(f"pret estimat de model: {p_est:,.0f} euro  (+/- {rmse_t:,.0f} euro)")
    print(f"r* = 1 + q0/(2a) - c/2 = {r_opt:.4f}  ->  listare cu {r_opt - 1:.1%} peste estimare")
    print(f"pret recomandat de listare: {r_opt * p_est:,.0f} euro")
    print(f"sansa de vanzare in 30 de zile: {Q0 - A * (r_opt - 1):.0%}")
    print(f"valoare asteptata: {valoare_asteptata(r_opt):.4f} * p_est "
          f"(la pretul estimat: {valoare_asteptata(1.0):.4f} * p_est)")

    # --- grafice ---
    plt.figure(figsize=(5.5, 4.5))
    plt.scatter(y_antr / 1000, X_antr @ beta_q / 1000, s=18, label="antrenare")
    plt.scatter(y_test / 1000, X_test @ beta_q / 1000, s=28, marker="s", label="testare")
    lim = [pret.min() / 1000 - 5, pret.max() / 1000 + 5]
    plt.plot(lim, lim, "k--", linewidth=1)
    plt.xlabel("pret real (mii euro)")
    plt.ylabel("pret estimat (mii euro)")
    plt.title("Pret real vs. pret estimat")
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig("grafic_predictie.png", dpi=150)

    plt.figure(figsize=(5.5, 4))
    plt.bar([f"PC{k + 1}" for k in range(len(varianta))], varianta * 100)
    plt.plot(range(len(varianta)), np.cumsum(varianta) * 100, "ro-", label="cumulat")
    plt.ylabel("% din varianta")
    plt.title("PCA: varianta explicata")
    plt.legend()
    plt.grid(alpha=0.3, axis="y")
    plt.tight_layout()
    plt.savefig("grafic_pca.png", dpi=150)

    r = np.linspace(0.95, 1.12, 300)
    plt.figure(figsize=(5.5, 4))
    plt.plot((r - 1) * 100, valoare_asteptata(r))
    plt.axvline((r_opt - 1) * 100, color="r", linestyle="--", label=f"optim: +{(r_opt - 1) * 100:.1f}%")
    plt.xlabel("pret cerut peste estimare (%)")
    plt.ylabel("valoare asteptata (x pret estimat)")
    plt.title("Alegerea pretului de listare")
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig("grafic_pret_optim.png", dpi=150)

    print("\nAm salvat apartamente_satu_mare.csv si graficele .png")


if __name__ == "__main__":
    main()
