import shutil
import sys

REQUIRED_PACKAGES = [
    "owlready2",
    "sklearn",
    "imblearn",
    "pgmpy",
    "pandas",
    "numpy",
    "scipy",
    "networkx",
    "matplotlib",
]


def check_environment() -> bool:
    print(f"Python attivo: {sys.version.split()[0]}")
    ok = True
    for pkg in REQUIRED_PACKAGES:
        try:
            __import__(pkg)
            print(f"  [OK] {pkg}")
        except ImportError:
            print(f"  [MANCANTE] {pkg}")
            ok = False

    java_path = shutil.which("java")
    if java_path:
        print(f"  [OK] Java rilevato ({java_path})")
    else:
        print("  [ATTENZIONE] Java non trovato: necessario per HermiT/Pellet in Owlready2.")
        ok = False
    return ok


def main():
    print("=== Verifica ambiente KBS Diagnostica Hardware ===")
    if check_environment():
        print("\nAmbiente pronto! Prossimo step: inserire i 2 CSV in data/raw/.")
    else:
        print("\nInstalla le dipendenze mancanti con: pip install -r requirements.txt")


if __name__ == "__main__":
    main()
