# [Nome del Progetto — da definire]

Prototipo di Sistema Basato su Conoscenza (KBS) per la diagnostica di guasti hardware su PC e server, sviluppato per l'esame di **Ingegneria della Conoscenza** (A.D. 063507).

## Componenti del Gruppo
* Nome Cognome — Matricola: `XXXXXX` — `nome.cognome@studenti.uniba.it`
* Nome Cognome — Matricola: `YYYYYY` — `nome.cognome@studenti.uniba.it`

## Architettura del Sistema (ML+OntoBK)
1. **Base di Conoscenza Ontologica (`kb/`, `src/build_ontology.py`, `src/onto_enricher.py`)**: ontologia OWL (estensione W3C SOSA/SSN) con classi definite, proprietà transitive e regole SWRL (`Owlready2` + reasoner HermiT/Pellet) per l'estrazione di feature semantiche (`OntoBK`), vincoli causali e analisi della complessità della KB.
2. **Apprendimento Supervisionato (`src/ml_nested_cv.py`)**: confronto sperimentale `Baseline` vs `ML+OntoBK` su 2 dataset reali tramite Nested Cross-Validation (tabelle con medie e deviazioni standard).
3. **Ragionamento Probabilistico (`src/bayesian_diag.py`)**: Rete Bayesiana (`pgmpy`) su dati discretizzati con struttura guidata dall'ontologia, valutata con sensori mancanti (0%, 25%, 50%).

## Struttura della Repository
* `data/raw/` — Dataset originali (CSV reali)
* `data/enriched/` — Dataset arricchiti tramite ragionamento ontologico
* `kb/` — File dell'ontologia OWL (`hardware_onto.owl`)
* `src/` — Moduli Python del progetto
* `results/` — Tabelle riassuntive (medie ± deviazione standard)
* `docs/` — Copia della documentazione di progetto

## Requisiti e Avvio
* Python 3.10 o 3.11
* Java JDK 11+ (richiesto da `Owlready2` per il reasoner OWL)

Comandi di installazione e avvio:

    python -m venv venv
    # Windows: venv\Scripts\activate
    # Mac/Linux: source venv/bin/activate
    pip install -r requirements.txt
    python main.py
