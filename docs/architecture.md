
# AML Stream Monitor – Systemarchitektur

## 1. Projektziel

Der AML Stream Monitor ist ein lokal ausführbarer Prototyp zur ML-basierten Analyse synthetischer Finanztransaktionen.

Ziel ist es, einen simulierten Transaktionsstrom sequenziell zu verarbeiten, verdächtige Muster mithilfe eines trainierten Klassifikationsmodells zu bewerten und einen numerischen Risikoscore sowie eine Warnentscheidung zurückzugeben.

Die technische Umsetzung kombiniert eine Python-basierte Stream-Simulation, eine REST-API mit FastAPI und ein Machine-Learning-Modell auf Basis von scikit-learn.

## 2. Systemarchitektur und Datenfluss

```mermaid
flowchart TD
    A[Synthetische Transaktionsdaten CSV]
    B[Python Stream-Simulator]
    C[FastAPI REST-Schnittstelle]
    D[Eingabevalidierung]
    E[Merkmalsaufbereitung]
    F[Random Forest Modell V2]
    G[Risikoscore]
    H[Entscheidungsschwellenwert 0,45]
    I[JSON-Antwort]
    J[Monitoring CSV]

    A --> B
    B -->|HTTP POST /predict| C
    C --> D
    D --> E
    E --> F
    F --> G
    G --> H
    H --> I
    I --> B
    B --> J
```

Der Stream-Simulator liest synthetische Transaktionsdaten aus einer CSV-Datei und übermittelt diese nacheinander an den API-Endpunkt `POST /predict`.

Die REST-API validiert die Eingabedaten und berechnet das Verhältnis zwischen dem aktuellen und dem üblichen Transaktionsbetrag.

Das aufgerufene ML-Modell ermittelt anschließend eine Wahrscheinlichkeit für die Klasse „verdächtig“. Überschreitet der Risikoscore den festgelegten Entscheidungsschwellenwert, wird die Transaktion als verdächtig eingestuft.

Die API gibt das Ergebnis als JSON-Antwort zurück. Der Simulator protokolliert die Verarbeitungsergebnisse in einer CSV-Datei.

## 3. Eingesetzte Technologien

- Python 3.13
- pandas und NumPy
- scikit-learn
- FastAPI und Uvicorn
- requests
- joblib
- pytest
- Git und GitHub

## 4. Datengrundlage

Für die Entwicklung und Evaluation werden synthetisch erzeugte Finanztransaktionen verwendet.

Der Datensatz der Version 2 umfasst 10.000 Transaktionen mit neun Eingangsmerkmalen:

- Transaktionsbetrag
- Üblicher Transaktionsbetrag
- Verhältnis zwischen aktuellem und üblichem Betrag
- Transaktionsuhrzeit
- Kontoalter
- Länderrisiko
- Neuer Zahlungsempfänger
- Anzahl der Transaktionen innerhalb von 24 Stunden
- Anzahl schneller aufeinanderfolgender Transaktionen

Die Zielvariable `suspicious` kennzeichnet synthetisch erzeugte Verdachtsfälle.

Die Labels werden probabilistisch anhand kombinierter Risikomerkmale erzeugt. Sie stellen keine bestätigten Geldwäschefälle dar.

## 5. Machine-Learning-Modell

Verglichen wurden logistische Regression und Random Forest.

Die Daten wurden in 70 % Trainingsdaten, 15 % Validierungsdaten und 15 % Testdaten aufgeteilt.

Die Modellauswahl erfolgte anhand der Average Precision auf den Validierungsdaten.

| Modell | Average Precision |
|---|---:|
| Logistische Regression | 0,0938 |
| Random Forest | 0,0946 |

Aufgrund des geringfügig besseren Ergebnisses wurde der Random Forest als Modell V2 ausgewählt.

### 5.1 Entscheidungsschwellenwert

Die Entscheidungsschwelle wurde anhand der Validierungsdaten untersucht.

Der Schwellenwert 0,45 erzielte unter den untersuchten Varianten den höchsten F1-Score von 0,2051.

Dieser Wert wird für die Warnentscheidung der REST-API verwendet.

### 5.2 Abschließende dokumentierte Testauswertung

Die Testdaten umfassen 1.500 synthetische Transaktionen.

| Kennzahl | Ergebnis |
|---|---:|
| Average Precision | 0,1693 |
| Precision | 0,1370 |
| Recall | 0,3947 |
| F1-Score | 0,2034 |

Konfusionsmatrix bei einem Schwellenwert von 0,45:

| | Vorhergesagt unauffällig | Vorhergesagt verdächtig |
|---|---:|---:|
| Tatsächlich unauffällig | 1.235 | 189 |
| Tatsächlich verdächtig | 46 | 30 |

Die Ergebnisse zeigen eine begrenzte Erkennungsleistung und eine hohe Anzahl falsch positiver Warnungen.

Die Testdaten wurden im Entwicklungsverlauf mehrfach zu diagnostischen Vergleichszwecken ausgewertet. Sie stellen daher keine vollständig unabhängige abschließende Evaluation dar.

## 6. REST-API

Die REST-Schnittstelle wurde mit FastAPI implementiert.

Der Endpunkt `POST /predict` nimmt einzelne Transaktionen als JSON-Daten entgegen.

Die Eingabevalidierung erfolgt mithilfe von Pydantic.

Die API führt folgende Verarbeitungsschritte durch:

1. Validierung der übermittelten Transaktionsmerkmale.
2. Berechnung des Betragsverhältnisses.
3. Aufbereitung der Merkmale für das ML-Modell.
4. Berechnung des Risikoscores mittels `predict_proba()`.
5. Vergleich mit dem Entscheidungsschwellenwert von 0,45.
6. Rückgabe der Transaktions-ID, des Risikoscores und der Warnentscheidung.

Die API stellt zusätzlich eine interaktive Dokumentation unter `/docs` bereit.

## 7. Stream-Simulation und Monitoring

Der Python-Stream-Simulator übermittelt 20 synthetische Transaktionen nacheinander an die REST-API.

Die Ergebnisse werden in `results/stream_monitoring.csv` gespeichert.

Erfasst werden:

- Transaktions-ID
- Risikoscore
- Warnentscheidung
- Zeitstempel
- Antwortzeit
- Übertragungs- und Verarbeitungsfehler

Ein dokumentierter Integrationstest ergab:

- 20 verarbeitete Transaktionen
- 3 Warnungen
- 0 Übertragungsfehler
- Durchschnittliche Antwortzeit von 56,16 ms

Die Messung beschreibt ausschließlich den lokalen Testlauf.

## 8. Automatisierte Tests

Die REST-API wurde mit pytest überprüft.

Sechs automatisierte Tests wurden erfolgreich bestanden:

- Erreichbarkeit der API
- Verarbeitung gültiger Transaktionen
- Validierung ungültiger Uhrzeiten
- Zurückweisung negativer Beträge
- Validierung des Länderrisikos
- Zurückweisung fehlender Pflichtfelder

Ergebnis des letzten bestätigten Testlaufs: 6 passed.

## 9. Kritische Reflexion und Systemgrenzen

Die technische Integration des Machine-Learning-Modells in eine REST-API und die sequenzielle Verarbeitung synthetischer Transaktionen funktionieren im lokalen Testbetrieb.

Die Modellbewertung zeigt jedoch Einschränkungen hinsichtlich der Erkennungsqualität.

Insbesondere die probabilistische Labelgenerierung führt dazu, dass Transaktionen mit vergleichbaren Risikomerkmalen unterschiedliche Zielklassen erhalten können. Dadurch ist die Vorhersagbarkeit der synthetischen Labels begrenzt.

Weitere Einschränkungen:

- Ausschließlich synthetische Finanztransaktionen
- Keine Validierung anhand realer Geldwäschefälle
- Hohe Anzahl falsch positiver Warnungen
- Keine externe Datenanbindung
- Keine nachgewiesene horizontale Skalierbarkeit
- Kein dauerhafter Serverbetrieb
- CSV-basiertes Monitoring
- Keine produktive Streaming-Infrastruktur

Der AML Stream Monitor ist somit ein funktionsfähiger technischer Demonstrationsprototyp. Eine zuverlässige Erkennung realer Geldwäsche oder eine produktive Einsatzfähigkeit wird nicht nachgewiesen.
