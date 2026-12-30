
# AML Stream Monitor

ML-basierter Prototyp zur kontinuierlichen Analyse synthetischer Finanztransaktionen über eine REST-API.

## 1. Projektziel

Der AML Stream Monitor demonstriert die Verarbeitung und ML-basierte Risikobewertung synthetischer Finanztransaktionen.

Ein Python-basierter Stream-Simulator übermittelt Transaktionen nacheinander an eine FastAPI-Schnittstelle. Ein trainiertes Machine-Learning-Modell berechnet für jede Transaktion einen Risikoscore. Überschreitet dieser einen definierten Schwellenwert, wird eine Warnung ausgegeben.

Das Projekt stellt einen lokal ausführbaren Demonstrationsprototyp dar und ist keine produktionsreife Geldwäscheerkennung.

## 2. Technologien

- Python 3.13
- pandas und NumPy
- scikit-learn
- FastAPI und Uvicorn
- requests
- joblib
- pytest
- Git und GitHub

## 3. Projektstruktur

- `app/`: REST-API mit FastAPI
- `data/`: synthetische Transaktionsdatensätze
- `docs/`: Systemarchitektur und Dokumentation
- `models/`: gespeicherte ML-Modelle
- `results/`: Evaluationsergebnisse und Monitoringdaten
- `scripts/`: Datengenerierung, Modelltraining, Evaluation und Stream-Simulation
- `tests/`: automatisierte API-Tests

## 4. Machine-Learning-Modell

Verglichen wurden zwei Klassifikationsverfahren:

- Logistische Regression
- Random Forest

Die Modellauswahl erfolgte anhand der Average Precision auf den Validierungsdaten.

| Modell | Average Precision |
|---|---:|
| Logistische Regression | 0,0938 |
| Random Forest | 0,0946 |

Der Random Forest wurde aufgrund des geringfügig besseren Validierungsergebnisses ausgewählt und als Modellversion V2 gespeichert.

### Finale Modellbewertung

Die abschließende dokumentierte Auswertung erfolgte auf 1.500 synthetischen Testtransaktionen.

| Kennzahl | Ergebnis |
|---|---:|
| Average Precision | 0,1693 |
| Precision | 13,70 % |
| Recall | 39,47 % |
| F1-Score | 0,2034 |

Konfusionsmatrix:

| | Als unauffällig vorhergesagt | Als verdächtig vorhergesagt |
|---|---:|---:|
| Tatsächlich unauffällig | 1.235 | 189 |
| Tatsächlich verdächtig | 46 | 30 |

### Entscheidungsschwellenwert

Der Entscheidungsschwellenwert wurde anhand der Validierungsdaten untersucht.

Der Wert 0,45 erzielte unter den untersuchten Schwellenwerten den höchsten F1-Score von 0,2051.

Dieser Schwellenwert wird in der API verwendet.

Die Testdaten wurden im Projektverlauf mehrfach zu diagnostischen Vergleichszwecken ausgewertet. Die Ergebnisse sind deshalb nicht als vollständig unabhängige externe Validierung zu interpretieren.

## 5. REST-API

Die Anwendung verwendet FastAPI zur Bereitstellung einer REST-Schnittstelle.

Der Endpunkt `POST /predict` erwartet eine Transaktion im JSON-Format.

Die API führt folgende Schritte aus:

1. Validierung der übermittelten Eingabedaten.
2. Berechnung des Betragsverhältnisses zum üblichen Transaktionsbetrag.
3. Übergabe der Merkmale an das gespeicherte Random-Forest-Modell.
4. Berechnung eines numerischen Risikoscores.
5. Vergleich des Scores mit dem Entscheidungsschwellenwert.
6. Rückgabe einer JSON-Antwort mit Risikoscore und Warnentscheidung.

## 6. Stream-Simulation und Monitoring

Der Python-Stream-Simulator übermittelt 20 synthetische Transaktionen nacheinander an die REST-API.

Die Ergebnisse werden in `results/stream_monitoring.csv` protokolliert.

Erfasst werden unter anderem:

- Transaktions-ID
- Risikoscore
- Warnentscheidung
- Zeitstempel
- Antwortzeit
- Verarbeitungsfehler

Ein früherer dokumentierter Integrationstest ergab:

- 20 erfolgreich verarbeitete Transaktionen
- 3 Warnungen
- 0 Übertragungsfehler
- Durchschnittliche Antwortzeit: 56,16 ms

Die Antwortzeit ist ein lokaler Messwert und nicht auf andere Betriebsumgebungen übertragbar.

## 7. Automatisierte Tests

Die REST-API wurde mit pytest getestet.

Sechs automatisierte Tests wurden erfolgreich bestanden:

- Erreichbarkeit der API
- Verarbeitung gültiger Transaktionen
- Validierung ungültiger Uhrzeiten
- Zurückweisung negativer Beträge
- Validierung des Länderrisikos
- Zurückweisung fehlender Pflichtfelder

Letzter bestätigter Testlauf: 6 passed.

## 8. Kritische Reflexion und Grenzen

Die Modellbewertung zeigt eine begrenzte Erkennungsleistung.

Der synthetische Datensatz enthält nur einen geringen Anteil verdächtiger Transaktionen. Zudem werden die Labels probabilistisch anhand künstlich definierter Risikoregeln erzeugt. Dadurch überschneiden sich die Merkmalsausprägungen verdächtiger und unverdächtiger Transaktionen.

Die hohe Anzahl falsch positiver Warnungen und die begrenzte Precision zeigen, dass das Modell nicht für einen produktiven Einsatz geeignet ist.

Weitere Einschränkungen:

- Ausschließlich synthetische Finanztransaktionen
- Keine Validierung anhand realer Geldwäschefälle
- Keine externe Datenanbindung
- Keine nachgewiesene horizontale Skalierbarkeit
- Kein dauerhafter Serverbetrieb
- CSV-basiertes Monitoring
- Keine vollständige produktive Streaming-Infrastruktur

Das Projekt demonstriert somit die technische Integration eines Machine-Learning-Modells in eine lokale Streaming- und API-Architektur. Eine zuverlässige Erkennung realer Geldwäsche wird damit nicht nachgewiesen.
