# RAG Document Q&A

Frag deine eigenen Dokumente (PDF/TXT) und bekomm Antworten mit Quellenangabe — Projekt 2 meiner AI-Engineering-Lernreise. Ein klassisches **RAG-Pipeline** (Retrieval-Augmented Generation), bewusst ohne Framework wie LangChain gebaut, um den Mechanismus dahinter zu verstehen.

## Wie es funktioniert

1. **Ingestion** (`ingest.py`): Dateien aus `docs/` werden in überlappende Textstücke ("Chunks") zerlegt, lokal mit `sentence-transformers` in Vektoren (Embeddings) umgewandelt und in einer lokalen Chroma-Vektordatenbank gespeichert.
2. **Retrieval + Generation** (`main.py`): Deine Frage wird ebenfalls embedded, die ähnlichsten Chunks werden aus der Datenbank geholt und zusammen mit der Frage an die Anthropic API geschickt. Claude antwortet nur auf Basis dieses Kontexts und nennt die Quelle.

## Setup

```bash
git clone https://github.com/duxxxl/rag-doc-qa.git
cd rag-doc-qa
python -m venv venv
venv\Scripts\activate       # Mac/Linux: source venv/bin/activate
pip install -r requirements.txt
copy .env.example .env      # dann eigenen API-Key eintragen
```

API-Key: [console.anthropic.com/settings/keys](https://console.anthropic.com/settings/keys)

## Nutzung

1. Eigene `.txt`- oder `.pdf`-Dateien in den `docs/`-Ordner legen (optional: YouTube-Transkripte automatisch holen, siehe unten)
2. Indexieren:
```bash
python ingest.py
```
3. Fragen stellen:
```bash
python main.py
```

Beenden mit `exit` oder `quit`. Nach neuen/geänderten Dateien in `docs/` einfach `ingest.py` erneut laufen lassen.

### YouTube-Transkripte als Quelle

Einzelne Videos:
```bash
python youtube_to_docs.py https://www.youtube.com/watch?v=VIDEO_ID [weitere URLs...]
```

Ganzer Kanal (holt standardmäßig die ersten 20 Videos, mit `--limit` anpassbar):
```bash
python youtube_to_docs.py https://www.youtube.com/@kanalname --limit 10
```

Holt die Transkripte automatisch (bevorzugt Deutsch, sonst Englisch) und speichert sie als `docs/youtube_<video-id>.txt`. Fragt bei Kanälen sowohl den "Videos"- als auch den "Livestreams"-Tab ab. Danach wie gewohnt `python ingest.py` ausführen.

Zwischen den Anfragen wird standardmäßig 3 Sekunden gewartet (`--delay`), um YouTube-Rate-Limiting (`IpBlocked`/`RequestBlocked`) zu vermeiden. Bei Blockaden trotzdem: einfach etwas warten und `--delay` erhöhen.

## Was ich dabei gelernt habe

- Wie Embeddings und Vektor-Ähnlichkeitssuche funktionieren
- Chunking-Strategien (Größe, Overlap) und deren Einfluss auf Retrieval-Qualität
- Aufbau einer RAG-Pipeline ohne Framework, um die einzelnen Schritte zu verstehen
- Lokale Embeddings vs. API-Embeddings (Kosten/Offline-Fähigkeit)

## Nächste Schritte

Teil einer größeren Roadmap Richtung AI Engineering — als Nächstes folgt ein Agent mit Tool Use (Projekt 3).
