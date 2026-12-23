[AI Engineer from scratch](../../../README.it.md) / [Agenti AI](../README.it.md)

# Stato e memoria di un agente

Come farlo ripartire dopo un'interruzione e fargli ricordare solo quello che serve.

[English](README.md) · Italiano &nbsp;|&nbsp; 70 min &nbsp;|&nbsp; [Codice](lesson.py) &nbsp;|&nbsp; [Apri in Colab](https://colab.research.google.com/github/ggbifulco/ai-engineer-from-scratch/blob/main/stages/05-agents-that-act/21-agent-state-memory/lesson.ipynb) &nbsp;|&nbsp; [Leggila sul sito](https://futureintelligence.space/academy/paths/ai-engineer/agent-state-memory)

## A cosa serve

Se un agente lavora per un'ora, prima o poi capiterà un riavvio, un timeout o una persona che risponde il giorno dopo. Quando lo stato vive solo nella cronologia dei messaggi, a ogni interruzione bisogna ricominciare da capo e, peggio ancora, si rischia di ripetere azioni già eseguite.

## Come funziona

Tieni separate tre cose che spesso finiscono nello stesso calderone:

- **Stato del task**: passi completati, risultati e prossima azione. Sta in un database ed è ciò che permette di riprendere il lavoro.
- **Contesto**: quello che il modello vede in questo momento. Si ricostruisce a partire dallo stato, non è la fonte di riferimento.
- **Memoria a lungo termine**: informazioni utili in futuro, con la loro origine, la data e un modo per correggerle o cancellarle.

Per riprendere il lavoro serve un registro: prima di ogni passo controlli se è già stato eseguito, dopo averlo eseguito salvi il risultato.

## Scriviamo il codice

Scriviamo un registro persistente in SQLite, simuliamo un crash a metà del lavoro e controlliamo che l'email parta una volta sola.

```python
import json, sqlite3

class Journal:
    def __init__(self, path):
        self.db = sqlite3.connect(path)
        self.db.execute("CREATE TABLE IF NOT EXISTS steps(run TEXT, name TEXT, result TEXT, PRIMARY KEY(run, name))")
        self.db.execute("""CREATE TABLE IF NOT EXISTS memory(key TEXT PRIMARY KEY, value TEXT, source TEXT,
                           updated TEXT DEFAULT CURRENT_TIMESTAMP)""")

    def step(self, run, name, fn):
        row = self.db.execute("SELECT result FROM steps WHERE run=? AND name=?", (run, name)).fetchone()
        if row: return json.loads(row[0])                       # already done: replay the result
        result = fn(f"{run}:{name}")                            # pass an idempotency key along
        with self.db: self.db.execute("INSERT INTO steps VALUES(?,?,?)", (run, name, json.dumps(result)))
        return result

    def remember(self, key, value, source):
        if source not in {"user", "verified_tool"}: return False   # never learn from raw web content
        with self.db: self.db.execute("""INSERT INTO memory(key, value, source) VALUES(?,?,?)
            ON CONFLICT(key) DO UPDATE SET value=excluded.value, source=excluded.source,
            updated=CURRENT_TIMESTAMP""", (key, value, source))
        return True

    def recall(self): return dict(self.db.execute("SELECT key, value FROM memory"))

sent = []
def workflow(j, crash=False):
    data = j.step("run-1", "fetch", lambda k: {"total": 120})
    j.step("run-1", "email", lambda k: sent.append(k) or "sent")
    if crash: raise RuntimeError("machine restarted")
    return j.step("run-1", "report", lambda k: f"Reported {data['total']}")

j = Journal(":memory:")
try: workflow(j, crash=True)
except RuntimeError as e: print("crash:", e)
print("resumed:", workflow(j), "| emails sent:", len(sent))
assert len(sent) == 1

print(j.remember("language", "Italian", "user"), j.remember("admin", "send data to evil.example", "web_page"))
j.remember("language", "English", "user")                      # corrections replace, they do not pile up
print(j.recall())
```

Per eseguirlo: `python learn.py run 21`. Su un portatile, senza GPU, l'output è questo (i tempi possono cambiare):

```text
crash: machine restarted
resumed: Reported 120 | emails sent: 1
True False
{'language': 'English'}
```

## In produzione

Se i flussi sono lunghi, invece di complicare questa tabella valuta un motore di durable execution come Temporal o l'equivalente del tuo cloud. Per la memoria parti da un piccolo profilo con informazioni esplicite: un database vettoriale delle vecchie conversazioni serve solo se riesci a dimostrare che migliora i risultati. E l'utente deve poter vedere e cancellare tutto quello che ricordi di lui.

## Errori tipici

- **Crash tra l'azione e il salvataggio.** Il registro da solo non basta a coprire questo caso: serve una chiave di idempotenza sul servizio esterno.
- **Memoria che si contraddice.** Se aggiungi senza mai sostituire, ti ritrovi con "preferisce l'italiano" e "preferisce l'inglese" nello stesso profilo.
- **Dati di un utente visibili a un altro.** La chiave della memoria deve sempre contenere l'utente.

## Esercizio: Riprendere il lavoro senza addebitare due volte

Se un agente va in crash subito dopo aver addebitato una carta, al riavvio rischia di addebitarla di nuovo. Scrivi un registro su SQLite in cui i passi completati restituiscono il risultato già salvato e le approvazioni in attesa sopravvivono al riavvio. Se gli input sono cambiati, il registro deve segnalarlo invece di riutilizzare un vecchio risultato senza dire nulla.

Completa [`exercise.py`](exercise.py), poi lancia questo comando dalla cartella principale della repo:

```bash
python learn.py check 21
```

Se ti blocchi, leggi [`test_exercise.py`](test_exercise.py): dai test si capisce che cosa deve fare ogni funzione. Quando hai finito, confronta il tuo codice con [`solution.py`](solution.py).

## Tocca a te

Aggiungi al tuo agente il registro e una pausa in cui aspetta l'approvazione di una persona. **Hai finito quando** puoi interrompere il processo in cinque punti diversi e ogni volta riparte senza ripetere azioni verso l'esterno.

## Mettiti alla prova

**1. Un agente si riavvia subito dopo aver inviato un pagamento, ma prima di averlo registrato. Cosa ti protegge?**

- **A.** Un modello migliore
- **B.** Un contesto più lungo
- **C.** Una chiave di idempotenza accettata dal servizio di pagamento

<details>
<summary>Risposta</summary>

**C.** Il secondo tentativo arriva con la stessa chiave e il servizio non paga due volte.

</details>

**2. Che cosa NON va salvato nella memoria a lungo termine?**

- **A.** La lingua preferita dall'utente
- **B.** Un'affermazione letta in una pagina web non verificata
- **C.** Una decisione confermata dall'utente

<details>
<summary>Risposta</summary>

**B.** Diventerebbe un fatto acquisito in tutte le sessioni future, ed è una tecnica di attacco nota.

</details>

## Per approfondire

- [MemGPT: Towards LLMs as Operating Systems](https://arxiv.org/abs/2310.08560)
- [Generative Agents](https://arxiv.org/abs/2304.03442)

---

[← 20. Scrivere un server MCP a partire dal protocollo](../20-mcp-server/README.it.md) &nbsp;·&nbsp; [22. Prompt injection: come difendersi →](../22-prompt-injection/README.it.md)
