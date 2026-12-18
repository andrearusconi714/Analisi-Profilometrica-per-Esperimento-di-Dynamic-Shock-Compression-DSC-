ANALISI PROFILOMETRICA VEECO DEKTAK 8 - VERSIONE 4

CONTENUTO
- analisi_profilometro_FeS2_FeS_v4.ipynb : notebook Jupyter completo
- analisi_profilometro_FeS2_FeS_v4.py : script Python autonomo

NOVITA' PRINCIPALE
Alcuni CSV possono contenere piu' profili concatenati. In questi file la coordinata
Horizontal Distance arriva al termine della scansione (ad esempio 2000 um) e poi
riparte da zero. La V4 riconosce i grandi reset della coordinata X, separa i profili
e li analizza singolarmente. Non considera il reset come inversione del verso.

Ogni profilo interno al CSV viene associato al campione e alla direzione indicati
nel nome del file. I profili della stessa direzione sono poi aggregati con la
mediana degli IDN. I grafici di controllo distinguono i profili con suffissi
_profilo1, _profilo2, ecc.

La finestra finale usata per stimare il piano del portacampione e' stata resa
adattiva (2% della lunghezza della scansione, limitata tra 20 e 100 um), per
permettere il riconoscimento del bordo anche quando si trova vicino alla fine.

ISTRUZIONI
1. Mettere il notebook e/o lo script nella cartella che contiene:
   - profilometro_1/
   - profilometro_2/
2. Installare, se necessario: numpy, pandas, matplotlib, scipy, jupyter.
3. Aprire il notebook e eseguire tutte le celle in ordine.
4. Verificare i grafici in risultati_profilometro/controllo_profili.

TEST
La V4 e' stata eseguita sui CSV di esempio A1, A1 perpendicolare, A2,
A2 perpendicolare e sui tre nuovi file D6, G1 e G3 perpendicolare.
Nei tre nuovi file sono stati riconosciuti rispettivamente 3, 2 e 2 profili;
tutti e sette i profili sono stati analizzati con successo nella prova.

NOTA
La segmentazione si basa sui grandi reset della coordinata X. Se un file contiene
piu' profili validi nello stesso CSV, la V4 li tratta come misure separate della
stessa direzione dello stesso campione. Verificare sempre i grafici generati per
confermare che ogni profilo rappresenti una traccia sperimentale effettivamente
riferibile a quel campione e orientamento.
