# Prepoznavanje brojeva

Projekat sadrzi model za prepoznavanje rucno napisanih brojeva treniran na mnist datasetu. Pored toga, postoji i tkinter interfejs u kom korisnik moze napisati neku cifru i dobiti predikciju modela kako bi ga testirao.

## Fajlovi

- `train_model.py` - trenira model
- `draw_app.py` - tkinter interfejs

## Pokretanje

1. Treniranje modela, ovo se radi samo jednom:

   ```
   python train_model.py
   ```

   MNIST dataset se preuzima sa interneta i rezultat je fajl `mnist_model.keras`.

2. Pokretanje interfejsa
   ```
   python draw_app.py
   ```
   Postoje dva dugmeta: **Prepoznaj** i **Obrisi**

## Rezultati

- Interfejs je jednostavan lak za koriscenje
- Accuracy modela je u intervalu 97-98%. Neuralna mreza je dosta jednostavna ali je bila dovoljna za ovaj tip problema.
