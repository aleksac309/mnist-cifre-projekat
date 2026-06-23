from tensorflow import keras

# Preuzimanje dataseta
(x_train, y_train), (x_test, y_test) = keras.datasets.mnist.load_data()

# Skaliranje pixela na 0 i 1
x_train = x_train / 255.0
x_test = x_test / 255.0

# Definicija neuralne mreze
model = keras.Sequential([
    keras.layers.Input((28, 28)),                  # Slike iz dataseta da su 28x28
    keras.layers.Flatten(),                        # Sve se prevodi u jedan niz od 28*28=784 vrijednosti
    keras.layers.Dense(128, activation="relu"),    # Jedan sloj od 128 neurona
    keras.layers.Dense(10, activation="softmax"),  # 10 output neurona (jedan za svaku cifru)
])

# Treniranje modela
model.compile(optimizer="adam",
              loss="sparse_categorical_crossentropy",
              metrics=["accuracy"])
model.fit(x_train, y_train, epochs=5, validation_split=0.1)

# Provjera preciznosti
loss, acc = model.evaluate(x_test, y_test)
print(f"\nPreciznost: {acc:.4f}")

# Cuvanje modela
model.save("mnist_model.keras")
print("Model sacuvan kao mnist_model.keras")
