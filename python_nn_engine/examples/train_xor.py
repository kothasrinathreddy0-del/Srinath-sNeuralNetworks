from nnengine import NeuralNetwork, Dense, SGD

if __name__ == "__main__":
    model = NeuralNetwork()
    model.add(Dense(input_size=2, output_size=2))
    model.add(Dense(input_size=2, output_size=1))
    model.compile(optimizer=SGD(learning_rate=0.5))

    x_train = [
        [0.0, 0.0],
        [0.0, 1.0],
        [1.0, 0.0],
        [1.0, 1.0],
    ]
    y_train = [[0.0], [1.0], [1.0], [0.0]]

    model.train(x_train, y_train, epochs=1000)

    print("Predictions:")
    for x in x_train:
        print(x, model.predict(x))
