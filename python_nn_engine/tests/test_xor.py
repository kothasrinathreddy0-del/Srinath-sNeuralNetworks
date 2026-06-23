from nnengine import NeuralNetwork, Dense, SGD


def test_xor_training():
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

    model.train(x_train, y_train, epochs=200)

    predictions = [model.predict(x)[0] for x in x_train]
    assert predictions[0] < 0.5
    assert predictions[1] > 0.5
    assert predictions[2] > 0.5
    assert predictions[3] < 0.5
