## Project Description: ECG Arrhythmia Classification

This notebook demonstrates various deep learning models for classifying heartbeat signals into different arrhythmia categories using the MIT-BIH Arrhythmia Database from Kaggle.

### Dataset
The project utilizes the `Heartbeat` dataset from Kaggle (`shayanfazeli/heartbeat`). The dataset consists of preprocessed ECG signals, divided into training and testing sets (`mitbih_train.csv` and `mitbih_test.csv`). Each sample contains 187 signal values and a label indicating one of 5 arrhythmia classes.

### Data Preprocessing
*   The raw CSV data is loaded into Pandas DataFrames.
*   Features (`X_train`, `X_test`) and labels (`y_train`, `y_test`) are extracted and converted to `numpy` arrays, then to `torch.Tensor` objects.
*   `torch.utils.data.TensorDataset` and `torch.utils.data.DataLoader` are used to prepare the data for batch training, with a batch size of 64.
*   A sample ECG signal from the `train_loader` is plotted to visualize the data.

### Model Architectures
Four different neural network architectures are implemented and trained to classify the ECG signals:

1.  **Recurrent Neural Network (RNN)**: A simple RNN model with one hidden layer, followed by a linear classification layer.

    *   **Class**: `ECG_RNN`
    *   **Accuracy**: Achieved approximately **0.83**.

2.  **Simple Long Short-Term Memory (LSTM)**: A basic LSTM model with one layer, suitable for sequential data processing.

    *   **Class**: `ECGClassifier` (first instance)
    *   **Accuracy**: Achieved approximately **0.82**.

3.  **Complex LSTM with Convolutional Layers**: This model integrates `Conv1d` layers for feature extraction before passing the sequence to an LSTM layer, and then uses a fully connected layer for classification. It includes `Dropout` for regularization.

    *   **Class**: `ECGClassifier` (second instance)
    *   **Accuracy**: Achieved approximately **0.97**.

4.  **Convolutional Neural Network (Conv1D)**: A purely convolutional model using `Conv1d` layers, `ReLU` activations, `MaxPool1d`, and `Dropout`, followed by fully connected layers for classification. This model processes the 1D signal directly using convolutions.

    *   **Class**: `CONV1D`
    *   **Accuracy**: Achieved approximately **0.96**.

### Training and Evaluation
*   All models are trained for 20 epochs using the `Adam` optimizer and `CrossEntropyLoss`.
*   A custom `train` function handles the forward pass, backpropagation, and optimization steps, returning the training accuracy.
*   A custom `evaluate` function performs inference and collects predictions for later evaluation (though full evaluation metrics like confusion matrix or classification report are not explicitly shown in the provided notebook snippets, the framework is in place).
*   The models are run on a CUDA-enabled GPU if available, otherwise on the CPU.

### Results Summary
The `Complex LSTM with Convolutional Layers` and `CONV1D` models demonstrated superior performance, achieving accuracies around **0.97** and **0.96**, respectively, significantly outperforming the simpler RNN and LSTM implementations for this dataset.
