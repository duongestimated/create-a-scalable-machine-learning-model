#include <iostream>
#include <vector>
#include <random>
#include <cmath>
#include <algorithm>

using namespace std;

// Define a data point structure
struct DataPoint {
    vector<double> features;
    double label;
};

// Define a neural network layer structure
struct NeuralLayer {
    int numNeurons;
    vector<vector<double>> weights;
    vector<double> biases;
};

// Define a neural network structure
struct NeuralNetwork {
    int numLayers;
    vector<NeuralLayer> layers;
};

// Function to generate random data points
vector<DataPoint> generateData(int numDataPoints, int numFeatures) {
    vector<DataPoint> data;
    random_device rd;
    mt19937 gen(rd());
    uniform_real_distribution<double> dis(-1.0, 1.0);

    for (int i = 0; i < numDataPoints; i++) {
        DataPoint dp;
        dp.features.resize(numFeatures);
        for (int j = 0; j < numFeatures; j++) {
            dp.features[j] = dis(gen);
        }
        dp.label = dis(gen);
        data.push_back(dp);
    }

    return data;
}

// Function to create a neural network
NeuralNetwork createNeuralNetwork(int numLayers, vector<int> numNeuronsPerLayer) {
    NeuralNetwork nn;
    nn.numLayers = numLayers;

    for (int i = 0; i < numLayers; i++) {
        NeuralLayer layer;
        layer.numNeurons = numNeuronsPerLayer[i];
        layer.weights.resize(numNeuronsPerLayer[i]);
        for (int j = 0; j < numNeuronsPerLayer[i]; j++) {
            layer.weights[j].resize(i == 0 ? numNeuronsPerLayer[0] : numNeuronsPerLayer[i - 1]);
        }
        layer.biases.resize(numNeuronsPerLayer[i]);
        nn.layers.push_back(layer);
    }

    return nn;
}

// Function to train the neural network
void trainNeuralNetwork(NeuralNetwork& nn, vector<DataPoint> data) {
    for (auto& dp : data) {
        // Forward pass
        vector<vector<double>> activations;
        activations.push_back(dp.features);
        for (int i = 0; i < nn.numLayers; i++) {
            vector<double> layerActivations;
            for (int j = 0; j < nn.layers[i].numNeurons; j++) {
                double sum = 0;
                for (int k = 0; k < activations[i].size(); k++) {
                    sum += activations[i][k] * nn.layers[i].weights[j][k];
                }
                sum += nn.layers[i].biases[j];
                layerActivations.push_back(1 / (1 + exp(-sum)));
            }
            activations.push_back(layerActivations);
        }

        // Backward pass
        vector<vector<double>> errors;
        vector<double> outputErrors;
        for (int i = 0; i < nn.layers[nn.numLayers - 1].numNeurons; i++) {
            outputErrors.push_back(dp.label - activations[nn.numLayers][i]);
        }
        errors.push_back(outputErrors);
        for (int i = nn.numLayers - 2; i >= 0; i--) {
            vector<double> layerErrors;
            for (int j = 0; j < nn.layers[i].numNeurons; j++) {
                double sum = 0;
                for (int k = 0; k < errors[nn.numLayers - i - 1].size(); k++) {
                    sum += errors[nn.numLayers - i - 1][k] * nn.layers[i + 1].weights[k][j];
                }
                layerErrors.push_back(sum * activations[i + 1][j] * (1 - activations[i + 1][j]));
            }
            errors.push_back(layerErrors);
        }

        // Update weights and biases
        for (int i = 0; i < nn.numLayers; i++) {
            for (int j = 0; j < nn.layers[i].numNeurons; j++) {
                for (int k = 0; k < (i == 0 ? dp.features.size() : nn.layers[i - 1].numNeurons); k++) {
                    nn.layers[i].weights[j][k] += 0.1 * errors[nn.numLayers - i - 1][j] * activations[i][k];
                }
                nn.layers[i].biases[j] += 0.1 * errors[nn.numLayers - i - 1][j];
            }
        }
    }
}

// Function to test the neural network
double testNeuralNetwork(NeuralNetwork nn, DataPoint dp) {
    vector<double> activations = dp.features;
    for (int i = 0; i < nn.numLayers; i++) {
        vector<double> layerActivations;
        for (int j = 0; j < nn.layers[i].numNeurons; j++) {
            double sum = 0;
            for (int k = 0; k < activations.size(); k++) {
                sum += activations[k] * nn.layers[i].weights[j][k];
            }
            sum += nn.layers[i].biases[j];
            layerActivations.push_back(1 / (1 + exp(-sum)));
        }
        activations = layerActivations;
    }

    return activations[0];
}

int main() {
    // Create a neural network
    vector<int> numNeuronsPerLayer = {2, 4, 4, 1};
    NeuralNetwork nn = createNeuralNetwork(4, numNeuronsPerLayer);

    // Generate data
    int numDataPoints = 100;
    int numFeatures = 2;
    vector<DataPoint> data = generateData(numDataPoints, numFeatures);

    // Train the neural network
    trainNeuralNetwork(nn, data);

    // Test the neural network
    DataPoint testDP;
    testDP.features = {0.5, 0.5};
    double output = testNeuralNetwork(nn, testDP);
    cout << "Output: " << output << endl;

    return 0;
}