// Αντώνης Γαρνέλης 5198
// Παναγιώτης Παναγής 5317
// Σωτήρης Ζώτος 5227

import java.io.BufferedReader;
import java.io.File;
import java.io.FileReader;
import java.io.IOException;
import java.util.ArrayList;
import java.util.HashMap;
import java.util.List;
import java.util.Map;
import java.util.Random;

public class Mlp3 {
    static final int INPUT_NEURONS = 2;
    static final int HIDDEN_LAYER1_NEURONS = 2;
    static final int HIDDEN_LAYER2_NEURONS = 2;
    static final int HIDDEN_LAYER3_NEURONS = 2;
    static final int OUTPUT_NEURONS = 4;

    static final double LEARNING_RATE = 0.01;
    static final double THRESHOLD = 0.001;
    static final int EPOCHS = 800;

    static double[][] weights1 = new double[HIDDEN_LAYER1_NEURONS][INPUT_NEURONS];
    static double[] biases1 = new double[HIDDEN_LAYER1_NEURONS];

    static double[][] weights2 = new double[HIDDEN_LAYER2_NEURONS][HIDDEN_LAYER1_NEURONS];
    static double[] biases2 = new double[HIDDEN_LAYER2_NEURONS];

    static double[][] weights3 = new double[HIDDEN_LAYER3_NEURONS][HIDDEN_LAYER2_NEURONS];
    static double[] biases3 = new double[HIDDEN_LAYER3_NEURONS];

    static double[][] weightsOutput = new double[OUTPUT_NEURONS][HIDDEN_LAYER3_NEURONS];
    static double[] biasesOutput = new double[OUTPUT_NEURONS];

    static double[] hiddenLayer1 = new double[HIDDEN_LAYER1_NEURONS];
    static double[] hiddenLayer2 = new double[HIDDEN_LAYER2_NEURONS];
    static double[] hiddenLayer3 = new double[HIDDEN_LAYER3_NEURONS];
    static double[] outputLayer = new double[OUTPUT_NEURONS];

    public static double tanh(double x) {
        return Math.tanh(x);
    }

    public static double tanhDerivativeFromActivated(double activatedOutput) {
        return 1.0 - (activatedOutput * activatedOutput);
    }

    public static void initializeWeights() {
        Random random = new Random();

        for (int i = 0; i < HIDDEN_LAYER1_NEURONS; i++) {
            for (int j = 0; j < INPUT_NEURONS; j++) {
                weights1[i][j] = random.nextDouble() * 2 - 1;
            }
            biases1[i] = random.nextDouble() * 2 - 1;
        }

        for (int i = 0; i < HIDDEN_LAYER2_NEURONS; i++) {
            for (int j = 0; j < HIDDEN_LAYER1_NEURONS; j++) {
                weights2[i][j] = random.nextDouble() * 2 - 1;
            }
            biases2[i] = random.nextDouble() * 2 - 1;
        }

        for (int i = 0; i < HIDDEN_LAYER3_NEURONS; i++) {
            for (int j = 0; j < HIDDEN_LAYER2_NEURONS; j++) {
                weights3[i][j] = random.nextDouble() * 2 - 1;
            }
            biases3[i] = random.nextDouble() * 2 - 1;
        }

        for (int i = 0; i < OUTPUT_NEURONS; i++) {
            for (int j = 0; j < HIDDEN_LAYER3_NEURONS; j++) {
                weightsOutput[i][j] = random.nextDouble() * 2 - 1;
            }
            biasesOutput[i] = random.nextDouble() * 2 - 1;
        }
    }

    public static double[] forwardPass(double[] input) {
        for (int i = 0; i < HIDDEN_LAYER1_NEURONS; i++) {
            double sum = biases1[i];
            for (int j = 0; j < INPUT_NEURONS; j++) {
                sum += input[j] * weights1[i][j];
            }
            hiddenLayer1[i] = tanh(sum);
        }

        for (int i = 0; i < HIDDEN_LAYER2_NEURONS; i++) {
            double sum = biases2[i];
            for (int j = 0; j < HIDDEN_LAYER1_NEURONS; j++) {
                sum += hiddenLayer1[j] * weights2[i][j];
            }
            hiddenLayer2[i] = tanh(sum);
        }

        for (int i = 0; i < HIDDEN_LAYER3_NEURONS; i++) {
            double sum = biases3[i];
            for (int j = 0; j < HIDDEN_LAYER2_NEURONS; j++) {
                sum += hiddenLayer2[j] * weights3[i][j];
            }
            hiddenLayer3[i] = tanh(sum);
        }

        for (int i = 0; i < OUTPUT_NEURONS; i++) {
            double sum = biasesOutput[i];
            for (int j = 0; j < HIDDEN_LAYER3_NEURONS; j++) {
                sum += hiddenLayer3[j] * weightsOutput[i][j];
            }
            outputLayer[i] = tanh(sum);
        }

        return outputLayer.clone();
    }

    public static void train(double[][] trainingData, double[][] trainingLabels, int batchSize) {
        int numBatches = trainingData.length / batchSize;

        for (int epoch = 0; epoch < EPOCHS; epoch++) {
            double totalError = 0.0;

            for (int batch = 0; batch < numBatches; batch++) {
                int start = batch * batchSize;
                int end = start + batchSize;

                double[][] gradientsWeights1 = new double[HIDDEN_LAYER1_NEURONS][INPUT_NEURONS];
                double[] gradientsBiases1 = new double[HIDDEN_LAYER1_NEURONS];

                double[][] gradientsWeights2 = new double[HIDDEN_LAYER2_NEURONS][HIDDEN_LAYER1_NEURONS];
                double[] gradientsBiases2 = new double[HIDDEN_LAYER2_NEURONS];

                double[][] gradientsWeights3 = new double[HIDDEN_LAYER3_NEURONS][HIDDEN_LAYER2_NEURONS];
                double[] gradientsBiases3 = new double[HIDDEN_LAYER3_NEURONS];

                double[][] gradientsWeightsOutput = new double[OUTPUT_NEURONS][HIDDEN_LAYER3_NEURONS];
                double[] gradientsBiasesOutput = new double[OUTPUT_NEURONS];

                for (int i = start; i < end; i++) {
                    double[] input = trainingData[i];
                    double[] target = trainingLabels[i];

                    double[] output = forwardPass(input);

                    double[] deltaOutput = new double[OUTPUT_NEURONS];
                    for (int j = 0; j < OUTPUT_NEURONS; j++) {
                        double error = target[j] - output[j];
                        deltaOutput[j] = error * tanhDerivativeFromActivated(output[j]);
                        totalError += error * error;
                    }

                    double[] deltaHidden3 = new double[HIDDEN_LAYER3_NEURONS];
                    for (int j = 0; j < HIDDEN_LAYER3_NEURONS; j++) {
                        double error = 0.0;
                        for (int k = 0; k < OUTPUT_NEURONS; k++) {
                            error += deltaOutput[k] * weightsOutput[k][j];
                        }
                        deltaHidden3[j] = error * tanhDerivativeFromActivated(hiddenLayer3[j]);
                    }

                    double[] deltaHidden2 = new double[HIDDEN_LAYER2_NEURONS];
                    for (int j = 0; j < HIDDEN_LAYER2_NEURONS; j++) {
                        double error = 0.0;
                        for (int k = 0; k < HIDDEN_LAYER3_NEURONS; k++) {
                            error += deltaHidden3[k] * weights3[k][j];
                        }
                        deltaHidden2[j] = error * tanhDerivativeFromActivated(hiddenLayer2[j]);
                    }

                    double[] deltaHidden1 = new double[HIDDEN_LAYER1_NEURONS];
                    for (int j = 0; j < HIDDEN_LAYER1_NEURONS; j++) {
                        double error = 0.0;
                        for (int k = 0; k < HIDDEN_LAYER2_NEURONS; k++) {
                            error += deltaHidden2[k] * weights2[k][j];
                        }
                        deltaHidden1[j] = error * tanhDerivativeFromActivated(hiddenLayer1[j]);
                    }

                    for (int j = 0; j < OUTPUT_NEURONS; j++) {
                        for (int k = 0; k < HIDDEN_LAYER3_NEURONS; k++) {
                            gradientsWeightsOutput[j][k] += deltaOutput[j] * hiddenLayer3[k];
                        }
                        gradientsBiasesOutput[j] += deltaOutput[j];
                    }

                    for (int j = 0; j < HIDDEN_LAYER3_NEURONS; j++) {
                        for (int k = 0; k < HIDDEN_LAYER2_NEURONS; k++) {
                            gradientsWeights3[j][k] += deltaHidden3[j] * hiddenLayer2[k];
                        }
                        gradientsBiases3[j] += deltaHidden3[j];
                    }

                    for (int j = 0; j < HIDDEN_LAYER2_NEURONS; j++) {
                        for (int k = 0; k < HIDDEN_LAYER1_NEURONS; k++) {
                            gradientsWeights2[j][k] += deltaHidden2[j] * hiddenLayer1[k];
                        }
                        gradientsBiases2[j] += deltaHidden2[j];
                    }

                    for (int j = 0; j < HIDDEN_LAYER1_NEURONS; j++) {
                        for (int k = 0; k < INPUT_NEURONS; k++) {
                            gradientsWeights1[j][k] += deltaHidden1[j] * input[k];
                        }
                        gradientsBiases1[j] += deltaHidden1[j];
                    }
                }

                for (int j = 0; j < OUTPUT_NEURONS; j++) {
                    for (int k = 0; k < HIDDEN_LAYER3_NEURONS; k++) {
                        weightsOutput[j][k] += LEARNING_RATE * gradientsWeightsOutput[j][k] / batchSize;
                    }
                    biasesOutput[j] += LEARNING_RATE * gradientsBiasesOutput[j] / batchSize;
                }

                for (int j = 0; j < HIDDEN_LAYER3_NEURONS; j++) {
                    for (int k = 0; k < HIDDEN_LAYER2_NEURONS; k++) {
                        weights3[j][k] += LEARNING_RATE * gradientsWeights3[j][k] / batchSize;
                    }
                    biases3[j] += LEARNING_RATE * gradientsBiases3[j] / batchSize;
                }

                for (int j = 0; j < HIDDEN_LAYER2_NEURONS; j++) {
                    for (int k = 0; k < HIDDEN_LAYER1_NEURONS; k++) {
                        weights2[j][k] += LEARNING_RATE * gradientsWeights2[j][k] / batchSize;
                    }
                    biases2[j] += LEARNING_RATE * gradientsBiases2[j] / batchSize;
                }

                for (int j = 0; j < HIDDEN_LAYER1_NEURONS; j++) {
                    for (int k = 0; k < INPUT_NEURONS; k++) {
                        weights1[j][k] += LEARNING_RATE * gradientsWeights1[j][k] / batchSize;
                    }
                    biases1[j] += LEARNING_RATE * gradientsBiases1[j] / batchSize;
                }
            }

            totalError /= trainingData.length;
            if (epoch % 50 == 0 || epoch == EPOCHS - 1) {
                System.out.printf("Epoch %d | MSE Error: %.6f%n", epoch, totalError);
            }

            if (totalError < THRESHOLD) {
                System.out.printf("Σύγκλιση επιτεύχθηκε στο Epoch %d (Error: %.6f)%n", epoch, totalError);
                break;
            }
        }
    }

    public static Map<String, double[]> loadLabels() {
        Map<String, double[]> labelMapping = new HashMap<>();
        labelMapping.put("C1", new double[]{1, 0, 0, 0});
        labelMapping.put("C2", new double[]{0, 1, 0, 0});
        labelMapping.put("C3", new double[]{0, 0, 1, 0});
        labelMapping.put("C4", new double[]{0, 0, 0, 1});
        return labelMapping;
    }

    public static double[][][] loadDataset(String filename) throws IOException {
        List<double[]> inputs = new ArrayList<>();
        List<double[]> outputs = new ArrayList<>();
        Map<String, double[]> labelMapping = loadLabels();

        try (BufferedReader br = new BufferedReader(new FileReader(filename))) {
            boolean isHeader = true;
            String line;
            while ((line = br.readLine()) != null) {
                if (isHeader) {
                    isHeader = false;
                    continue;
                }
                String[] parts = line.split(",");
                double x1 = Double.parseDouble(parts[0]);
                double x2 = Double.parseDouble(parts[1]);
                String label = parts[2].trim();

                inputs.add(new double[]{x1, x2});
                outputs.add(labelMapping.get(label));
            }
        }

        double[][] inputArray = inputs.toArray(new double[0][]);
        double[][] outputArray = outputs.toArray(new double[0][]);
        return new double[][][]{inputArray, outputArray};
    }

    public static void evaluateModel(String testFile) {
        try {
            double[][][] testData = loadDataset(testFile);
            double[][] testInputs = testData[0];
            double[][] testLabels = testData[1];

            int correctPredictions = 0;

            for (int i = 0; i < testInputs.length; i++) {
                double[] output = forwardPass(testInputs[i]);

                int predictedIndex = 0;
                for (int j = 1; j < output.length; j++) {
                    if (output[j] > output[predictedIndex]) {
                        predictedIndex = j;
                    }
                }

                int trueIndex = 0;
                for (int j = 0; j < testLabels[i].length; j++) {
                    if (testLabels[i][j] == 1.0) {
                        trueIndex = j;
                        break;
                    }
                }

                if (predictedIndex == trueIndex) {
                    correctPredictions++;
                }
            }

            double accuracy = (double) correctPredictions / testInputs.length * 100.0;
            System.out.printf("Αποτελέσματα Test Set: %d / %d σωστές προβλέψεις (Accuracy: %.2f%%)%n",
                    correctPredictions, testInputs.length, accuracy);

        } catch (IOException e) {
            System.err.println("Σφάλμα κατά τη δοκιμή: " + e.getMessage());
        }
    }

    public static void main(String[] args) {
        String trainFile = "train.csv";
        String testFile = "test.csv";

        if (!new File(trainFile).exists() || !new File(testFile).exists()) {
            System.out.println("Δεν βρέθηκαν τα αρχεία δεδομένων. Γίνεται αυτόματη δημιουργία...");
            Sdt.generateDataset();
        }

        initializeWeights();
        int batchSize = 20;

        try {
            double[][][] data = loadDataset(trainFile);
            train(data[0], data[1], batchSize);
            evaluateModel(testFile);
        } catch (IOException e) {
            System.err.println("Σφάλμα ανάγνωσης δεδομένων: " + e.getMessage());
        }
    }
}