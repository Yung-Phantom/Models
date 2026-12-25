package models.ml.Model.NeuralNetwork;

import java.util.Random;

/**
 * Recurrent network with LSTM cells: reads a sequence step by step and classifies it from the final
 * state. A row holds steps * inputsPerStep values, step after step; all sequences have equal length.
 */
public class RNN extends GradientNetwork {
    private final int inputs;
    private final int hidden;

    public RNN(int inputsPerStep) {
        this(inputsPerStep, 32, 0.01, 60, 32, 42);
    }

    public RNN(int inputsPerStep, int hidden, double learningRate, int epochs, int batchSize, long seed) {
        super(learningRate, epochs, batchSize, seed);
        if (inputsPerStep < 1 || hidden < 1)
            throw new IllegalArgumentException("inputsPerStep and hidden must be positive");
        this.inputs = inputsPerStep;
        this.hidden = hidden;
    }

    // Blocks: gate weights (4 gates x hidden rows of inputs+hidden), gate bias, output weights, output bias
    @Override
    protected void initialise(Random random) {
        if (numFeatures % inputs != 0)
            throw new IllegalArgumentException("Row length must be a multiple of " + inputs);
        int joined = inputs + hidden;
        parameters = new double[][] {
                uniform(4 * hidden * joined, joined, hidden, random),
                new double[4 * hidden],
                uniform(outputs * hidden, hidden, outputs, random),
                new double[outputs] };
        for (int h = 0; h < hidden; h++)
            parameters[1][hidden + h] = 1; // start out remembering
    }

    @Override
    protected double[] forward(double[] row, Object[] cache) {
        int steps = row.length / inputs, joined = inputs + hidden;
        double[][] z = new double[steps][joined]; // input followed by the previous output
        double[][] gates = new double[steps][4 * hidden]; // input, forget, output, candidate
        double[][] memory = new double[steps + 1][hidden];
        double[] h = new double[hidden];
        for (int t = 0; t < steps; t++) {
            System.arraycopy(row, t * inputs, z[t], 0, inputs);
            System.arraycopy(h, 0, z[t], inputs, hidden);
            for (int g = 0; g < 4 * hidden; g++) {
                double sum = parameters[1][g];
                int at = g * joined;
                for (int k = 0; k < joined; k++)
                    sum += parameters[0][at + k] * z[t][k];
                gates[t][g] = g < 3 * hidden ? 1 / (1 + Math.exp(-sum)) : Math.tanh(sum);
            }
            h = new double[hidden];
            for (int i = 0; i < hidden; i++) {
                memory[t + 1][i] = gates[t][hidden + i] * memory[t][i] + gates[t][i] * gates[t][3 * hidden + i];
                h[i] = gates[t][2 * hidden + i] * Math.tanh(memory[t + 1][i]);
            }
        }
        cache[0] = z;
        cache[1] = gates;
        cache[2] = memory;
        cache[3] = h;
        double[] out = parameters[3].clone();
        for (int o = 0; o < out.length; o++)
            for (int i = 0; i < hidden; i++)
                out[o] += parameters[2][o * hidden + i] * h[i];
        return out;
    }

    /** Backpropagation through time. */
    @Override
    protected void backward(double[] row, Object[] cache, double[] error, double[][] gradient) {
        double[][] z = (double[][]) cache[0];
        double[][] gates = (double[][]) cache[1];
        double[][] memory = (double[][]) cache[2];
        double[] last = (double[]) cache[3];
        int joined = inputs + hidden;
        double[] dh = new double[hidden];
        for (int o = 0; o < error.length; o++) {
            gradient[3][o] += error[o];
            for (int i = 0; i < hidden; i++) {
                gradient[2][o * hidden + i] += error[o] * last[i];
                dh[i] += error[o] * parameters[2][o * hidden + i];
            }
        }
        double[] dc = new double[hidden];
        for (int t = z.length - 1; t >= 0; t--) {
            double[] delta = new double[4 * hidden];
            for (int i = 0; i < hidden; i++) {
                double in = gates[t][i], forget = gates[t][hidden + i], out = gates[t][2 * hidden + i];
                double candidate = gates[t][3 * hidden + i];
                double squashed = Math.tanh(memory[t + 1][i]);
                double slope = dc[i] + dh[i] * out * (1 - squashed * squashed);
                delta[i] = slope * candidate * in * (1 - in);
                delta[hidden + i] = slope * memory[t][i] * forget * (1 - forget);
                delta[2 * hidden + i] = dh[i] * squashed * out * (1 - out);
                delta[3 * hidden + i] = slope * in * (1 - candidate * candidate);
                dc[i] = slope * forget;
            }
            double[] back = new double[hidden];
            for (int g = 0; g < 4 * hidden; g++) {
                gradient[1][g] += delta[g];
                int at = g * joined;
                for (int k = 0; k < joined; k++)
                    gradient[0][at + k] += delta[g] * z[t][k];
                for (int i = 0; i < hidden; i++)
                    back[i] += delta[g] * parameters[0][at + inputs + i];
            }
            dh = back;
        }
    }

    @Override
    protected int expectedFeatures(int saved) {
        if (saved % inputs != 0)
            throw new IllegalArgumentException("Saved network has a different input shape");
        return saved;
    }

    @Override
    public String getModelType() {
        return "RNN";
    }
}
