package models.ml.Model.KNN;

import models.ml.Model.DenseModel;

import java.io.Serializable;
import java.util.*;

/** Predicts the (optionally distance-weighted) mean target of the k nearest training rows. Scale first. */
public class KNNRegressor extends DenseModel {
    private int k = 5;
    private KNN.Weights weights = KNN.Weights.UNIFORM;
    private double[][] rows;
    private double[] targets;

    public KNNRegressor setK(int k) {
        if (k < 1)
            throw new IllegalArgumentException("k must be at least 1");
        this.k = k;
        return this;
    }

    public KNNRegressor setWeights(KNN.Weights weights) {
        this.weights = Objects.requireNonNull(weights, "weights");
        return this;
    }

    @Override
    protected void train(double[][] x, double[] y) {
        rows = Arrays.stream(x).map(double[]::clone).toArray(double[][]::new);
        targets = y.clone();
    }

    @Override
    protected double predictRow(double[] row) {
        int size = Math.min(k, rows.length);
        double[] distance = new double[size]; // squared, closest first
        double[] value = new double[size];
        int found = 0;
        for (int i = 0; i < rows.length; i++) {
            double d = 0;
            for (int j = 0; j < row.length; j++) {
                double diff = row[j] - rows[i][j];
                d += diff * diff;
            }
            if (found == size && d >= distance[size - 1])
                continue;
            int at = found < size ? found++ : size - 1;
            while (at > 0 && d < distance[at - 1]) {
                distance[at] = distance[at - 1];
                value[at] = value[at - 1];
                at--;
            }
            distance[at] = d;
            value[at] = targets[i];
        }
        boolean weighted = weights == KNN.Weights.DISTANCE;
        boolean exact = weighted && distance[0] == 0;
        double sum = 0, total = 0;
        for (int i = 0; i < found; i++) {
            double w = !weighted ? 1 : exact ? (distance[i] == 0 ? 1 : 0) : 1 / Math.sqrt(distance[i]);
            sum += w * value[i];
            total += w;
        }
        return sum / total;
    }

    @Override
    protected Map<Integer, Double> probabilitiesRow(double[] row) {
        return new HashMap<>();
    }

    @Override
    protected Serializable state() {
        return new Object[] { rows, targets, k, weights };
    }

    @Override
    protected void restore(Object state) {
        Object[] parts = (Object[]) state;
        rows = (double[][]) parts[0];
        targets = (double[]) parts[1];
        k = (Integer) parts[2];
        weights = (KNN.Weights) parts[3];
    }

    @Override
    public String getModelType() {
        return "KNNRegressor";
    }
}
