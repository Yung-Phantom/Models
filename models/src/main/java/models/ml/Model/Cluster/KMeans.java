package models.ml.Model.Cluster;

import models.ml.Model.DenseModel;

import java.io.Serializable;
import java.util.*;

/**
 * k-means with k-means++ starting points; the best of {@code restarts} runs is kept. Unsupervised:
 * labels are ignored and {@code predict} returns a cluster number.
 */
public class KMeans extends DenseModel {
    private final int k;
    private final int maxIterations;
    private final int restarts;
    private final long seed;
    private double[][] centers;
    private double inertia;

    public KMeans(int k) {
        this(k, 300, 10, 42);
    }

    public KMeans(int k, int maxIterations, int restarts, long seed) {
        if (k < 1 || maxIterations < 1 || restarts < 1)
            throw new IllegalArgumentException("k, maxIterations and restarts must be at least 1");
        this.k = k;
        this.maxIterations = maxIterations;
        this.restarts = restarts;
        this.seed = seed;
    }

    @Override
    protected boolean supervised() {
        return false;
    }

    @Override
    protected void train(double[][] x, double[] ignored) {
        if (x.length < k)
            throw new IllegalArgumentException("Need at least k = " + k + " rows");
        Random random = new Random(seed);
        inertia = Double.POSITIVE_INFINITY;
        for (int run = 0; run < restarts; run++) {
            double[][] current = seedCenters(x, random);
            int[] member = new int[x.length];
            Arrays.fill(member, -1);
            double total = 0;
            for (int iteration = 0; iteration < maxIterations; iteration++) {
                boolean moved = false;
                total = 0;
                double[][] sum = new double[k][numFeatures];
                int[] count = new int[k];
                for (int i = 0; i < x.length; i++) {
                    int nearest = nearest(current, x[i]);
                    total += distance(current[nearest], x[i]);
                    moved |= nearest != member[i];
                    member[i] = nearest;
                    count[nearest]++;
                    for (int j = 0; j < numFeatures; j++)
                        sum[nearest][j] += x[i][j];
                }
                if (!moved)
                    break;
                for (int c = 0; c < k; c++) {
                    if (count[c] == 0)
                        continue; // an empty cluster keeps its centre
                    for (int j = 0; j < numFeatures; j++)
                        current[c][j] = sum[c][j] / count[c];
                }
            }
            if (total < inertia) {
                inertia = total;
                centers = current;
            }
        }
    }

    /** k-means++: each new centre is drawn in proportion to its squared distance from those chosen. */
    private double[][] seedCenters(double[][] x, Random random) {
        double[][] out = new double[k][];
        out[0] = x[random.nextInt(x.length)].clone();
        double[] closest = new double[x.length];
        Arrays.fill(closest, Double.POSITIVE_INFINITY);
        for (int c = 1; c < k; c++) {
            double sum = 0;
            for (int i = 0; i < x.length; i++) {
                closest[i] = Math.min(closest[i], distance(out[c - 1], x[i]));
                sum += closest[i];
            }
            double target = random.nextDouble() * sum;
            int pick = 0;
            while (pick < x.length - 1 && (target -= closest[pick]) > 0)
                pick++;
            out[c] = x[pick].clone();
        }
        return out;
    }

    private static double distance(double[] a, double[] b) {
        double sum = 0;
        for (int j = 0; j < a.length; j++) {
            double d = a[j] - b[j];
            sum += d * d;
        }
        return sum;
    }

    private static int nearest(double[][] centers, double[] row) {
        int best = 0;
        double lowest = Double.POSITIVE_INFINITY;
        for (int c = 0; c < centers.length; c++) {
            double d = distance(centers[c], row);
            if (d < lowest) {
                lowest = d;
                best = c;
            }
        }
        return best;
    }

    @Override
    protected double predictRow(double[] row) {
        return nearest(centers, row);
    }

    @Override
    protected Map<Integer, Double> probabilitiesRow(double[] row) {
        return new HashMap<>();
    }

    /** Total squared distance of the training rows to their centres. */
    public double getInertia() {
        return inertia;
    }

    public double[][] getCenters() {
        double[][] copy = new double[centers.length][];
        for (int c = 0; c < copy.length; c++)
            copy[c] = centers[c].clone();
        return copy;
    }

    @Override
    protected Serializable state() {
        return new Object[] { centers, inertia };
    }

    @Override
    protected void restore(Object state) {
        Object[] parts = (Object[]) state;
        centers = (double[][]) parts[0];
        inertia = (Double) parts[1];
    }

    @Override
    public String getModelType() {
        return "KMeans";
    }
}
