package models.ml.Preprocessing.Decomposition;

import models.ml.Preprocessing.Scaling.Transformer;
import models.ml.Utils.Json;

import java.util.*;

/**
 * Principal component analysis: rotates data onto the directions of greatest variance and keeps the
 * first {@code components}. Columns are centred but not scaled; scale first if their units differ.
 */
public class PCA implements Transformer {
    private final int components;
    private double[] means;
    private double[][] axes;
    private double[] variance;
    private double totalVariance;

    public PCA(int components) {
        if (components < 1)
            throw new IllegalArgumentException("components must be at least 1");
        this.components = components;
    }

    @Override
    public void fit(double[][] x) {
        if (x == null || x.length < 2 || x[0].length < components)
            throw new IllegalArgumentException("Need at least 2 rows and " + components + " columns");
        int n = x.length, d = x[0].length;
        double[] mean = new double[d];
        for (double[] row : x) {
            if (row.length != d)
                throw new IllegalArgumentException("All rows must have the same number of features");
            for (int j = 0; j < d; j++) {
                if (!Double.isFinite(row[j]))
                    throw new IllegalArgumentException("PCA needs finite values; impute NaN first");
                mean[j] += row[j] / n;
            }
        }
        double[][] covariance = new double[d][d];
        double[] centred = new double[d];
        for (double[] row : x) {
            for (int j = 0; j < d; j++)
                centred[j] = row[j] - mean[j];
            for (int a = 0; a < d; a++) {
                double v = centred[a];
                if (v == 0)
                    continue;
                for (int b = a; b < d; b++)
                    covariance[a][b] += v * centred[b];
            }
        }
        for (int a = 0; a < d; a++)
            for (int b = a; b < d; b++)
                covariance[b][a] = covariance[a][b] /= n - 1;

        double total = 0;
        for (int j = 0; j < d; j++)
            total += covariance[j][j];
        double[] values = new double[d];
        double[] off = new double[d];
        tridiagonalise(covariance, values, off);
        diagonalise(covariance, values, off); // eigenvectors end up in the columns, smallest value first

        double[][] kept = new double[components][d];
        double[] keptVariance = new double[components];
        for (int c = 0; c < components; c++) {
            int column = d - 1 - c;
            keptVariance[c] = Math.max(0, values[column]);
            int largest = 0;
            for (int j = 0; j < d; j++) {
                kept[c][j] = covariance[j][column];
                if (Math.abs(kept[c][j]) > Math.abs(kept[c][largest]))
                    largest = j;
            }
            // A direction's sign is arbitrary; fix it so results are repeatable
            if (kept[c][largest] < 0)
                for (int j = 0; j < d; j++)
                    kept[c][j] = -kept[c][j];
        }
        means = mean;
        axes = kept;
        variance = keptVariance;
        totalVariance = total;
    }

    /** Householder reduction of a symmetric matrix to tridiagonal form (the JAMA routine). */
    private static void tridiagonalise(double[][] v, double[] d, double[] e) {
        int n = d.length;
        System.arraycopy(v[n - 1], 0, d, 0, n);
        for (int i = n - 1; i > 0; i--) {
            double scale = 0, h = 0;
            for (int k = 0; k < i; k++)
                scale += Math.abs(d[k]);
            if (scale == 0) {
                e[i] = d[i - 1];
                for (int j = 0; j < i; j++) {
                    d[j] = v[i - 1][j];
                    v[i][j] = 0;
                    v[j][i] = 0;
                }
            } else {
                for (int k = 0; k < i; k++) {
                    d[k] /= scale;
                    h += d[k] * d[k];
                }
                double f = d[i - 1];
                double g = f > 0 ? -Math.sqrt(h) : Math.sqrt(h);
                e[i] = scale * g;
                h -= f * g;
                d[i - 1] = f - g;
                Arrays.fill(e, 0, i, 0);
                for (int j = 0; j < i; j++) {
                    f = d[j];
                    v[j][i] = f;
                    g = e[j] + v[j][j] * f;
                    for (int k = j + 1; k < i; k++) {
                        g += v[k][j] * d[k];
                        e[k] += v[k][j] * f;
                    }
                    e[j] = g;
                }
                f = 0;
                for (int j = 0; j < i; j++) {
                    e[j] /= h;
                    f += e[j] * d[j];
                }
                double hh = f / (h + h);
                for (int j = 0; j < i; j++)
                    e[j] -= hh * d[j];
                for (int j = 0; j < i; j++) {
                    f = d[j];
                    g = e[j];
                    for (int k = j; k < i; k++)
                        v[k][j] -= f * e[k] + g * d[k];
                    d[j] = v[i - 1][j];
                    v[i][j] = 0;
                }
            }
            d[i] = h;
        }
        for (int i = 0; i < n - 1; i++) {
            v[n - 1][i] = v[i][i];
            v[i][i] = 1;
            double h = d[i + 1];
            if (h != 0) {
                for (int k = 0; k <= i; k++)
                    d[k] = v[k][i + 1] / h;
                for (int j = 0; j <= i; j++) {
                    double g = 0;
                    for (int k = 0; k <= i; k++)
                        g += v[k][i + 1] * v[k][j];
                    for (int k = 0; k <= i; k++)
                        v[k][j] -= g * d[k];
                }
            }
            for (int k = 0; k <= i; k++)
                v[k][i + 1] = 0;
        }
        for (int j = 0; j < n; j++) {
            d[j] = v[n - 1][j];
            v[n - 1][j] = 0;
        }
        v[n - 1][n - 1] = 1;
        e[0] = 0;
    }

    /** Implicit QL iteration on the tridiagonal matrix, then sorts the pairs in ascending order. */
    private static void diagonalise(double[][] v, double[] d, double[] e) {
        int n = d.length;
        for (int i = 1; i < n; i++)
            e[i - 1] = e[i];
        e[n - 1] = 0;
        double f = 0, tst1 = 0, eps = Math.pow(2, -52);
        for (int l = 0; l < n; l++) {
            tst1 = Math.max(tst1, Math.abs(d[l]) + Math.abs(e[l]));
            int m = l;
            while (m < n - 1 && Math.abs(e[m]) > eps * tst1)
                m++;
            if (m > l) {
                int iterations = 0;
                do {
                    if (++iterations > 200)
                        throw new IllegalStateException("Eigen decomposition did not converge");
                    double g = d[l];
                    double p = (d[l + 1] - g) / (2 * e[l]);
                    double r = Math.hypot(p, 1);
                    if (p < 0)
                        r = -r;
                    d[l] = e[l] / (p + r);
                    d[l + 1] = e[l] * (p + r);
                    double dl1 = d[l + 1];
                    double h = g - d[l];
                    for (int i = l + 2; i < n; i++)
                        d[i] -= h;
                    f += h;
                    p = d[m];
                    double c = 1, c2 = 1, c3 = 1, el1 = e[l + 1], s = 0, s2 = 0;
                    for (int i = m - 1; i >= l; i--) {
                        c3 = c2;
                        c2 = c;
                        s2 = s;
                        g = c * e[i];
                        h = c * p;
                        r = Math.hypot(p, e[i]);
                        e[i + 1] = s * r;
                        s = e[i] / r;
                        c = p / r;
                        p = c * d[i] - s * g;
                        d[i + 1] = h + s * (c * g + s * d[i]);
                        for (int k = 0; k < n; k++) {
                            h = v[k][i + 1];
                            v[k][i + 1] = s * v[k][i] + c * h;
                            v[k][i] = c * v[k][i] - s * h;
                        }
                    }
                    p = -s * s2 * c3 * el1 * e[l] / dl1;
                    e[l] = s * p;
                    d[l] = c * p;
                } while (Math.abs(e[l]) > eps * tst1);
            }
            d[l] += f;
            e[l] = 0;
        }
        for (int i = 0; i < n - 1; i++) {
            int k = i;
            for (int j = i + 1; j < n; j++)
                if (d[j] < d[k])
                    k = j;
            if (k != i) {
                double swap = d[k];
                d[k] = d[i];
                d[i] = swap;
                for (double[] row : v) {
                    swap = row[i];
                    row[i] = row[k];
                    row[k] = swap;
                }
            }
        }
    }

    private void requireFitted() {
        if (axes == null)
            throw new IllegalStateException("PCA must be fitted first");
    }

    @Override
    public double[] transform(double[] row) {
        requireFitted();
        if (row == null || row.length != means.length)
            throw new IllegalArgumentException("Row must have exactly " + means.length + " features");
        double[] out = new double[components];
        for (int c = 0; c < components; c++)
            for (int j = 0; j < row.length; j++)
                out[c] += (row[j] - means[j]) * axes[c][j];
        return out;
    }

    @Override
    public double[][] transform(double[][] x) {
        return Arrays.stream(x).map(this::transform).toArray(double[][]::new);
    }

    @Override
    public double[][] fitTransform(double[][] x) {
        fit(x);
        return transform(x);
    }

    /** The closest point in the original space to these component values. */
    public double[] inverseTransform(double[] reduced) {
        requireFitted();
        if (reduced == null || reduced.length != components)
            throw new IllegalArgumentException("Row must have exactly " + components + " values");
        double[] out = means.clone();
        for (int c = 0; c < components; c++)
            for (int j = 0; j < out.length; j++)
                out[j] += reduced[c] * axes[c][j];
        return out;
    }

    public int getComponents() {
        return components;
    }

    public double[] getExplainedVariance() {
        requireFitted();
        return variance.clone();
    }

    /** Share of the total variance kept by each component. */
    public double[] getExplainedVarianceRatio() {
        return Arrays.stream(getExplainedVariance()).map(v -> totalVariance == 0 ? 0 : v / totalVariance)
                .toArray();
    }

    private static List<Double> list(double[] values) {
        return Arrays.stream(values).boxed().toList();
    }

    @Override
    public String toJson() {
        requireFitted();
        Map<String, Object> map = new LinkedHashMap<>();
        map.put("means", list(means));
        map.put("components", Arrays.stream(axes).map(PCA::list).toList());
        map.put("explainedVariance", list(variance));
        map.put("totalVariance", totalVariance);
        return Json.write(map);
    }

    private static double[] numbers(Object value) {
        if (!(value instanceof List<?> items))
            throw new IllegalArgumentException("Expected an array of numbers");
        return items.stream().mapToDouble(v -> ((Number) v).doubleValue()).toArray();
    }

    public static PCA fromJson(String json) {
        if (!(Json.parse(json) instanceof Map<?, ?> map) || !(map.get("components") instanceof List<?> rows)
                || rows.isEmpty() || !(map.get("totalVariance") instanceof Number total))
            throw new IllegalArgumentException("Not a saved PCA");
        PCA pca = new PCA(rows.size());
        pca.means = numbers(map.get("means"));
        pca.axes = rows.stream().map(PCA::numbers).toArray(double[][]::new);
        pca.variance = numbers(map.get("explainedVariance"));
        pca.totalVariance = total.doubleValue();
        for (double[] axis : pca.axes)
            if (axis.length != pca.means.length)
                throw new IllegalArgumentException("Component length does not match the means");
        return pca;
    }
}
