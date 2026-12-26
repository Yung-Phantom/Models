package models.ml.Model;

import java.io.Serializable;
import java.util.*;
import java.util.function.Supplier;

/**
 * Training choices beyond a solver's constructor arguments. A wrapper sets them for the duration of
 * one fit with {@link #with}; the solver reads them with {@link #current} when it is created.
 */
public final class FitOptions implements Serializable {
    private static final long serialVersionUID = 1L;
    private static final ThreadLocal<FitOptions> ACTIVE = new ThreadLocal<>();
    public static final FitOptions DEFAULTS = new FitOptions(null, false, Double.NaN);

    /** Weight per class label; classes not listed count 1. */
    private final HashMap<Integer, Double> classWeights;
    private final boolean balanced;
    /** NaN means the solver's own default. */
    private final double tolerance;

    private FitOptions(Map<Integer, Double> classWeights, boolean balanced, double tolerance) {
        this.classWeights = classWeights == null ? null : new HashMap<>(classWeights);
        this.balanced = balanced;
        this.tolerance = tolerance;
    }

    public FitOptions withClassWeights(Map<Integer, Double> weights) {
        if (weights != null && weights.values().stream().anyMatch(w -> w == null || !(w > 0) || w.isInfinite()))
            throw new IllegalArgumentException("Class weights must be positive numbers");
        return new FitOptions(weights, false, tolerance);
    }

    public FitOptions withBalancedClasses() {
        return new FitOptions(null, true, tolerance);
    }

    public FitOptions withTolerance(double value) {
        if (!(value > 0))
            throw new IllegalArgumentException("tolerance must be positive");
        return new FitOptions(classWeights, balanced, value);
    }

    public double tolerance(double fallback) {
        return Double.isNaN(tolerance) ? fallback : tolerance;
    }

    public boolean weighted() {
        return balanced || classWeights != null;
    }

    /** Weight of every class present, resolving "balanced" to n / (classes * count). */
    public Map<Integer, Double> resolve(double[] labels) {
        Map<Integer, Integer> counts = new HashMap<>();
        for (double label : labels)
            counts.merge((int) label, 1, Integer::sum);
        Map<Integer, Double> out = new HashMap<>();
        counts.forEach((label, count) -> out.put(label,
                balanced ? (double) labels.length / (counts.size() * count)
                        : classWeights == null ? 1.0 : classWeights.getOrDefault(label, 1.0)));
        return out;
    }

    public double[] rowWeights(double[] labels) {
        Map<Integer, Double> byClass = resolve(labels);
        return Arrays.stream(labels).map(label -> byClass.get((int) label)).toArray();
    }

    public static FitOptions current() {
        FitOptions options = ACTIVE.get();
        return options == null ? DEFAULTS : options;
    }

    public static <T> T with(FitOptions options, Supplier<T> fit) {
        FitOptions before = ACTIVE.get();
        ACTIVE.set(options);
        try {
            return fit.get();
        } finally {
            if (before == null)
                ACTIVE.remove();
            else
                ACTIVE.set(before);
        }
    }
}
