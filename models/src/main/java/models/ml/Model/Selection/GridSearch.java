package models.ml.Model.Selection;

import models.ml.Model.Model;
import models.ml.Preprocessing.Scaling.Transformer;

import java.util.*;
import java.util.function.BiConsumer;
import java.util.function.Supplier;

/**
 * Tries every combination of the listed settings, scores each by k-fold cross-validation and refits
 * the best one on all the data.
 *
 * <pre>
 * var best = GridSearch.of(KNN::new)
 *         .param("k", List.of(1, 3, 5), KNN::setK)
 *         .param("weights", List.of(KNN.Weights.values()), KNN::setWeights)
 *         .run(x, y, 5, "accuracy");
 * </pre>
 *
 * @param <M> the model being tuned
 */
public final class GridSearch<M extends Model> {

    /** One combination and how it scored. */
    public record Trial(Map<String, Object> settings, double mean, double std) {
    }

    /**
     * The winner. When a scaler was given, {@code scaler} is fitted on all the data and new rows must
     * go through it before {@code model.predict}.
     */
    public record Result<M>(M model, Map<String, Object> settings, double score, Transformer scaler,
            List<Trial> trials) {
    }

    private record Param<M>(String name, List<?> values, BiConsumer<M, Object> setter) {
    }

    private final Supplier<M> factory;
    private final List<Param<M>> params = new ArrayList<>();
    private Supplier<Transformer> scaler;

    private GridSearch(Supplier<M> factory) {
        this.factory = Objects.requireNonNull(factory, "factory");
    }

    public static <M extends Model> GridSearch<M> of(Supplier<M> factory) {
        return new GridSearch<>(factory);
    }

    /** Adds a setting to try, with the method that applies it. */
    @SuppressWarnings("unchecked")
    public <V> GridSearch<M> param(String name, List<V> values, BiConsumer<M, ? super V> setter) {
        if (values == null || values.isEmpty())
            throw new IllegalArgumentException("Give at least one value for " + name);
        params.add(new Param<>(name, List.copyOf(values), (model, value) -> setter.accept(model, (V) value)));
        return this;
    }

    /** Fits a fresh scaler on each fold's training rows only, so the held-out rows never leak in. */
    public GridSearch<M> scaleWith(Supplier<Transformer> scaler) {
        this.scaler = scaler;
        return this;
    }

    private M build(int[] choice) {
        M model = factory.get();
        for (int p = 0; p < choice.length; p++)
            params.get(p).setter().accept(model, params.get(p).values().get(choice[p]));
        return model;
    }

    public Result<M> run(double[][] x, double[] y, int folds, String metric) {
        boolean lowerIsBetter = Set.of("mse", "rmse", "mae").contains(metric);
        // Keep class shares equal across folds for classification metrics
        boolean stratified = !lowerIsBetter && !"r2".equals(metric);
        String[] metrics = { metric };

        List<Trial> trials = new ArrayList<>();
        int[] choice = new int[params.size()];
        int[] best = null;
        Trial winner = null;
        while (true) {
            int[] current = choice.clone();
            Supplier<Model> fresh = () -> build(current);
            CrossValidationResult result = scaler == null
                    ? CrossValidator.run(fresh, x, y, folds, 42, stratified, metrics)
                    : CrossValidator.run(fresh, x, y, folds, 42, stratified, metrics, scaler);
            Map<String, Object> settings = new LinkedHashMap<>();
            for (int p = 0; p < choice.length; p++)
                settings.put(params.get(p).name(), params.get(p).values().get(choice[p]));
            Trial trial = new Trial(settings, result.getMean(metric), result.getStdDev(metric));
            trials.add(trial);
            if (winner == null || (lowerIsBetter ? trial.mean() < winner.mean() : trial.mean() > winner.mean())) {
                winner = trial; // ties keep the earlier combination
                best = current;
            }

            int p = choice.length - 1;
            while (p >= 0 && ++choice[p] == params.get(p).values().size())
                choice[p--] = 0;
            if (p < 0)
                break;
        }

        M model = build(best);
        Transformer fitted = scaler == null ? null : scaler.get();
        model.fit(fitted == null ? x : fitted.fitTransform(x), y);
        return new Result<>(model, winner.settings(), winner.mean(), fitted, List.copyOf(trials));
    }
}
