package models.ml;

import java.io.IOException;
import java.sql.SQLException;
import java.util.Arrays;
import java.util.Map;
import java.awt.image.BufferedImage;
import java.io.BufferedInputStream;
import java.io.ByteArrayInputStream;
import java.io.DataInputStream;
import java.io.FileNotFoundException;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Random;
import java.util.function.Supplier;
import java.util.zip.GZIPInputStream;

import javax.imageio.ImageIO;
import javax.sound.sampled.AudioFileFormat;
import javax.sound.sampled.AudioFormat;
import javax.sound.sampled.AudioInputStream;
import javax.sound.sampled.AudioSystem;
import models.ml.Preprocessing.Text.Vectorizer.TextFeatureExtractor;
import models.ml.Preprocessing.Text.WordToVec.Word2Vec;
import models.ml.Preprocessing.Audio.Windows;
import models.ml.Preprocessing.Audio.Fft;
import models.ml.Model.Selection.CrossValidationResult;
import models.ml.Preprocessing.Audio.SpectralStatsExtractor;
import models.ml.DatasetHandler.parsers.DatasetSplitter;
import models.ml.DatasetHandler.helpers.TextDataset;
import models.ml.Preprocessing.Features.CompositeFeatureExtractor;
import models.ml.DatasetHandler.parsers.CsvParser;
import models.ml.Model.Metrics;
import models.ml.DatasetHandler.helpers.LabeledDataset;
import models.ml.Preprocessing.Text.Vectorizer.BagOfWordsVectorizer;
import models.ml.Preprocessing.Features.FeatureExtractorRegistry;
import models.ml.DatasetHandler.ImageDatasetLoader;
import models.ml.Preprocessing.Text.BagOfWords.BagOfWords;
import models.ml.DatasetHandler.helpers.AudioDecoder;
import models.ml.Preprocessing.Features.FeatureExtractor;
import models.ml.Utils.Json;
import models.ml.Pipeline.PipelineIO;
import models.ml.Preprocessing.Features.ScalingFeatureExtractor;
import models.ml.Pipeline.DataMode;
import models.ml.DatasetHandler.helpers.Dataset;
import models.ml.Preprocessing.Image.ImageOps;
import models.ml.Pipeline.FeaturePipeline;
import models.ml.Preprocessing.Features.FeatureVectors;
import models.ml.DatasetHandler.AudioDatasetLoader;
import models.ml.Preprocessing.Text.Vectorizer.SparseAdapters;
import models.ml.Preprocessing.Text.Vectorizer.TextVectorizer;
import models.ml.Preprocessing.Features.ScalerRegistry;
import models.ml.DatasetHandler.parsers.JsonParser;
import models.ml.Preprocessing.Audio.MelMath;
import models.ml.DatasetHandler.parsers.SqliteLoader;
import models.ml.Preprocessing.Audio.FrameStats;
import models.ml.Preprocessing.Image.ColorHistogramExtractor;
import models.ml.Preprocessing.Text.Vectorizer.TfidfVectorizer;
import models.ml.DatasetHandler.helpers.ImageDataset;
import models.ml.Preprocessing.Audio.AudioData;
import models.ml.Preprocessing.Image.PixelFeatureExtractor;
import models.ml.DatasetHandler.helpers.ImageDecoder;
import models.ml.Utils.JsonFields;
import models.ml.Preprocessing.Audio.AudioOps;
import models.ml.Preprocessing.Labels.LabelEncoder;
import models.ml.Preprocessing.Audio.MfccExtractor;
import models.ml.Pipeline.TextPipeline;
import models.ml.Preprocessing.Scaling.FeatureLabelSplitter;
import models.ml.Preprocessing.Text.TFIDF.TFIDF;
import models.ml.Preprocessing.Audio.Framing;
import models.ml.Preprocessing.Text.NgramGenerator.NgramGenerator;
import models.ml.Model.Selection.CrossValidator;
import models.ml.Model.Selection.GridSearch;
import models.ml.Model.Tree.DecisionTree;
import models.ml.Model.Tree.GradientBoosting;
import models.ml.Preprocessing.Decomposition.PCA;
import models.ml.Model.Tree.RandomForest;
import models.ml.DatasetHandler.parsers.TextDatasetLoader;
import models.ml.Preprocessing.Text.DocToVec.Doc2Vec;
import models.ml.Preprocessing.Image.ImageData;
import models.ml.Preprocessing.Image.ChannelMode;
import models.ml.DatasetHandler.parsers.TableParser;
import models.ml.Model.Model;
import models.ml.Model.Cluster.KMeans;
import models.ml.DatasetHandler.DatasetLoader;
import models.ml.DatasetHandler.helpers.DatasetConfig;
import models.ml.DatasetHandler.helpers.DatasetSplit;

import models.ml.Model.LogisticRegression.LogisticRegression;
import models.ml.Model.LinearRegression.LinearRegression;
import models.ml.Model.NaiveBayes.NaiveBayes;
import models.ml.Model.NeuralNetwork.CNN;
import models.ml.Model.NeuralNetwork.NeuralNetwork;
import models.ml.Model.NeuralNetwork.RNN;
import models.ml.Model.KNN.KNN;
import models.ml.Model.KNN.KNNRegressor;
import models.ml.Model.SVM.SVR;
import models.ml.Model.SVM.SVM;

import models.ml.Preprocessing.Scaling.StandardScaler;
import models.ml.Preprocessing.Scaling.ZScoreScaler;
import models.ml.Preprocessing.Scaling.MinMaxScaler;
import models.ml.Preprocessing.Scaling.MaxAbsScaler;
import models.ml.Preprocessing.Scaling.SimpleImputer;
import models.ml.Preprocessing.Scaling.Transformer;

/**
 * Demonstration application and smoke check for the Models ML library.
 * <p>
 * This class showcases the capabilities of the library by running various
 * classification and regression models on sample datasets, demonstrating
 * preprocessing pipelines, and illustrating model persistence.
 * </p>
 * <p>
 * The demo uses two datasets:
 * <ul>
 * <li>SVMtrain.csv - Classification dataset (Titanic survival)</li>
 * <li>winequality-red.csv - Regression dataset (wine quality prediction)</li>
 * </ul>
 * </p>
 * <p>
 * Run with: {@code cd models && mvn exec:java -Dexec.mainClass=models.ml.App}
 * </p>
 *
 * @author Justice
 * @version 1.0
 */
public class App {

        private static final String DATASET_PATH = "Datasets/SVMtrain.csv";

        private static final String WINE_PATH = "Datasets/winequality-red.csv";

        private static final String FASHION_PATH = "Datasets/Fashion-MNIST/";

        private static final String TRAIN_IMAGES_FILE = "train-images-idx3-ubyte";
        private static final String TRAIN_LABELS_FILE = "train-labels-idx1-ubyte";
        private static final String TEST_IMAGES_FILE = "t10k-images-idx3-ubyte";
        private static final String TEST_LABELS_FILE = "t10k-labels-idx1-ubyte";
        private static final String FASHION_MODEL_FILE = "fashion-cnn.model";
        private static final int IDX_IMAGE_MAGIC = 2051;
        private static final int IDX_LABEL_MAGIC = 2049;

        private static final String[] CLASSIFICATION_METRICS = {
                        "accuracy", "precision", "recall"
        };

        private static final String[] REGRESSION_METRICS = {
                        "mse", "rmse", "mae", "r2"
        };

        /**
         * Main entry point demonstrating the ML library.
         * <p>
         * Executes the following experiments:
         * </p>
         * <ul>
         * <li>Classification models on SVMtrain.csv: Naive Bayes, KNN, SVM, Logistic
         * Regression (binary & multinomial)</li>
         * <li>Preprocessing experiments with ZScore, MinMax, and MaxAbs scalers</li>
         * <li>Regression models on winequality-red.csv: Linear Regression (normal
         * equation & gradient descent)</li>
         * <li>Model save/load verification</li>
         * </ul>
         *
         * @param args command-line arguments (unused)
         * @throws IOException  if dataset files cannot be read
         * @throws SQLException if SQLite database access fails
         */
        public static void main(String[] args) throws Exception {
                checkAllClasses();

                if (Files.exists(Path.of(DATASET_PATH)) && Files.exists(Path.of(WINE_PATH))) {
                        check("dataset demo", App::runDatasetDemo);
                } else {
                        System.out.println("SKIP  dataset demo: " + DATASET_PATH + " or " + WINE_PATH + " not found");
                }

                if (Files.isDirectory(Path.of(FASHION_PATH))) {
                        check("Fashion-MNIST CNN", () -> NNmain(args));
                } else {
                        System.out.println("SKIP  Fashion-MNIST CNN: " + FASHION_PATH + " not found");
                }

                System.out.println("\n" + passed + " passed, " + failed + " failed");
                if (failed > 0) {
                        System.exit(1);
                }
        }

        private static void runDatasetDemo() throws IOException, SQLException {

                // ==========================================
                // LOAD CLASSIFICATION DATASET
                // ==========================================

                DatasetLoader dl = new DatasetLoader(
                                DATASET_PATH,
                                DatasetConfig.HAS_ID_WITH_HEADER,
                                "Survived");

                // ==========================================
                // NAIVE BAYES
                // ==========================================

                System.out.println("\n========== NAIVE BAYES ==========");

                NaiveBayes nb = new NaiveBayes();

                nb.fit(dl, 80, "t");

                printClassificationResults(
                                nb.evaluate(CLASSIFICATION_METRICS));

                printPredictions(nb.predictLabels());

                // ==========================================
                // KNN
                // ==========================================

                System.out.println("\n========== KNN ==========");

                KNN knn = new KNN();

                knn.fit(dl, 80, "t");

                printClassificationResults(
                                knn.evaluate(CLASSIFICATION_METRICS));

                printPredictions(knn.predictLabels());

                // ==========================================
                // SVM
                // ==========================================

                System.out.println("\n========== TUNED SVM ==========");

                SVM svm = new SVM();

                svm.kernel = "rbf";
                svm.C = 20.0;
                svm.learningRate = 0.001;
                svm.epochs = 5000;
                svm.gamma = 0.01;
                svm.degree = 3;
                svm.coef0 = 1.0;
                svm.method = "svc";

                svm.fit(dl, 80, "t");

                printClassificationResults(
                                svm.evaluate(CLASSIFICATION_METRICS));

                printPredictions(svm.predictLabels());

                // ==========================================
                // BINARY LOGISTIC REGRESSION
                // ==========================================

                System.out.println(
                                "\n========== BINARY LOGISTIC REGRESSION ==========");

                LogisticRegression lr = new LogisticRegression();

                lr.method = "binary";
                lr.learningRate = 0.0005;
                lr.epochs = 5000;

                lr.fit(dl, 80, "t");
                lr.refresh();

                printClassificationResults(
                                lr.evaluate(CLASSIFICATION_METRICS));

                printPredictions(lr.predictLabels());

                System.out.println("\nLogistic Regression Probabilities:");

                var probabilities = lr.predictProbabilities();

                for (int i = 0; i < Math.min(3, probabilities.size()); i++) {
                        System.out.println(
                                        "Sample " + i + ": " + probabilities.get(i));
                }

                // Save and load
                System.out.println("\nBinary Logistic Regression Save/Load:");

                lr.save("lr_model.ser");

                LogisticRegression lrLoaded = new LogisticRegression();
                lrLoaded.load("lr_model.ser");

                printClassificationResults(
                                lrLoaded.evaluate(CLASSIFICATION_METRICS));

                // ==========================================
                // MULTINOMIAL LOGISTIC REGRESSION
                // ==========================================

                System.out.println(
                                "\n========== MULTINOMIAL LOGISTIC REGRESSION ==========");

                LogisticRegression lrMulti = new LogisticRegression();

                lrMulti.method = "multinomial";
                lrMulti.learningRate = 0.0005;
                lrMulti.epochs = 5000;

                lrMulti.fit(dl, 80, "t");
                lrMulti.refresh();

                printClassificationResults(
                                lrMulti.evaluate(CLASSIFICATION_METRICS));

                printPredictions(lrMulti.predictLabels());

                // ==========================================
                // CLASSIFICATION PREPROCESSING EXPERIMENTS
                // ==========================================

                System.out.println(
                                "\n========== CLASSIFICATION PREPROCESSING ==========");

                DatasetSplit classificationSplit = dl.split(80, "t");

                runPreprocessingExperiment(
                                "CLASSIFICATION - Z SCORE",
                                classificationSplit,
                                new ZScoreScaler());

                runPreprocessingExperiment(
                                "CLASSIFICATION - MIN MAX",
                                classificationSplit,
                                new MinMaxScaler());

                runPreprocessingExperiment(
                                "CLASSIFICATION - MAX ABS",
                                classificationSplit,
                                new MaxAbsScaler());

                // ==========================================
                // LOAD WINE DATASET
                // ==========================================

                DatasetLoader wineLoader = new DatasetLoader(
                                WINE_PATH,
                                DatasetConfig.NO_ID_WITH_HEADER,
                                "quality",
                                null,
                                true); // numeric target: without this, quality scores are renumbered as categories

                // ==========================================
                // LINEAR REGRESSION - NORMAL
                // ==========================================

                System.out.println(
                                "\n========== LINEAR REGRESSION (NORMAL) ==========");

                LinearRegression linReg = new LinearRegression();

                linReg.method = "normal";

                linReg.fit(wineLoader, 80, "t");
                linReg.refresh();

                printRegressionResults(
                                linReg.evaluate(REGRESSION_METRICS));

                printPredictions(linReg.predictLabels());

                System.out.println("\nLinear Regression Save/Load:");

                linReg.save("linreg_model.ser");

                LinearRegression linRegLoaded = new LinearRegression();
                linRegLoaded.load("linreg_model.ser");

                printRegressionResults(
                                linRegLoaded.evaluate(REGRESSION_METRICS));

                // ==========================================
                // LINEAR REGRESSION - GRADIENT DESCENT
                // ==========================================

                System.out.println(
                                "\n========== LINEAR REGRESSION (GRADIENT DESCENT) ==========");

                LinearRegression linRegGD = new LinearRegression();

                linRegGD.method = "gd";
                linRegGD.learningRate = 0.0001;
                linRegGD.epochs = 10000;

                linRegGD.fit(wineLoader, 80, "t");
                linRegGD.refresh();

                printRegressionResults(
                                linRegGD.evaluate(REGRESSION_METRICS));

                printPredictions(linRegGD.predictLabels());

                System.out.println("\nGradient Descent Save/Load:");

                linRegGD.save("linreg_gd_model.ser");

                LinearRegression linRegGDLoaded = new LinearRegression();
                linRegGDLoaded.load("linreg_gd_model.ser");

                printRegressionResults(
                                linRegGDLoaded.evaluate(REGRESSION_METRICS));

                // ==========================================
                // REGRESSION PREPROCESSING EXPERIMENTS
                // ==========================================

                System.out.println(
                                "\n========== WINE PREPROCESSING ==========");

                DatasetSplit wineSplit = wineLoader.split(80, "t");

                runPreprocessingExperiment(
                                "WINE - Z SCORE",
                                wineSplit,
                                new ZScoreScaler());

                runPreprocessingExperiment(
                                "WINE - MIN MAX",
                                wineSplit,
                                new MinMaxScaler());

                runPreprocessingExperiment(
                                "WINE - MAX ABS",
                                wineSplit,
                                new MaxAbsScaler());

                // ==========================================
                // COMPLETED
                // ==========================================

                System.out.println(
                                "\n========== ALL EXPERIMENTS COMPLETED ==========");
        }

        // ==========================================
        // PREPROCESSING EXPERIMENT
        // ==========================================

        /**
         * Runs a preprocessing experiment with the given scaler.
         * <p>
         * Extracts features and labels from the split, imputes missing values
         * using the mean strategy, applies the scaler, and prints statistics.
         * </p>
         *
         * @param name   descriptive name for the experiment
         * @param split  train/test split containing features and labels
         * @param scaler the transformer to apply (ZScore, MinMax, MaxAbs, etc.)
         */
        private static void runPreprocessingExperiment(
                        String name,
                        DatasetSplit split,
                        Transformer scaler) {

                System.out.println("\n--- " + name + " ---");

                StandardScaler extractor = new StandardScaler();

                // Extract features
                double[][] trainFeatures = extractor.extractFeatures(split.train);

                double[][] testFeatures = extractor.extractFeatures(split.test);

                // Extract labels without scaling
                double[] trainLabels = extractor.extractLabelsRegression(split.train);

                double[] testLabels = extractor.extractLabelsRegression(split.test);

                // Impute missing values using training statistics
                SimpleImputer imputer = new SimpleImputer(
                                SimpleImputer.Strategy.MEAN);

                double[][] imputedTrain = imputer.fitTransform(trainFeatures);

                double[][] imputedTest = imputer.transform(testFeatures);

                // Fit scaler using training data only
                scaler.fit(imputedTrain);

                double[][] scaledTrain = scaler.transform(imputedTrain);

                double[][] scaledTest = scaler.transform(imputedTest);

                // Report results
                System.out.println(
                                "Training samples: " + scaledTrain.length);

                System.out.println(
                                "Testing samples: " + scaledTest.length);

                System.out.println(
                                "Number of features: " + scaledTrain[0].length);

                System.out.println(
                                "Training labels: " + trainLabels.length);

                System.out.println(
                                "Testing labels: " + testLabels.length);

                System.out.println(
                                "First scaled training sample: " +
                                                Arrays.toString(scaledTrain[0]));

                System.out.println(
                                "First scaled testing sample: " +
                                                Arrays.toString(scaledTest[0]));

                System.out.println(
                                "Scaler configuration: " + scaler.toJson());

                System.out.println(
                                "Imputer configuration: " + imputer.toJson());
        }

        /**
         * Prints classification evaluation metrics.
         *
         * @param results map of metric names to values (accuracy, precision, recall,
         *                etc.)
         */
        private static void printClassificationResults(
                        Map<String, Double> results) {

                results.forEach(
                                (metric, value) -> System.out.println(metric + ": " + value));
        }

        /**
         * Prints regression evaluation metrics.
         *
         * @param results map of metric names to values (mse, rmse, mae, r2, etc.)
         */
        private static void printRegressionResults(
                        Map<String, Double> results) {

                results.forEach(
                                (metric, value) -> System.out.println(metric + ": " + value));
        }

        /**
         * Prints the first 5 predictions (or fewer if less available).
         *
         * @param predictions array of predicted values
         */
        private static void printPredictions(double[] predictions) {

                System.out.println(
                                "Predictions: " +
                                                Arrays.toString(
                                                                Arrays.copyOfRange(
                                                                                predictions,
                                                                                0,
                                                                                Math.min(5, predictions.length))));
        }

        // ==========================================
        // SMOKE CHECKS: every class, on small generated data
        // ==========================================

        private static int passed = 0;
        private static int failed = 0;

        private interface Check {
                void run() throws Exception;
        }

        private static void check(String name, Check body) {
                try {
                        body.run();
                        passed++;
                        System.out.println("PASS  " + name);
                } catch (Throwable e) {
                        failed++;
                        System.out.println("FAIL  " + name + ": " + e);
                }
        }

        private static void expect(boolean condition, String what) {
                if (!condition) {
                        throw new AssertionError(what);
                }
        }

        private static boolean close(double a, double b) {
                return Math.abs(a - b) < 1e-6;
        }

        /** Three well separated classes, four rows each. */
        private static final double[][] X = {
                        { 0, 0 }, { 0, 1 }, { 1, 0 }, { 1, 1 },
                        { 8, 0 }, { 8, 1 }, { 9, 0 }, { 9, 1 },
                        { 0, 8 }, { 0, 9 }, { 1, 8 }, { 1, 9 } };
        private static final double[] Y = { 0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2 };

        private static final List<String> TEXTS = List.of(
                        "hello there friend", "hello my friend", "hello again there",
                        "goodbye see you", "goodbye for now", "see you later goodbye",
                        "what is the weather", "weather forecast today", "is the weather nice");
        private static final List<String> LABELS = List.of(
                        "greet", "greet", "greet", "bye", "bye", "bye", "weather", "weather", "weather");

        private static void checkAllClasses() throws Exception {
                Path dir = Files.createTempDirectory("ml-check");
                checkModels(dir);
                checkTreesAndClusters(dir);
                checkBoostingAndPca(dir);
                checkModelOptions(dir);
                checkScalingAndFeatures();
                checkText();
                checkImageAndAudio(dir);
                checkDatasets(dir);
                checkPipelines(dir);
        }

        private static void checkModels(Path dir) {
                Map<String, Supplier<Model>> models = new LinkedHashMap<>();
                models.put("KNN", () -> new KNN());
                models.put("NaiveBayes", () -> new NaiveBayes());
                models.put("SVM", () -> new SVM());
                models.put("LogisticRegression", () -> new LogisticRegression());

                models.forEach((name, factory) -> check(name + " fit, accuracy, save/load", () -> {
                        Model model = factory.get();
                        model.fit(X, Y, X, Y);
                        double accuracy = model.evaluate(new String[] { "accuracy" }).get("accuracy");
                        expect(accuracy > 0.9, "accuracy " + accuracy);
                        String file = dir.resolve(name + ".model").toString();
                        model.save(file);
                        Model loaded = factory.get();
                        loaded.load(file);
                        expect(Arrays.equals(model.predictLabels(), loaded.predictLabels()), "reload differs");
                }));

                check("kernel SVM", () -> {
                        SVM svm = new SVM(X, Y, "svc", "rbf", 1.0, 0.01, 100, 0.1, 3, 0);
                        double accuracy = svm.evaluate(X, Y, new String[] { "accuracy" }).get("accuracy");
                        expect(accuracy > 0.9, "accuracy " + accuracy);
                });

                check("LinearRegression", () -> {
                        double[][] x = { { 1 }, { 2 }, { 3 }, { 4 } };
                        double[] y = { 2, 4, 6, 8 };
                        LinearRegression model = new LinearRegression(x, y, "normal", 0.01, 10);
                        expect(close(model.predict(new double[] { 5 }), 10), "expected 10");
                });

                check("CrossValidator and CrossValidationResult", () -> {
                        CrossValidationResult result = CrossValidator.run(
                                        () -> new KNN(), X, Y, 3, 1L, true, new String[] { "accuracy" });
                        expect(result.getK() == 3 && result.getMean("accuracy") > 0.8, result.toString());
                });

                check("Metrics", () -> expect(close(Metrics.accuracy(new int[] { 1, 0 }, new int[] { 1, 1 }), 0.5),
                                "accuracy"));
        }

        /** The settings users can change on the base models. */
        private static void checkModelOptions(Path dir) {
                check("KNN weights and k selection, save/load", () -> {
                        KNN knn = new KNN().setWeights(KNN.Weights.DISTANCE)
                                        .setKSelection(KNN.KSelection.CROSS_VALIDATION);
                        knn.fit(X, Y);
                        expect(knn.getK() >= 1 && knn.intrinsicDimension() > 0, "k or dimension");
                        String file = dir.resolve("knn-options.model").toString();
                        knn.save(file);
                        KNN loaded = new KNN();
                        loaded.load(file);
                        expect(loaded.getK() == knn.getK(), "k not restored");
                        for (double[] row : X) {
                                expect(loaded.predict(row) == knn.predict(row), "reload differs");
                        }
                });

                // Class 1 is rare here, so balancing has something to correct
                double[][] rare = { { 0 }, { 1 }, { 2 }, { 3 }, { 4 }, { 5 }, { 6 }, { 7 }, { 8 }, { 9 } };
                double[] rareLabels = { 0, 0, 0, 0, 0, 0, 0, 1, 0, 1 };

                check("LogisticRegression C, class weights, tolerance", () -> {
                        LogisticRegression model = new LogisticRegression().setC(10).setBalancedClassWeights()
                                        .setTolerance(1e-6).setMaxIterations(500);
                        model.fit(rare, rareLabels);
                        expect(model.predict(new double[] { 9 }) == 1, "rare class missed");
                        String file = dir.resolve("logistic-options.model").toString();
                        model.save(file);
                        LogisticRegression loaded = new LogisticRegression();
                        loaded.load(file);
                        for (double[] row : rare) {
                                expect(loaded.predict(row) == model.predict(row), "reload differs");
                        }
                });

                check("SVM kernel, C, gamma, class weights", () -> {
                        SVM svm = new SVM().setKernel("rbf").setC(10).setGammaScale()
                                        .setClassWeights(Map.of(0, 1.0, 1, 1.0, 2, 1.0));
                        svm.fit(X, Y);
                        double accuracy = svm.evaluate(X, Y, new String[] { "accuracy" }).get("accuracy");
                        expect(accuracy > 0.9, "accuracy " + accuracy);
                        String file = dir.resolve("svm-options.model").toString();
                        svm.save(file);
                        SVM loaded = new SVM();
                        loaded.load(file);
                        for (double[] row : X) {
                                expect(loaded.predict(row) == svm.predict(row), "reload differs");
                        }
                });

                check("tree and forest options, feature importances", () -> {
                        // Only the first column carries the class
                        double[][] x = { { 0, 5 }, { 1, 5 }, { 2, 5 }, { 7, 5 }, { 8, 5 }, { 9, 5 } };
                        double[] y = { 0, 0, 0, 1, 1, 1 };
                        DecisionTree tree = new DecisionTree().setCriterion(RandomForest.Criterion.ENTROPY)
                                        .setMaxDepth(3).setMinSamplesSplit(2);
                        tree.fit(x, y);
                        expect(close(tree.featureImportances()[0], 1), "tree importance");
                        RandomForest forest = new RandomForest().setMaxFeatures(RandomForest.MaxFeatures.LOG2)
                                        .setMinSamplesLeaf(1);
                        forest.fit(x, y);
                        expect(forest.featureImportances()[0] > 0.9, "forest importance");
                });

                check("NaiveBayes smoothing and priors", () -> {
                        NaiveBayes model = new NaiveBayes().setVarSmoothing(0.1)
                                        .setClassPriors(Map.of(0, 0.5, 1, 0.3, 2, 0.2));
                        model.fit(X, Y);
                        double accuracy = model.evaluate(X, Y, new String[] { "accuracy" }).get("accuracy");
                        expect(accuracy > 0.9, "accuracy " + accuracy);
                });

                check("GridSearch picks the best setting and applies it", () -> {
                        var result = GridSearch.of(KNN::new)
                                        .param("k", List.of(8, 1), KNN::setK) // 8 is too many neighbours here
                                        .param("weights", List.of(KNN.Weights.values()), KNN::setWeights)
                                        .scaleWith(ZScoreScaler::new)
                                        .run(X, Y, 3, "accuracy");
                        expect(result.trials().size() == 4, "expected 4 combinations");
                        expect(result.score() > 0.9, "score " + result.score());
                        expect(result.model().predict(result.scaler().transform(X[0])) == Y[0], "prediction");
                });

                check("KNNRegressor and SVR, save/load", () -> {
                        double[][] x = { { 1 }, { 2 }, { 3 }, { 4 }, { 5 } };
                        double[] y = { 2, 4, 6, 8, 10 };
                        KNNRegressor knn = new KNNRegressor().setK(2);
                        knn.fit(x, y);
                        expect(close(knn.predict(new double[] { 2.4 }), 5), "mean of two neighbours");
                        SVR svr = new SVR().setKernel("linear").setC(100).setEpsilon(0.01);
                        svr.fit(x, y);
                        expect(Math.abs(svr.predict(new double[] { 6 }) - 12) < 0.1, "line");
                        String file = dir.resolve("svr.model").toString();
                        svr.save(file);
                        SVR loaded = new SVR();
                        loaded.load(file);
                        expect(loaded.predict(x[0]) == svr.predict(x[0]), "reload differs");
                });

                check("LinearRegression ridge, lasso, elastic net", () -> {
                        double[][] x = { { 1, 1 }, { 2, -1 }, { 3, -1 }, { 4, 1 } };
                        double[] y = { 2, 4, 6, 8 }; // depends on the first column only
                        LinearRegression lasso = new LinearRegression().setLasso(0.1);
                        lasso.fit(x, y);
                        expect(lasso.getCoefficients()[2] == 0, "lasso keeps a useless column");
                        LinearRegression ridge = new LinearRegression().setRidge(1);
                        ridge.fit(x, y);
                        expect(ridge.getCoefficients()[1] < 2, "ridge did not shrink");
                        LinearRegression mixed = new LinearRegression().setElasticNet(0.1, 0.5);
                        mixed.fit(x, y);
                        expect(Math.abs(mixed.predict(new double[] { 2.5, 0 }) - 5) < 0.2, "elastic net");
                });
        }

        private static void checkBoostingAndPca(Path dir) {
                check("GradientBoosting classification, save/load", () -> {
                        GradientBoosting model = new GradientBoosting();
                        model.fit(X, Y);
                        double accuracy = model.evaluate(X, Y, new String[] { "accuracy" }).get("accuracy");
                        expect(accuracy > 0.9, "accuracy " + accuracy);
                        String file = dir.resolve("boosting.model").toString();
                        model.save(file);
                        GradientBoosting loaded = new GradientBoosting();
                        loaded.load(file);
                        for (double[] row : X) {
                                expect(loaded.predict(row) == model.predict(row), "reload differs");
                        }
                });

                check("GradientBoosting regression", () -> {
                        GradientBoosting model = GradientBoosting.regressor(200, 0.1, 2, 1);
                        model.fit(new double[][] { { 1 }, { 2 }, { 3 }, { 4 } }, new double[] { 2, 4, 6, 8 });
                        expect(Math.abs(model.predict(new double[] { 3 }) - 6) < 0.01, "expected 6");
                });

                check("PCA and ScalerRegistry", () -> {
                        double[][] diagonal = { { 1, 1 }, { 2, 2 }, { 3, 3 }, { 4, 4 } };
                        PCA pca = new PCA(1);
                        double[][] reduced = pca.fitTransform(diagonal);
                        expect(close(pca.getExplainedVarianceRatio()[0], 1), "explained variance");
                        expect(close(pca.inverseTransform(reduced[2])[1], 3), "inverse transform");
                        expect(Arrays.equals(ScalerRegistry.fromJson(pca.toJson()).transform(diagonal[0]), reduced[0]),
                                        "reload differs");
                });
        }

        private static void checkTreesAndClusters(Path dir) {
                Map<String, Supplier<Model>> models = new LinkedHashMap<>();
                models.put("DecisionTree", () -> new DecisionTree());
                models.put("RandomForest", () -> new RandomForest());
                models.put("NeuralNetwork",
                                () -> new NeuralNetwork(new int[] { 16 }, 0.02, 300, 4, 0.0001, 42));

                models.forEach((name, factory) -> check(name + " fit, accuracy, save/load", () -> {
                        Model model = factory.get();
                        model.fit(X, Y, X, Y);
                        double accuracy = model.evaluate(new String[] { "accuracy" }).get("accuracy");
                        expect(accuracy > 0.9, "accuracy " + accuracy);
                        String file = dir.resolve(name + ".model").toString();
                        model.save(file);
                        Model loaded = factory.get();
                        loaded.load(file);
                        for (double[] row : X) {
                                expect(loaded.predict(row) == model.predict(row), "reload differs");
                        }
                }));

                check("neural network regression", () -> {
                        double[][] x = { { -1 }, { -0.5 }, { 0.5 }, { 1 } };
                        NeuralNetwork net = NeuralNetwork.regressor(new int[] { 16 }, 0.01, 2000, 4, 0, 42);
                        net.fit(x, new double[] { -2, -1, 1, 2 });
                        double value = net.predict(new double[] { 0.75 });
                        expect(Math.abs(value - 1.5) < 0.3, "predicted " + value);
                });

                check("CNN tells vertical from horizontal lines, save/load", () -> {
                        double[][] images = new double[12][36];
                        double[] kinds = new double[12];
                        for (int i = 0; i < 12; i++) {
                                kinds[i] = i % 2;
                                for (int k = 0; k < 6; k++) {
                                        images[i][i % 2 == 0 ? k * 6 + i / 2 : (i / 2) * 6 + k] = 1;
                                }
                        }
                        checkNetwork(dir.resolve("cnn.model"), new CNN(6, 6, 1), new CNN(6, 6, 1), images, kinds);
                });

                check("RNN tells rising from falling sequences, save/load", () -> {
                        double[][] sequences = new double[12][6];
                        double[] kinds = new double[12];
                        for (int i = 0; i < 12; i++) {
                                kinds[i] = i % 2;
                                for (int t = 0; t < 6; t++) {
                                        sequences[i][t] = (i % 2 == 0 ? t : 5 - t) / 5.0 + 0.02 * (i / 2);
                                }
                        }
                        checkNetwork(dir.resolve("rnn.model"), new RNN(1), new RNN(1), sequences, kinds);
                });

                check("tree regression", () -> {
                        double[][] x = { { 1 }, { 2 }, { 8 }, { 9 } };
                        DecisionTree tree = DecisionTree.regressor(1, 1);
                        tree.fit(x, new double[] { 2, 4, 20, 22 });
                        expect(close(tree.predict(new double[] { 1.5 }), 3), "leaf mean");
                });

                check("KMeans", () -> {
                        KMeans kmeans = new KMeans(3);
                        kmeans.fit(X);
                        for (int i = 0; i < X.length; i++) {
                                expect(kmeans.predict(X[i]) == kmeans.predict(X[i / 4 * 4]), "groups split");
                        }
                        String file = dir.resolve("kmeans.model").toString();
                        kmeans.save(file);
                        KMeans loaded = new KMeans(3);
                        loaded.load(file);
                        expect(loaded.predict(X[0]) == kmeans.predict(X[0]), "reload differs");
                });
        }

        private static void checkNetwork(Path file, Model model, Model loaded, double[][] x, double[] y) {
                model.fit(x, y);
                double accuracy = model.evaluate(x, y, new String[] { "accuracy" }).get("accuracy");
                expect(accuracy > 0.9, "accuracy " + accuracy);
                model.save(file.toString());
                loaded.load(file.toString());
                for (double[] row : x) {
                        expect(loaded.predict(row) == model.predict(row), "reload differs");
                }
        }

        private record FashionDataset(double[][] trainX, double[] trainY, double[][] testX, double[] testY) {
        }

        public static void NNmain(String[] args) throws IOException {
                int trainLimit = parseIntArg(args, 0, 60_000);
                int epochs = parseIntArg(args, 1, 8);

                FashionDataset data = loadFashionDataset(trainLimit, 10_000);
                CNN cnn = createFashionCnn(epochs);

                trainFashionCnn(cnn, data.trainX(), data.trainY());
                evaluateFashionCnn(cnn, data.testX(), data.testY());
                saveFashionCnn(cnn, FASHION_MODEL_FILE);
        }

        private static int parseIntArg(String[] args, int index, int defaultValue) {
                return args.length > index ? Integer.parseInt(args[index]) : defaultValue;
        }

        private static FashionDataset loadFashionDataset(int trainLimit, int testLimit) throws IOException {
                double[][] trainX = images(TRAIN_IMAGES_FILE, trainLimit);
                double[] trainY = labels(TRAIN_LABELS_FILE, trainX.length);
                double[][] testX = images(TEST_IMAGES_FILE, testLimit);
                double[] testY = labels(TEST_LABELS_FILE, testX.length);
                System.out.println("Training on " + trainX.length + " images, testing on " + testX.length);
                return new FashionDataset(trainX, trainY, testX, testY);
        }

        private static CNN createFashionCnn(int epochs) {
                return new CNN(28, 28, 1, new int[] { 8, 16 }, 64, 0.003, epochs, 32, 42);
        }

        private static void trainFashionCnn(CNN cnn, double[][] trainX, double[] trainY) {
                long start = System.nanoTime();
                cnn.fit(trainX, trainY);
                System.out.printf("Training took %.0f s, final loss %.3f%n",
                                (System.nanoTime() - start) / 1e9, cnn.getLoss());
        }

        private static void evaluateFashionCnn(CNN cnn, double[][] testX, double[] testY) {
                double accuracy = cnn.evaluate(testX, testY, new String[] { "accuracy" }).get("accuracy");
                System.out.printf("Test accuracy: %.2f%%%n", 100 * accuracy);
        }

        private static void saveFashionCnn(CNN cnn, String modelFile) {
                cnn.save(modelFile);
                System.out.println("Saved " + modelFile);
        }

        /** Reads an IDX image file; pixels are scaled to [0, 1]. */
        private static double[][] images(String name, int limit) throws IOException {
                try (DataInputStream in = open(name, IDX_IMAGE_MAGIC)) {
                        int n = Math.min(in.readInt(), limit);
                        int pixels = in.readInt() * in.readInt();
                        double[][] out = new double[n][pixels];
                        byte[] raw = new byte[pixels];
                        for (int i = 0; i < n; i++) {
                                in.readFully(raw);
                                for (int p = 0; p < pixels; p++) {
                                        out[i][p] = (raw[p] & 255) / 255.0;
                                }
                        }
                        return out;
                }
        }

        private static double[] labels(String name, int limit) throws IOException {
                try (DataInputStream in = open(name, IDX_LABEL_MAGIC)) {
                        double[] out = new double[Math.min(in.readInt(), limit)];
                        for (int i = 0; i < out.length; i++) {
                                out[i] = in.readUnsignedByte();
                        }
                        return out;
                }
        }

        private static Path resolveFashionFile(String name) throws FileNotFoundException {
                Path baseDir = Path.of(FASHION_PATH);
                Path file = baseDir.resolve(name);
                if (Files.exists(file)) {
                        return file;
                }
                Path gzipFile = baseDir.resolve(name + ".gz");
                if (Files.exists(gzipFile)) {
                        return gzipFile;
                }
                throw new FileNotFoundException(file.toAbsolutePath() + " is missing; download it first");
        }

        private static DataInputStream open(String name, int magic) throws IOException {
                Path file = resolveFashionFile(name);
                BufferedInputStream buffered = new BufferedInputStream(Files.newInputStream(file));
                DataInputStream in = new DataInputStream(
                                file.getFileName().toString().endsWith(".gz")
                                                ? new GZIPInputStream(buffered)
                                                : buffered);
                if (in.readInt() != magic) {
                        in.close();
                        throw new IOException("Not the expected IDX file: " + file);
                }
                return in;
        }

        private static void checkScalingAndFeatures() {
                double[][] data = { { 1, 10 }, { 2, 20 }, { 3, 30 } };

                Map<String, Transformer> scalers = new LinkedHashMap<>();
                scalers.put("ZScoreScaler", new ZScoreScaler());
                scalers.put("MinMaxScaler", new MinMaxScaler());
                scalers.put("MaxAbsScaler", new MaxAbsScaler());
                scalers.put("SimpleImputer", new SimpleImputer(SimpleImputer.Strategy.MEAN));

                scalers.forEach((name, scaler) -> check(name + " and ScalerRegistry", () -> {
                        double[][] out = scaler.fitTransform(data);
                        Transformer loaded = ScalerRegistry.fromJson(scaler.toJson());
                        expect(Arrays.deepEquals(out, loaded.transform(data)), "reload differs");
                }));

                check("StandardScaler and FeatureLabelSplitter", () -> {
                        expect(new StandardScaler().extractFeatures(data)[0].length == 1, "features");
                        expect(FeatureLabelSplitter.extractLabels(data)[2] == 30, "labels");
                });

                check("LabelEncoder", () -> {
                        LabelEncoder encoder = new LabelEncoder();
                        encoder.fit(LABELS);
                        LabelEncoder loaded = LabelEncoder.fromJson(encoder.toJson());
                        expect(loaded.inverseTransform(encoder.transform("greet")).equals("greet"), "round trip");
                });

                check("FeatureVectors, Json, JsonFields", () -> {
                        double[] row = { 0, 2, 0 };
                        expect(Arrays.equals(row, FeatureVectors.toDense(FeatureVectors.toSparse(row), 3)), "vectors");
                        @SuppressWarnings("unchecked")
                        Map<String, Object> map = (Map<String, Object>) Json.parse("{\"n\":3}");
                        expect(JsonFields.requireInt(map, "n") == 3, "json");
                });
        }

        private static void checkText() {
                check("BagOfWords", () -> {
                        BagOfWords bow = new BagOfWords();
                        bow.fit(TEXTS);
                        expect(BagOfWords.fromJson(bow.toJson()).getVocabulary().equals(bow.getVocabulary()), "reload");
                        expect(!SparseAdapters.toDouble(bow.transform("hello")).isEmpty(), "adapter");
                });

                check("TFIDF", () -> {
                        TFIDF tfidf = new TFIDF();
                        expect(tfidf.fitTransform(TEXTS).size() == TEXTS.size(), "rows");
                });

                check("NgramGenerator", () -> expect(
                                new NgramGenerator(2).generate("a b c").equals(List.of("a_b", "b_c")), "bigrams"));

                check("Word2Vec and Doc2Vec", () -> {
                        expect(new Word2Vec(8, 2, 0.05, 3).fitTransform(TEXTS).get("hello").length == 8, "word");
                        expect(new Doc2Vec(8, 0.05, 3).fitTransform(TEXTS).size() == TEXTS.size(), "docs");
                });

                Map<String, TextVectorizer> vectorizers = new LinkedHashMap<>();
                vectorizers.put("TfidfVectorizer", new TfidfVectorizer());
                vectorizers.put("BagOfWordsVectorizer", new BagOfWordsVectorizer());
                vectorizers.forEach((name, vectorizer) -> check(name + " and TextFeatureExtractor", () -> {
                        FeatureExtractor<String> extractor = new TextFeatureExtractor(vectorizer);
                        extractor.fit(TEXTS);
                        FeatureExtractor<String> loaded = FeatureExtractorRegistry.fromJson(extractor.toJson());
                        expect(loaded.transform("hello friend").equals(extractor.transform("hello friend")), "reload");
                }));
        }

        private static void checkImageAndAudio(Path dir) throws IOException {
                BufferedImage picture = new BufferedImage(8, 8, BufferedImage.TYPE_INT_RGB);
                picture.setRGB(1, 1, 0xFF8800);
                Path images = Files.createDirectories(dir.resolve("images/cat"));
                ImageIO.write(picture, "png", images.resolve("a.png").toFile());

                byte[] pcm = new byte[4096];
                for (int i = 0; i < 2048; i++) {
                        short sample = (short) (10000 * Math.sin(2 * Math.PI * 440 * i / 8000));
                        pcm[2 * i] = (byte) sample;
                        pcm[2 * i + 1] = (byte) (sample >> 8);
                }
                Path sounds = Files.createDirectories(dir.resolve("sounds/tone"));
                AudioFormat format = new AudioFormat(8000, 16, 1, true, false);
                AudioSystem.write(new AudioInputStream(new ByteArrayInputStream(pcm), format, 2048),
                                AudioFileFormat.Type.WAVE, sounds.resolve("a.wav").toFile());

                check("image loading, ImageOps and extractors", () -> {
                        ImageDataset set = ImageDatasetLoader.load(dir.resolve("images"));
                        ImageData image = set.getImages().get(0);
                        expect(ImageOps.resize(ImageOps.toGrayscale(image), 4, 4).getWidth() == 4, "resize");
                        expect(ImageDecoder.decode(images.resolve("a.png")).getHeight() == 8, "decode");
                        expect(set.split(0.5, 1L).length == 2, "split");

                        FeatureExtractor<ImageData> both = new CompositeFeatureExtractor<>(List.of(
                                        new PixelFeatureExtractor(4, 4, ChannelMode.GRAY),
                                        new ScalingFeatureExtractor<>(
                                                        new ColorHistogramExtractor(4, ChannelMode.RGB),
                                                        new MinMaxScaler())));
                        both.fit(set.getImages());
                        FeatureExtractor<ImageData> loaded = FeatureExtractorRegistry.fromJson(both.toJson());
                        expect(Arrays.equals(both.transformDense(image), loaded.transformDense(image)), "reload");
                });

                check("audio loading, FFT, MFCC and spectral features", () -> {
                        LabeledDataset<AudioData> set = AudioDatasetLoader.load(dir.resolve("sounds"));
                        AudioData audio = set.getItems().get(0);
                        expect(AudioDecoder.decode(sounds.resolve("a.wav")).length() == 2048, "decode");
                        expect(AudioOps.resample(audio, 4000).length() == 1024, "resample");
                        double[] frame = Framing.frames(audio.getSamples(), 256, 128).get(0);
                        expect(Fft.magnitudeSpectrum(Windows.apply(frame, Windows.hann(256)), 256).length == 129, "fft");
                        expect(close(MelMath.melToHz(MelMath.hzToMel(1000)), 1000), "mel");
                        expect(close(FrameStats.mean(new double[] { 1, 3 }), 2), "stats");

                        MfccExtractor mfcc = new MfccExtractor(8000, 256, 128, 20, 13);
                        mfcc.fit(set.getItems());
                        expect(mfcc.transformDense(audio).length == 26, "mfcc");
                        SpectralStatsExtractor spectral = new SpectralStatsExtractor(256, 128);
                        spectral.fit(set.getItems());
                        expect(spectral.transformDense(audio).length == 8, "spectral");
                });
        }

        private static void checkDatasets(Path dir) throws IOException {
                Path csv = dir.resolve("text.csv");
                StringBuilder rows = new StringBuilder("text,label\n");
                for (int i = 0; i < TEXTS.size(); i++) {
                        rows.append(TEXTS.get(i)).append(',').append(LABELS.get(i)).append('\n');
                }
                Files.writeString(csv, rows);
                Path json = dir.resolve("numbers.json");
                Files.writeString(json, "[{\"x\":1,\"y\":0},{\"x\":2,\"y\":0},{\"x\":8,\"y\":1},{\"x\":9,\"y\":1}]");

                check("CSV parsing and text datasets", () -> {
                        expect(CsvParser.parse(csv.toString(), null).size() == 10, "rows");
                        TextDataset text = TextDatasetLoader.loadText(
                                        csv.toString(), "text", "label", DatasetConfig.DEFAULT, null);
                        expect(text.size() == 9 && text.labelToIndex.size() == 3, "text dataset");
                });

                check("JSON loading, TableParser and DatasetSplitter", () -> {
                        expect(JsonParser.parseFile(json.toString()).size() == 4, "json rows");
                        Dataset table = new DatasetLoader(json.toString(), "y").getDataset();
                        expect(table.rows() == 4 && table.cols() == 2, "shape");
                        DatasetSplit split = DatasetSplitter.split(table, 0.5, "stratified", new Random(1));
                        expect(split.train.length == 2 && split.test.length == 2, "split");
                        expect(TableParser.parseDouble(" 2.5 ") == 2.5, "number");
                });

                // Reading a database needs the SQLite JDBC driver, so only the query quoting is checked
                check("SqliteLoader quoting", () -> expect(
                                SqliteLoader.quoteIdentifier("a\"b").equals("\"a\"\"b\""), "quoting"));
        }

        private static void checkPipelines(Path dir) {
                check("TextPipeline and PipelineIO", () -> {
                        TextPipeline pipeline = new TextPipeline(new TfidfVectorizer(), new NaiveBayes());
                        pipeline.fit(TEXTS, LABELS);
                        PipelineIO.save(pipeline, dir.resolve("text-pipeline"));
                        TextPipeline loaded = PipelineIO.loadTextPipeline(
                                        dir.resolve("text-pipeline"), TfidfVectorizer::fromJson, () -> new NaiveBayes());
                        expect(loaded.predictAll(TEXTS).equals(pipeline.predictAll(TEXTS)), "reload differs");
                });

                check("FeaturePipeline and DataMode", () -> {
                        FeaturePipeline<String> pipeline = new FeaturePipeline<>(
                                        new TextFeatureExtractor(new TfidfVectorizer()), new LabelEncoder(),
                                        new KNN(), DataMode.SPARSE);
                        pipeline.fit(TEXTS, LABELS);
                        expect(pipeline.score(TEXTS, LABELS) > 0.7, "score");
                });
        }
}
