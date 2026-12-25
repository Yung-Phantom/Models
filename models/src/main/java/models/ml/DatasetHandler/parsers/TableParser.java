package models.ml.DatasetHandler.parsers;

import models.ml.DatasetHandler.helpers.Dataset;
import models.ml.DatasetHandler.helpers.DatasetConfig;

import java.util.Arrays;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;

/**
 * Utility class for parsing table data (rows of string arrays) into {@link Dataset} objects.
 * Handles header configuration, ID column skipping, label column mapping, and numeric parsing.
 */
public final class TableParser {

    private TableParser() {}

    /**
     * Parses a list of string rows into a {@link Dataset}.
     *
     * @param rows        list of string arrays, first row is header if config.hasHeader
     * @param config      configuration for header and ID column handling
     * @param labelColumn name of the label column (case-insensitive), or null for no label
     * @param numericLabel whether the label column contains numeric values (regression)
     * @return parsed dataset with data matrix, header, and label mapping
     * @throws IllegalArgumentException if label column not found or non-numeric label with numericLabel=true
     */
    public static Dataset parse(List<String[]> rows, DatasetConfig config, String labelColumn, boolean numericLabel) {

        String[] header;
        if (config.hasHeader) {
            header = rows.get(0);
        } else {
            header = new String[0];
        }

        int labelIdx;
        if (labelColumn == null) {
            labelIdx = -1;
        } else {
            labelIdx = indexOf(header, labelColumn);
        }

        if (labelColumn != null && labelIdx == -1) {
            throw new IllegalArgumentException(
                    "Label column '" + labelColumn + "' not found in header: " +
                            Arrays.toString(header));
        }

        Map<String, Integer> labelMap = new LinkedHashMap<>();
        java.util.List<double[]> data = new java.util.ArrayList<>();

        int r = 0;
        if (config.hasHeader) {
            r = 1;
        }
        for (int i = r; i < rows.size(); i++) {
            String[] row = rows.get(i);
            double[] nums = new double[row.length];
            int size = 0;

            for (int c = 0; c < row.length; c++) {
                if (config.hasID && c == 0)
                    continue;
                if (c == labelIdx)
                    continue;
                nums[size++] = parseDouble(row[c]);
            }

            if (labelIdx >= 0) {
                String label = row[labelIdx];
                if (numericLabel) {
                    // Numeric label: keep parsed double value, labelToIndex stays empty
                    try {
                        double labelVal = Double.parseDouble(label.trim());
                        nums[size++] = labelVal;
                    } catch (NumberFormatException e) {
                        throw new IllegalArgumentException("Non-numeric label at row " + (i + 1) + ": " + label);
                    }
                } else {
                    // Categorical label: map to index
                    labelMap.putIfAbsent(label, labelMap.size());
                    nums[size++] = labelMap.get(label);
                }
            }

            data.add(size == nums.length ? nums : Arrays.copyOf(nums, size));
        }

        return new Dataset(
                data.toArray(new double[0][]),
                header,
                labelMap);
    }

    /**
     * Case-insensitive search for a key in a string array.
     *
     * @param arr array to search
     * @param key key to find (case-insensitive)
     * @return index of key, or -1 if not found
     */
    public static int indexOf(String[] arr, String key) {
        for (int i = 0; i < arr.length; i++)
            if (arr[i].equalsIgnoreCase(key))
                return i;
        return -1;
    }

    /**
     * Parses a string to double, returning NaN on failure.
     *
     * @param s string to parse
     * @return parsed double or Double.NaN
     */
    public static double parseDouble(String s) {
        if (s == null) {
            return Double.NaN;
        }
        double quick = parsePlainDecimal(s);
        if (!Double.isNaN(quick)) {
            return quick;
        }
        try {
            return Double.parseDouble(s.trim());
        } catch (Exception e) {
            return Double.NaN;
        }
    }

    private static final double[] POWERS = { 1, 1e1, 1e2, 1e3, 1e4, 1e5, 1e6, 1e7, 1e8, 1e9, 1e10, 1e11, 1e12,
            1e13, 1e14, 1e15 };

    /**
     * Fast path for text like -12.5 with at most 15 digits: both the digits and the power of ten are
     * exact doubles, so one division gives the correctly rounded value. NaN means "use the slow path".
     */
    private static double parsePlainDecimal(String s) {
        int n = s.length();
        int i = n > 0 && s.charAt(0) == '-' ? 1 : 0;
        long digits = 0;
        int count = 0;
        int point = -1;
        for (; i < n; i++) {
            char c = s.charAt(i);
            if (c >= '0' && c <= '9') {
                if (++count > 15)
                    return Double.NaN;
                digits = digits * 10 + (c - '0');
            } else if (c == '.' && point < 0) {
                point = count;
            } else {
                return Double.NaN;
            }
        }
        if (count == 0)
            return Double.NaN;
        double value = point < 0 ? digits : digits / POWERS[count - point];
        return s.charAt(0) == '-' ? -value : value;
    }

    /**
     * Strips whitespace and surrounding quotes from a string.
     *
     * @param s string to strip
     * @return stripped string
     */
    public static String strip(String s) {
        return s.trim().replace("\"", "");
    }
}