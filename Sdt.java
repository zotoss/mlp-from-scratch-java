import java.io.FileWriter;
import java.io.IOException;
import java.util.Random;

public class Sdt {

    public static void main(String[] args) {
        generateDataset();
    }

    public static void generateDataset() {
        int numPoints = 8000;
        double[][] points = generatePoints(numPoints);

        int splitIndex = numPoints / 2;
        double[][] trainPoints = new double[splitIndex][2];
        double[][] testPoints = new double[numPoints - splitIndex][2];
        System.arraycopy(points, 0, trainPoints, 0, splitIndex);
        System.arraycopy(points, splitIndex, testPoints, 0, numPoints - splitIndex);

        saveToCSV(trainPoints, "train.csv");
        saveToCSV(testPoints, "test.csv");
        saveToCSV(points, "point.csv");

        System.out.println("Τα δεδομένα αποθηκεύτηκαν στα train.csv, test.csv και point.csv!");
    }

    private static double[][] generatePoints(int size) {
        double[][] points = new double[size][2];
        Random rand = new Random();
        for (int i = 0; i < size; i++) {
            points[i][0] = -1 + 2 * rand.nextDouble();
            points[i][1] = -1 + 2 * rand.nextDouble();
        }
        return points;
    }

    private static void saveToCSV(double[][] points, String filename) {
        try (FileWriter writer = new FileWriter(filename)) {
            writer.write("x1,x2,category\n");
            for (double[] point : points) {
                String category = classifyPoint(point[0], point[1]);
                writer.write(point[0] + "," + point[1] + "," + category + "\n");
            }
        } catch (IOException e) {
            System.err.println("Σφάλμα κατά την εγγραφή του αρχείου " + filename + ": " + e.getMessage());
        }
    }

    private static String classifyPoint(double x1, double x2) {
        double r1 = (x1 - 0.5) * (x1 - 0.5) + (x2 - 0.5) * (x2 - 0.5);
        double r2 = (x1 + 0.5) * (x1 + 0.5) + (x2 + 0.5) * (x2 + 0.5);
        double r3 = (x1 - 0.5) * (x1 - 0.5) + (x2 + 0.5) * (x2 + 0.5);
        double r4 = (x1 + 0.5) * (x1 + 0.5) + (x2 - 0.5) * (x2 - 0.5);

        if (r1 < 0.2 && x2 > 0.5) return "C1";
        if (r1 < 0.2 && x2 < 0.5) return "C2";
        if (r2 < 0.2 && x2 > -0.5) return "C1";
        if (r2 < 0.2 && x2 < -0.5) return "C2";
        if (r3 < 0.2 && x2 > -0.5) return "C1";
        if (r3 < 0.2 && x2 < -0.5) return "C2";
        if (r4 < 0.2 && x2 > 0.5) return "C1";
        if (r4 < 0.2 && x2 < 0.5) return "C2";
        if (x1 * x2 > 0) return "C3";
        return "C4";
    }
}