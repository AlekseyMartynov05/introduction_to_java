import java.io.IOException;
import java.util.ArrayList;
import java.util.List;
import java.util.Objects;
import java.util.Random;
import java.util.concurrent.*;
import java.util.concurrent.atomic.DoubleAdder;
import java.util.function.Function;
import java.lang.Math;

class Main{
    public static void main(){
        double[] lowerBounds = new double[1];
        double[] upperBounds = new double[1];
        lowerBounds[0] = 0;
        upperBounds[0] = 100;
        Function<double[], Double> f = point -> {
            double x = point[0];
            return Math.pow(x, 5) / (x*x+1) + 10*x;
        };
        double[] sequentialResults = new double[100];
        double[] sequentialTime = new double[100];
        double[] parallelResults = new double[100];
        double[] parallelTime = new double[100];
        try {
            MonteCarloIntegrator integrator = new MonteCarloIntegrator(10_000_000, 42);
            for (int i = 0; i < 100; i++) {
                long start = System.currentTimeMillis();
                double r1 = integrator.integrateSequential(f, lowerBounds, upperBounds);
                long end = System.currentTimeMillis();
                long seq = end - start;
                sequentialResults[i] = r1;
                sequentialTime[i] = seq;

                start = System.currentTimeMillis();
                double r2 = integrator.integrateParallel(f, lowerBounds, upperBounds, Runtime.getRuntime().availableProcessors());
                end = System.currentTimeMillis();
                long par = end - start;
                parallelResults[i] = r2;
                parallelTime[i] = par;
            }
            System.out.println("Результаты последовательных вычсилений: " + mean(sequentialResults));
            System.out.println("Результаты параллельных вычсилений: " + mean(parallelResults));
            System.out.println("Время последовательных вычсилений: " + mean(sequentialTime));
            System.out.println("Время параллельных вычсилений: " + mean(parallelTime));
        }catch (Exception e){
            e.printStackTrace();
        }
    }

    public static double mean(double[] lst){
        double sum = 0.0;
        for (int i = 0; i < lst.length; i++) {
            sum += lst[i];
        }
        return sum / lst.length;
    }

}

class MonteCarloIntegrator{
    private int samples;
    private int seed;

    public MonteCarloIntegrator(int samples, int seed){
        this.samples = samples;
        this.seed = seed;
    }

    public double integrateSequential(Function<double[], Double> f, double[] lowerBounds, double[] upperBounds){
        Random random = new Random(seed);
        int dimensions = lowerBounds.length;
        double sum = 0.0;

        for (int i = 0; i < samples; i++) {
            double[] point = new double[dimensions];
            for(int j = 0; j < dimensions; j++){
                point[j] = lowerBounds[j] + (upperBounds[j] - lowerBounds[j]) * random.nextDouble();
            }
            sum += f.apply(point);
        }

        double volume = calculateVolume(lowerBounds, upperBounds);
        return volume * (sum / samples);
    }

    public double integrateParallel(Function<double[], Double> f,
                                    double[] lowerBounds, double[] upperBounds, int threads)throws InterruptedException, ExecutionException {
        int dimensions = lowerBounds.length;
        double volume = calculateVolume(lowerBounds, upperBounds);

        ExecutorService executor = Executors.newFixedThreadPool(threads);
        DoubleAdder sum = new DoubleAdder();
        int samplesPerThread = samples / threads;

        for (int t = 0; t < threads; t++) {
            final int threadId = t;
            executor.submit(() -> {
                Random localRandom = new Random(seed + threadId);
                double localSum = 0.0;

                for (int i = 0; i < samplesPerThread; i++) {
                    double[] point = new double[dimensions];
                    for (int j = 0; j < dimensions; j++) {
                        point[j] = lowerBounds[j] +
                                (upperBounds[j] - lowerBounds[j]) * localRandom.nextDouble();
                    }
                    localSum += f.apply(point);
                }

                sum.add(localSum);
            });
        }

        executor.shutdown();
        executor.awaitTermination(1, TimeUnit.MINUTES);

        return volume * (sum.sum() / samples);
    }

    private double calculateVolume(double[] lowerBounds, double[] upperBounds){
        double volume = 1.0;
        for (int i = 0; i < lowerBounds.length; i++) {
            volume *= (upperBounds[i] - lowerBounds[i]);
        }
        return volume;
    }
}