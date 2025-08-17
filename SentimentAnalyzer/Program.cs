using Microsoft.ML;
using Microsoft.ML.Data;
using Microsoft.ML.Transforms.Text;

// Define data models
public class MovieReview
{
    [LoadColumn(0)] public string? ReviewText;
    [LoadColumn(1)] public bool Sentiment;
}

public class SentimentPrediction
{
    [ColumnName("PredictedLabel")] 
    public bool Prediction { get; set; }
    
    public float Probability { get; set; }
    public float Score { get; set; }
}

class Program
{
    static readonly string DATA_PATH = Path.Combine(Environment.CurrentDirectory, "Data", "reviews-labeled.tsv");
    static readonly string MODEL_PATH = Path.Combine(Environment.CurrentDirectory, "sentiment-model.zip");

    static void Main()
    {
        // Initialize MLContext
        var mlContext = new MLContext(seed: 0);

        // Load and prepare data
        var dataView = mlContext.Data.LoadFromTextFile<MovieReview>(
            path: DATA_PATH,
            hasHeader: true,
            separatorChar: '\t');

        // Split data (80% training, 20% testing)
        var split = mlContext.Data.TrainTestSplit(dataView, testFraction: 0.2);
        
        // Build data processing pipeline
        var pipeline = mlContext.Transforms.Text.FeaturizeText(
                outputColumnName: "Features",
                inputColumnName: nameof(MovieReview.ReviewText))
            .Append(mlContext.BinaryClassification.Trainers.SdcaLogisticRegression(
                labelColumnName: nameof(MovieReview.Sentiment),
                featureColumnName: "Features"));

        // Train model
        Console.WriteLine("Training model...");
        var model = pipeline.Fit(split.TrainSet);

        // Evaluate model
        Console.WriteLine("\nEvaluating model performance...");
        var predictions = model.Transform(split.TestSet);
        var metrics = mlContext.BinaryClassification.Evaluate(
            data: predictions,
            labelColumnName: nameof(MovieReview.Sentiment));

        Console.WriteLine($"\nModel quality metrics:");
        Console.WriteLine($"  Accuracy: {metrics.Accuracy:P2}");
        Console.WriteLine($"  Auc: {metrics.AreaUnderRocCurve:P2}");
        Console.WriteLine($"  F1Score: {metrics.F1Score:P2}\n");

        // Save model
        mlContext.Model.Save(model, split.TrainSet.Schema, MODEL_PATH);
        Console.WriteLine($"Model saved to {MODEL_PATH}");

        // Create prediction engine
        var predictionEngine = mlContext.Model.CreatePredictionEngine<MovieReview, SentimentPrediction>(model);

        // Interactive predictions
        Console.WriteLine("\nTest the model (type 'exit' to quit):");
        while (true)
        {
            Console.Write("\nEnter review text: ");
            var input = Console.ReadLine();

            if (input?.ToLower() == "exit") break;
            if (string.IsNullOrWhiteSpace(input)) continue;

            var prediction = predictionEngine.Predict(new MovieReview { ReviewText = input });
            
            Console.ForegroundColor = prediction.Prediction ? ConsoleColor.Green : ConsoleColor.Red;
            Console.WriteLine($"Sentiment: {(prediction.Prediction ? "POSITIVE" : "NEGATIVE")}");
            Console.WriteLine($"Confidence: {prediction.Probability:P0}");
            Console.ResetColor();
        }
    }
}