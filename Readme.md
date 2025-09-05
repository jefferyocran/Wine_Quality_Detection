## Wine Quality Prediction

This notebook demonstrates a simple model pipeline and REST API using the classic Wine Quality dataset from Kaggle. It covers data preprocessing, model training, evaluation, deployment, and monitoring.

## Model Performance Monitoring Strategy

1. Data Quality Monitoring**
- Drift detection: Monitor feature statistics vs. training data (use `evidently` or `alibi-detect`).
- Missing values: Track missing data in requests.
- Range checks: Validate input ranges.

2. Model Performance Monitoring
- Ground truth tracking: Collect actual wine quality labels when available.
- Accuracy metrics: Calculate metrics regularly.
- Prediction distribution: Watch for shifts in predicted classes.

3. Infrastructure Monitoring*
- API metrics: Track latency, throughput, error rates (Prometheus/Grafana).
- Resource usage: Monitor CPU/RAM.
- Uptime: Health checks and alerts.

4. Implementation Example

def monitor_performance(func):
    def wrapper(*args, **kwargs):
        start_time = time.time()
        result = func(*args, **kwargs)
        latency = time.time() - start_time
        log_metrics({
            'latency': latency,
            'timestamp': datetime.now(),
            'feature_hash': hash(str(args[0]))
        })
        return result
    return wrapper

@app.post('/predict')
@monitor_performance
def predict_quality(wine: WineFeatures):
    # all the existing codes follow


5. Alerting & Retraining
- Alert on data drift, performance drop, traffic changes, error rate.
- Retrain monthly or when performance degrades.
- Validate and version new models before deployment.

